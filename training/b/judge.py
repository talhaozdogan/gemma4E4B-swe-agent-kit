#!/usr/bin/env python3
"""Plan B step J: a hindsight judge finds the first decisive error in each failed E4B run (training-pool tasks only).

    python training/b/judge.py --run <S1 student dir> --out data/b/judge/<name> [--max-usd 10]
    python training/b/judge.py ... --dry-run     # tasks, prompt size, cost estimate; no API call, no key
    python training/b/judge.py ... --mock        # the whole path with a canned verdict; no API call, no key

DeepSeek V4 Pro sees the issue, the gold patch and test patch, E4B's final patch and its test output (hindsight),
and E4B's run as numbered main-agent steps (thought, action, result). It returns one JSON verdict: the earliest step
where a different action would have put the run on track, the error type, and that action (one tool call) with a
justification that uses only what was visible at that step. The gold patch is for judging, never for the correction:
validation rejects corrections that name files not visible at that step, that repeat the student's own decision, or
that use a tool or arguments the agent does not have (training/b/bcore.py, convert.py checks). E4B later writes the
step itself (training/b/stepk.py); the judge only fixes the decision. Key from DEEPSEEK_API_KEY, never printed or
written; spend cap as in training/dagger/label.py; resumable."""
import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "b"), str(ROOT / "training" / "sft"), str(ROOT / "training" / "dagger")]
import bcore  # noqa: E402
import convert  # noqa: E402
from label import Budget, forbidden_ids, plain  # noqa: E402

ERROR_TYPES = ("wrong_localization", "wrong_hypothesis", "broken_edit", "skipped_check", "loop", "premature_submit",
               "gave_up")
SYSTEM = """You review a failed run of a small coding agent (Gemma E4B) on a Python repository issue. You know the \
reference fix and the grading tests; the agent did not. Find the FIRST decisive error: the earliest step where a \
different action would most likely have put the run on track to a correct fix. Then give that action.

Error types:
- wrong_localization: works in the wrong file/function, or never opens the file that needs the change
- wrong_hypothesis: misreads the cause (its thought shows it) and acts on that
- broken_edit: an edit that breaks code or does not do what the thought intends
- skipped_check: edits and moves on without running the reproduction/tests or the check-patch skill
- loop: repeats the same or near-same call without new information
- premature_submit: submits while the evidence says the patch is wrong or incomplete
- gave_up: stops working on the issue while budget remains

Rules for the corrected action:
- Exactly one tool call the agent has at that step, with valid arguments.
- Justify it ONLY with what the agent could see by then: the issue text and earlier tool results. Never use \
knowledge from the reference fix that is not visible yet (do not jump to a file or line that nothing visible points to).
- It must be a different decision from the agent's action at that step (another file, another kind of command, \
running the check instead of submitting, ...). Reading a different file is not an error unless the needed file is \
never opened.
- If the right file was edited with wrong content, pick the step where the agent should have gathered the missing \
information (read the function, run the failing test, reproduce) and give that action.
- Prefer information-gathering or verification actions over edits. Do not write the fix.

Reply with JSON only:
{"verdict": "error" | "no_decisive_error" | "unfixable", "step": <int>, "error_type": "<type>",
 "evidence": "<what went wrong, citing step numbers>",
 "visible_justification": "<why the corrected action follows from what was visible at that step>",
 "correction": {"name": "<tool>", "arguments": {...}}}
Use "unfixable" if no single action at any step would plausibly have led to a correct fix."""


def clip(s, n: int) -> str:
    s = str(s or "")
    return s if len(s) <= n else s[: int(n * 0.7)] + f" …[{len(s) - n} chars cut]… " + s[-int(n * 0.3):]


def results_by_id(calls: list) -> dict:
    out = {}
    for c in calls:
        for m in c["messages"]:
            if m.get("role") == "tool":
                out[m.get("tool_call_id")] = convert.text_of(m.get("content"))
    return out


def steps_text(main: list, res: dict, budget_chars: int = 110_000) -> str:
    for r_cap in (1500, 900, 500, 300):
        parts = []
        for k, c in enumerate(main):
            msg = convert.response_message(c["response"])
            th = bcore.thought_of(msg) or convert.text_of(msg.get("content"))
            lines = [f"[step {k}]", f"THOUGHT: {clip(' '.join(th.split()), 700)}" if th.strip() else "THOUGHT: (none)"]
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                lines.append(f"ACTION: {fn.get('name')}({clip(fn.get('arguments'), 600)})")
                lines.append(f"RESULT: {clip(res.get(tc.get('id'), '(no result recorded)'), r_cap)}")
            if not msg.get("tool_calls"):
                lines.append(f"ANSWER: {clip(convert.text_of(msg.get('content')), 600)}")
            parts.append("\n".join(lines))
        text = "\n\n".join(parts)
        if len(text) <= budget_chars:
            return text
    return text


def tool_brief(tools: list) -> str:
    out = []
    for t in tools:
        fn = t.get("function") or {}
        props = (fn.get("parameters") or {}).get("properties") or {}
        req = set((fn.get("parameters") or {}).get("required") or [])
        out.append(f"- {fn.get('name')}(" + ", ".join(f"{p}{'' if p in req else '?'}" for p in props) + ")")
    return "\n".join(out)


def build_prompt(task: dict, main: list, res: dict, tools: list, patch: str, test_out: str) -> str:
    return "\n\n".join([
        f"ISSUE ({task['repo']}):\n{clip(task.get('problem_statement'), 6000)}",
        f"REFERENCE FIX (for your judgement only; the agent never saw it):\n{clip(task.get('patch'), 6000)}",
        f"GRADING TESTS (added by the test patch):\n{clip(task.get('test_patch'), 3000)}",
        f"AGENT'S FINAL PATCH:\n{clip(patch or '(empty)', 4000)}",
        f"TEST OUTPUT ON THE AGENT'S PATCH:\n{clip(test_out or '(none)', 2500)}",
        f"TOOLS THE AGENT HAS (? = optional):\n{tool_brief(tools)}",
        f"THE AGENT'S RUN ({len(main)} steps):\n{steps_text(main, res)}",
        "Return the JSON verdict."])


def parse_verdict(text: str) -> dict | None:
    s = text or ""
    i, j = s.find("{"), s.rfind("}")
    if i < 0 or j <= i:
        return None
    try:
        v = json.loads(s[i:j + 1])
        return v if isinstance(v, dict) else None
    except json.JSONDecodeError:
        return None


def validate(v: dict | None, main: list, tools_by_sha: dict, problem: str) -> str:
    """'ok' or why the verdict is not used."""
    if not v:
        return "unparsed"
    if v.get("verdict") != "error":
        return str(v.get("verdict") or "no_verdict")
    k = v.get("step")
    if not isinstance(k, int) or not 0 <= k < len(main):
        return "bad_step"
    if v.get("error_type") not in ERROR_TYPES:
        return "bad_error_type"
    corr = v.get("correction") or {}
    name, args = corr.get("name"), corr.get("arguments")
    if not isinstance(args, dict):
        args = bcore.parse_args(args)
    tools = tools_by_sha[main[k]["tools_sha"]]
    schema = {(t.get("function") or {}).get("name"): (t.get("function") or {}).get("parameters") or {} for t in tools}
    if name not in schema:
        return "unknown_tool"
    if any(r not in args for r in schema[name].get("required") or []):
        return "missing_arguments"
    if set(args) - set((schema[name].get("properties") or {})):
        return "unknown_arguments"
    student = bcore.first_action(convert.response_message(main[k]["response"]))
    if bcore.same_decision((name, args), student):
        return "same_as_student"
    msgs = [convert.normalize(m) for m in main[k]["messages"]]
    if not bcore.visible_paths_ok((name, args), convert._seen_text(msgs) + " " + (problem or "")):
        return "unseen_target"
    return "ok"


def mock_verdict(task: dict, main: list) -> str:
    """A canned verdict for --mock: the step before the first edit, reading a file of the reference fix."""
    files = [l[len("+++ b/"):] for l in (task.get("patch") or "").splitlines() if l.startswith("+++ b/")]
    k = next((i for i, c in enumerate(main) if (bcore.first_action(convert.response_message(c["response"])) or ("",))[0]
              == "edit_file"), len(main) // 2)
    return json.dumps({"verdict": "error", "step": max(0, k - 1), "error_type": "wrong_localization",
                       "evidence": "mock", "visible_justification": "mock",
                       "correction": {"name": "read_file", "arguments": {"filepath": files[0] if files else "setup.py"}}})


def judge_task(iid, item, a, budget, key, out_dir, stats):
    import litellm

    f = out_dir / f"{iid}.json"
    if f.exists() and "verdict" in json.loads(f.read_text()):
        return
    if not budget.ok():
        return
    req = dict(model=f"openai/{a.model}", messages=[{"role": "system", "content": SYSTEM},
                                                    {"role": "user", "content": item["prompt"]}],
               api_base=a.api_base, api_key=key, timeout=a.timeout, temperature=0.0, max_tokens=12000,
               response_format={"type": "json_object"},
               extra_body={"chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 6000})
    if a.mock:
        req["mock_response"] = mock_verdict(item["task"], item["main"])
    rec = None
    for attempt in range(5):
        try:
            resp = plain(litellm.completion(**req))
            usage = resp.get("usage") or {}
            usd = budget.cost(usage)
            budget.add(usd)
            text = convert.response_message(resp).get("content") or ""
            v = parse_verdict(text)
            rec = {"instance_id": iid, "verdict": v, "validation": validate(v, item["main"], item["tools_by_sha"],
                                                                            item["task"].get("problem_statement")),
                   "n_steps": len(item["main"]), "usage": usage, "usd": round(usd, 6), "raw": text[:20000],
                   "reasoning_chars": len(bcore.thought_of(convert.response_message(resp)))}
            break
        except Exception as e:
            code = getattr(e, "status_code", None)
            msg = f"{type(e).__name__} {code}: {str(e)[:300]}"
            msg = msg.replace(key, "<key>") if key else msg
            if code == 402 or "Insufficient Balance" in msg:
                budget.stop = "insufficient balance (HTTP 402)"
                return
            if code in (400, 401, 403, 404, 413, 422) or attempt == 4:
                rec = {"instance_id": iid, "error": msg}
                break
            time.sleep(min(60, 5 * 2 ** attempt))
    text = json.dumps(rec, default=plain)
    if key and key in text:
        raise RuntimeError("a verdict would contain the API key; not written")
    f.write_text(text)
    with budget.lock:
        stats[rec.get("validation", "error") if "error" not in rec else "error"] = \
            stats.get(rec.get("validation", "error") if "error" not in rec else "error", 0) + 1


def load_items(a) -> dict:
    run = a.run
    tasks = {t["instance_id"]: t for t in map(json.loads, a.tasks.read_text().splitlines())}
    tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (run / "requests").glob("tools-*.json")}
    results = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines()]
    env = json.loads((run / "env.json").read_text()) if (run / "env.json").exists() else {}
    if env.get("split") not in (None, "pool") and not a.allow_any_task:
        raise SystemExit(f"run split is {env.get('split')!r}, not the training pool; refusing")
    banned = forbidden_ids()
    want = {l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()} if a.ids else None
    items = {}
    for r in results:
        iid = r["instance_id"]
        if r.get("skipped") or r.get("resolved") or r.get("ended_by") == "sandbox_error" or (want and iid not in want):
            continue
        if (iid in banned or iid not in tasks) and not a.allow_any_task:
            raise SystemExit(f"{iid}: not a training-pool task; refusing")
        log = run / "requests" / f"{iid}.jsonl"
        if not log.exists() or iid not in tasks:
            continue
        calls = [json.loads(l) for l in log.read_text().splitlines()]
        main = convert.main_of(sorted(calls, key=lambda c: c["t"]), tools_by_sha)
        if not main:
            continue
        pf = run / "patches" / f"{iid.replace('/', '__')}.patch"
        tf = run / "test_outputs" / iid
        tf = tf if tf.exists() else next(iter(sorted((run / "test_outputs").glob(f"{iid}*"))), None) \
            if (run / "test_outputs").exists() else None
        items[iid] = {"task": tasks[iid], "main": main, "tools_by_sha": tools_by_sha,
                      "prompt": build_prompt(tasks[iid], main, results_by_id(calls),
                                             tools_by_sha[main[-1]["tools_sha"]],
                                             pf.read_text() if pf.exists() else "",
                                             tf.read_text(errors="replace") if tf and tf.is_file() else "")}
        if a.limit_tasks and len(items) >= a.limit_tasks:
            break
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="S1 student run dir (agent_eval --split pool)")
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/b/tasks.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--model", default="deepseek-v4-pro")
    ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--price-hit", type=float, default=0.10)
    ap.add_argument("--price-miss", type=float, default=0.435)
    ap.add_argument("--price-out", type=float, default=0.87)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--limit-tasks", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--allow-any-task", action="store_true", help="plumbing tests on non-pool runs only")
    a = ap.parse_args()
    items = load_items(a)
    chars = sum(len(SYSTEM) + len(x["prompt"]) for x in items.values())
    est = (chars / 3.6 * a.price_miss + len(items) * 4000 * a.price_out) / 1e6
    print(f"failed runs to judge {len(items)} | prompt chars {chars:,} (~{chars / 3.6 / 1e6:.2f}M tokens) | "
          f"estimate ${est:.2f} (cap ${a.max_usd})", flush=True)
    if a.dry_run:
        return 0
    key = None if a.mock else (os.environ.get(a.key_env) or os.environ.get("DEEP_SEEK_API_KEY"))
    if not a.mock and not key:
        raise SystemExit(f"neither {a.key_env} nor DEEP_SEEK_API_KEY is set (load it into the environment without "
                         "printing it)")
    import litellm

    litellm.drop_params = True
    a.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    (a.out / "provenance.json").write_text(json.dumps({
        "kind": "plan B hindsight verdicts on failed E4B pool runs (training data)", "model": a.model,
        "api_base": a.api_base, "student_run": str(a.run), "git_commit": commit, "mock": a.mock,
        "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=1))
    budget = Budget(a.max_usd, (a.price_hit, a.price_miss, a.price_out))
    for f in a.out.glob("*.json"):
        if f.name not in ("provenance.json", "summary.json"):
            budget.spent += json.loads(f.read_text()).get("usd") or 0
    stats, t0 = {}, time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(judge_task, iid, it, a, budget, key, a.out, stats) for iid, it in items.items()]
        while any(not f.done() for f in futs):
            time.sleep(15)
            print(f"{(time.time() - t0) / 60:.0f} min | {stats} | ${budget.spent:.2f}" +
                  (f" | STOP: {budget.stop}" if budget.stop else ""), flush=True)
        for f in futs:
            f.result()
    summary = {"stats": stats, "usd": round(budget.spent, 4), "stop": budget.stop, "tasks": len(items),
               "minutes": round((time.time() - t0) / 60, 1),
               "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0 if not budget.stop or budget.stop.startswith("spend cap") else 1


if __name__ == "__main__":
    sys.exit(main())
