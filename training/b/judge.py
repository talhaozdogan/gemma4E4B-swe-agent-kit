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
import re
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


SYSTEM_V2 = """You review a failed run of a small coding agent (Gemma 4 E4B, about 4B effective parameters) on a \
Python repository issue. You know the reference fix, the grading tests and the outcome; the agent did not. You see \
what the agent saw: its instructions, its tools with their descriptions, the harness facts, and every tool result in \
full (sub-agent steps are shown indented; the main agent saw only the sub-agent's final answer).

Find the DECISIVE error: the step where a different decision would most likely have changed the outcome to a correct \
fix. It is often not the first imperfect step. An early detour the agent recovers from (it opens the right file or \
finds the right function later anyway) is not decisive. Look where the run actually went wrong: a wrong belief about \
the cause, an edit in the wrong place or with the wrong logic, a second occurrence it never looked for, a test or \
check that failed or never ran before it submitted.

Error types:
- wrong_localization: works in the wrong file/function, or never opens the code that needs the change
- wrong_hypothesis: misreads the cause (its thought shows it) and acts on that, even though it saw the right code
- broken_edit: an edit that breaks code or does not do what the thought intends
- skipped_check: edits and moves on without a working reproduction/targeted test, or ignores one that failed or did \
not run (e.g. "collected 0 items", an import error, a wrong test path)
- loop: repeats the same or near-same call without new information
- premature_submit: submits while the evidence says the patch is wrong, incomplete or unverified
- gave_up: stops working on the issue while budget remains

Rules for the corrected action:
- Exactly one tool call the agent has at that step, with valid arguments, that works in this environment (see \
HARNESS FACTS: offline, no installs, no code-index tools).
- Justify it ONLY with what the agent had seen by then: the issue text and earlier tool results (shown in full). \
Never jump to a file, function or line that nothing visible points to.
- It must be a different decision from the agent's action at that step. Re-reading code the agent already saw is \
not a different decision: if the needed code was already in an earlier result, the error is in the agent's \
reasoning, so choose an action that tests or contradicts its wrong belief (run the issue's example, run the right \
test file, grep for the other uses or callers of the function it is changing, read the code its change depends on).
- Prefer what a small agent following its instructions would plausibly do: a targeted read (one region, at most \
150 lines), a grep limited to a file or directory, running the issue's example or one specific test file. Use a \
repo-wide search only when nothing narrower can work.
- Do not write the fix and do not edit tests. If the decisive error is the edit itself, choose the evidence step \
right before it that would have shown the right change.

Reply with JSON only:
{"verdict": "error" | "no_decisive_error" | "unfixable", "step": <int>, "error_type": "<type>",
 "evidence": "<what went wrong, citing step numbers>",
 "why_decisive": "<why this step decided the outcome and earlier imperfect steps did not>",
 "visible_justification": "<why the corrected action follows from what was visible at that step>",
 "correction": {"name": "<tool>", "arguments": {...}}}
Use "unfixable" if no single action at any step would plausibly have led to a correct fix."""

UNAVAILABLE_TOOLS = ("search_similar_code", "get_code_neighbors", "get_code_subgraph")  # no code index for pool repos


def harness_facts(caps: dict) -> str:
    return "\n".join([
        "- The sandbox is offline: no network, no pip/uv installs; the repository's dependencies are pre-installed.",
        "- read_file returns plain text, at most 150 lines per call (start_line/end_line, 1-indexed).",
        f"- {', '.join(UNAVAILABLE_TOOLS)} do NOT work for these repositories (no code index: they return "
        "SimilaritySearchError). Never propose them.",
        f"- Caps per task: {caps.get('max_tool_calls', '?')} tool calls, {caps.get('max_turns', '?')} turns, "
        f"{caps.get('max_time_minutes', '?')} minutes, {caps.get('timeout_seconds', '?')} s per command; the context "
        "window is 32,768 tokens.",
        "- Grading: the grading tests are added after the run; the agent cannot see them, and edits to test files "
        "are discarded. A run resolves only if the grading tests pass on the agent's patch."])


def tool_full(tools: list) -> str:
    out = []
    for t in tools:
        fn = t.get("function") or {}
        params = fn.get("parameters") or {}
        req = set(params.get("required") or [])
        lines = [f"- {fn.get('name')}: {clip(' '.join(str(fn.get('description') or '').split()), 1200)}"]
        for p, s in (params.get("properties") or {}).items():
            lines.append(f"    {p} ({s.get('type', '?')}{', required' if p in req else ''}): "
                         f"{clip(' '.join(str(s.get('description') or '').split()), 300)}")
        out.append("\n".join(lines))
    return "\n".join(out)


def system_of(main: list) -> str:
    return next((convert.text_of(m.get("content")) for m in main[0]["messages"] if m.get("role") == "system"), "")


def _ctx_ids(call: dict) -> set:
    """tool_call ids whose results are still in this request's context."""
    return {m.get("tool_call_id") for m in call["messages"] if m.get("role") == "tool"}


def steps_text_v2(calls: list, main: list, res: dict, tools_by_sha: dict, budget_chars: int = 600_000) -> str:
    """Every main step with its full thought, action and result. Sub-agent (code_analyzer) calls are indented under
    the main step that called it; ADK context compactions (tool-less summary calls) are marked where they happened,
    with the summary the agent's own model wrote and which earlier steps the agent still saw afterwards. Clipped only
    if the whole run exceeds budget_chars (E4B's own context is at most 32k tokens)."""
    main_ids = {id(c) for c in main}
    ts = [c["t"] for c in main]
    subs: dict = {}
    summaries: dict = {}  # main step index the compaction precedes -> summary text
    for c in calls:
        if id(c) in main_ids:
            continue
        if not tools_by_sha.get(c["tools_sha"]):  # the ADK summarizer: no tools, one user message
            k = sum(1 for t in ts if t <= c["t"])
            summaries[k] = convert.text_of(convert.response_message(c["response"]).get("content"))
        else:
            subs.setdefault(max(0, sum(1 for t in ts if t <= c["t"]) - 1), []).append(c)
    step_of = {tc.get("id"): k for k, c in enumerate(main)
               for tc in convert.response_message(c["response"]).get("tool_calls") or []}
    for r_cap, th_cap, sub_cap in ((20_000, 4000, 2500), (8000, 2500, 1200), (3000, 1500, 600)):
        parts = []
        for k, c in enumerate(main):
            if k in summaries:
                kept = sorted({step_of[i] for i in _ctx_ids(c) if i in step_of and step_of[i] < k})
                parts.append(f"=== CONTEXT COMPACTED before step {k}: from here the agent no longer sees the task "
                             f"message or any earlier step except steps {kept or 'none'}; in their place it sees only "
                             f"this summary, written by its own model ===\n{clip(summaries[k], 6000)}\n===")
            msg = convert.response_message(c["response"])
            th = bcore.thought_of(msg) or convert.text_of(msg.get("content"))
            lines = [f"[step {k}]", f"THOUGHT: {clip(th.strip(), th_cap)}" if th.strip() else "THOUGHT: (none)"]
            for tc in msg.get("tool_calls") or []:
                fn = tc.get("function") or {}
                lines.append(f"ACTION: {fn.get('name')}({clip(fn.get('arguments'), 4000)})")
                for j, sc in enumerate(sorted(subs.get(k, []), key=lambda x: x["t"])):
                    sm = convert.response_message(sc["response"])
                    sth = " ".join((bcore.thought_of(sm) or "").split())
                    for stc in sm.get("tool_calls") or []:
                        sfn = stc.get("function") or {}
                        lines.append(f"    [sub-agent {k}.{j}] THOUGHT: {clip(sth, 600)}")
                        lines.append(f"    [sub-agent {k}.{j}] ACTION: {sfn.get('name')}({clip(sfn.get('arguments'), 600)})")
                        lines.append(f"    [sub-agent {k}.{j}] RESULT: {clip(res.get(stc.get('id'), '(none)'), sub_cap)}")
                    if not sm.get("tool_calls"):
                        lines.append(f"    [sub-agent {k}.{j}] FINAL ANSWER: {clip(convert.text_of(sm.get('content')), sub_cap)}")
                lines.append(f"RESULT: {clip(res.get(tc.get('id'), '(no result recorded)'), r_cap)}")
            if not msg.get("tool_calls"):
                lines.append(f"ANSWER: {clip(convert.text_of(msg.get('content')), 4000)}")
            parts.append("\n".join(lines))
        text = "\n\n".join(parts)
        if len(text) <= budget_chars:
            return text
    return text


def build_prompt_v2(task: dict, calls: list, main: list, res: dict, tools: list, patch: str, test_out: str,
                    row: dict, caps: dict, tools_by_sha: dict) -> str:
    outcome = (f"ended_by {row.get('ended_by')}, {row.get('n_calls')} tool calls, {row.get('llm_calls')} model calls, "
               f"{row.get('agent_min')} min, patch {row.get('patch_bytes')} bytes, resolved: no")
    return "\n\n".join([
        f"ISSUE ({task['repo']}):\n{clip(task.get('problem_statement'), 12_000)}",
        f"REFERENCE FIX (for your judgement only; the agent never saw it):\n{clip(task.get('patch'), 12_000)}",
        f"GRADING TESTS (added by the test patch; the agent never saw them):\n{clip(task.get('test_patch'), 8000)}",
        f"AGENT'S FINAL PATCH:\n{clip(patch or '(empty)', 8000)}",
        f"GRADING TEST OUTPUT ON THE AGENT'S PATCH:\n{clip(test_out or '(none)', 6000)}",
        f"RUN OUTCOME: {outcome}",
        f"THE AGENT'S INSTRUCTIONS (its system prompt, verbatim):\n{clip(system_of(main), 15_000)}",
        f"THE AGENT'S TOOLS:\n{tool_full(tools)}",
        f"HARNESS FACTS:\n{harness_facts(caps)}",
        f"THE AGENT'S RUN ({len(main)} main steps):\n{steps_text_v2(calls, main, res, tools_by_sha)}",
        "Return the JSON verdict."])


def already_read(action, main: list, k: int) -> bool:
    """A read_file correction whose region earlier reads of the same file returned (90% of its lines), with no edit
    to that file since and the results still in the agent's context at step k (after a compaction a re-read is new
    information again)."""
    name, args = action
    if name != "read_file":
        return False
    path = bcore.norm_path(next((args[x] for x in bcore.PATH_KEYS if args.get(x)), ""))
    span = bcore.read_span(args)
    covered: set = set()
    in_ctx = _ctx_ids(main[k])
    for c in main[:k]:
        tcs = convert.response_message(c["response"]).get("tool_calls") or []
        a = bcore.first_action(convert.response_message(c["response"]))
        if not a or bcore.norm_path(next((a[1].get(x) for x in bcore.PATH_KEYS if a[1].get(x)), "")) != path:
            continue
        if a[0] in ("edit_file", "write_file"):
            covered = set()
        elif a[0] == "read_file" and tcs and tcs[0].get("id") in in_ctx:
            s = bcore.read_span(a[1])
            covered |= set(range(s[0], s[1] + 1))
    want = set(range(span[0], span[1] + 1))
    return len(want & covered) >= 0.9 * len(want)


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


def validate(v: dict | None, main: list, tools_by_sha: dict, problem: str, v2: bool = False) -> str:
    """'ok' or why the verdict is not used. v2 also rejects tools that do not work for pool repos and reads of a
    region the agent already read."""
    if v2 and v and v.get("verdict") == "error":
        corr = v.get("correction") or {}
        if corr.get("name") in UNAVAILABLE_TOOLS:
            return "unavailable_tool"
        args = corr.get("arguments") if isinstance(corr.get("arguments"), dict) else bcore.parse_args(corr.get("arguments"))
        k = v.get("step")
        if isinstance(k, int) and 0 <= k < len(main) and already_read((corr.get("name"), args), main, k):
            return "already_read"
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
    seen = convert._seen_text(msgs) + " " + (problem or "")
    if not bcore.visible_paths_ok((name, args), seen):
        return "unseen_target"
    if v2 and not bcore.visible_patterns_ok((name, args), seen):
        return "unseen_pattern"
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
    v2 = a.prompt == "v2"
    req = dict(model=f"openai/{a.model}", messages=[{"role": "system", "content": SYSTEM_V2 if v2 else SYSTEM},
                                                    {"role": "user", "content": item["prompt"]}],
               api_base=a.api_base, api_key=key, timeout=a.timeout, temperature=0.0,
               max_tokens=32000 if v2 else 12000,  # thinking counts: v1 had 2 runs end empty at 12000
               response_format={"type": "json_object"},
               extra_body={"thinking": {"type": "enabled"}} if v2 else
               {"chat_template_kwargs": {"enable_thinking": True}, "thinking_token_budget": 6000})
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
            rec = {"instance_id": iid, "prompt_version": a.prompt, "verdict": v,
                   "validation": validate(v, item["main"], item["tools_by_sha"], item["task"].get("problem_statement"),
                                          v2=v2),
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


def run_caps(run: Path) -> dict:
    """The student arm's eval_config caps (max_tool_calls, max_turns, max_time_minutes, timeout_seconds)."""
    prov = json.loads((run / "provenance.json").read_text()) if (run / "provenance.json").exists() else {}
    f = ROOT / "experiments" / str(prov.get("student_arm") or prov.get("arm")) / "bundle" / "eval_config.yaml"
    return {k: int(v) for k, v in re.findall(r"^\s*(\w+):\s*(\d+)\s*$", f.read_text(), re.M)} if f.exists() else {}


def load_items(a) -> dict:
    run = a.run
    tasks = {t["instance_id"]: t for t in map(json.loads, a.tasks.read_text().splitlines())}
    tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (run / "requests").glob("tools-*.json")}
    results = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines()]
    env = json.loads((run / "env.json").read_text()) if (run / "env.json").exists() else {}
    if env.get("split") not in (None, "pool") and not a.allow_any_task:
        raise SystemExit(f"run split is {env.get('split')!r}, not the training pool; refusing")
    banned = forbidden_ids()
    caps = run_caps(run)
    want = {l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()} if a.ids else None
    items = {}
    overflow = bcore.overflow_ids(run)
    for r in results:
        iid = r["instance_id"]
        if r.get("skipped") or r.get("resolved") or (r.get("ended_by") == "sandbox_error" and iid not in overflow) or \
                (want and iid not in want):
            continue
        if (iid in banned or iid not in tasks) and not a.allow_any_task:
            raise SystemExit(f"{iid}: not a training-pool task; refusing")
        log = run / "requests" / f"{iid}.jsonl"
        if not log.exists() or iid not in tasks:
            continue
        calls = sorted((json.loads(l) for l in log.read_text().splitlines()), key=lambda c: c["t"])
        main = convert.main_of(calls, tools_by_sha)
        if not main:
            continue
        pf = run / "patches" / f"{iid.replace('/', '__')}.patch"
        tf = run / "test_outputs" / iid
        tf = tf if tf.exists() else next(iter(sorted((run / "test_outputs").glob(f"{iid}*"))), None) \
            if (run / "test_outputs").exists() else None
        patch = pf.read_text() if pf.exists() else ""
        test_out = tf.read_text(errors="replace") if tf and tf.is_file() else ""
        tools = tools_by_sha[main[-1]["tools_sha"]]
        prompt = (build_prompt_v2(tasks[iid], calls, main, results_by_id(calls), tools, patch, test_out, r, caps,
                                  tools_by_sha)
                  if a.prompt == "v2" else build_prompt(tasks[iid], main, results_by_id(calls), tools, patch, test_out))
        items[iid] = {"task": tasks[iid], "main": main, "tools_by_sha": tools_by_sha, "prompt": prompt}
        if a.limit_tasks and len(items) >= a.limit_tasks:
            break
    return items


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="S1 student run dir (agent_eval --split pool)")
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/b/tasks.jsonl")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher", choices=sorted(bcore.TEACHERS), default="pro",
                    help="sets --model and the prices (explicit --model/--price-* override it)")
    ap.add_argument("--model")
    ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--max-usd", type=float, default=10.0)
    ap.add_argument("--prompt", choices=("v1", "v2"), default="v2",
                    help="v2: the agent's system prompt, full tool descriptions and results, sub-agent steps, harness "
                         "facts, decisive (not first) error")
    # deepseek-v4-pro list prices per 1M tokens at peak (api-docs.deepseek.com/quick_start/pricing, read 2026-11-21);
    # off-peak (weekends, and outside 01-04 and 06-10 UTC on weekdays) is half
    ap.add_argument("--price-hit", type=float)
    ap.add_argument("--price-miss", type=float)
    ap.add_argument("--price-out", type=float)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--timeout", type=float, default=900)
    ap.add_argument("--ids", type=Path)
    ap.add_argument("--limit-tasks", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--revalidate", action="store_true", help="re-check saved verdicts in --out; no API call")
    ap.add_argument("--allow-any-task", action="store_true", help="plumbing tests on non-pool runs only")
    a = ap.parse_args()
    t_model, t_hit, t_miss, t_out = bcore.TEACHERS[a.teacher]
    a.model = a.model or t_model
    a.price_hit = t_hit if a.price_hit is None else a.price_hit
    a.price_miss = t_miss if a.price_miss is None else a.price_miss
    a.price_out = t_out if a.price_out is None else a.price_out
    print(f"teacher {a.model}", flush=True)
    items = load_items(a)
    chars = sum(len(SYSTEM_V2 if a.prompt == "v2" else SYSTEM) + len(x["prompt"]) for x in items.values())
    out_tok = 9000 if a.prompt == "v2" else 5500  # v1 measured 5.5k completion tokens per run (thinking included)
    est = (chars / 3.6 * a.price_miss + len(items) * out_tok * a.price_out) / 1e6
    biggest = max((len(x["prompt"]) for x in items.values()), default=0)
    print(f"prompt {a.prompt} | failed runs to judge {len(items)} | prompt chars {chars:,} (~{chars / 3.6 / 1e6:.2f}M "
          f"tokens; largest ~{biggest / 3.6 / 1e3:.0f}k) | estimate ${est:.2f} at peak prices, ${est / 2:.2f} "
          f"off-peak (cap ${a.max_usd})", flush=True)
    if a.dry_run:
        return 0
    if a.revalidate:  # re-run validation on saved verdicts with the current checks; no API call, no key
        stats = {}
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True,
                                text=True).stdout.strip()
        for iid, it in items.items():
            f = a.out / f"{iid}.json"
            rec = json.loads(f.read_text()) if f.exists() else {}
            if "verdict" not in rec:
                continue
            new = validate(rec["verdict"], it["main"], it["tools_by_sha"], it["task"].get("problem_statement"),
                           v2=rec.get("prompt_version") == "v2")
            if new != rec.get("validation"):
                rec.setdefault("validation_history", []).append({"was": rec.get("validation"), "now": new,
                                                                 "git_commit": commit})
                rec["validation"] = new
                f.write_text(json.dumps(rec))
            stats[new] = stats.get(new, 0) + 1
        print("revalidated", stats, "| commit", commit)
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
        "api_base": a.api_base, "student_run": str(a.run), "git_commit": commit, "mock": a.mock, "prompt": a.prompt,
        "teacher": a.teacher,
        "prices_per_m": [a.price_hit, a.price_miss, a.price_out],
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
