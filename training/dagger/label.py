#!/usr/bin/env python3
"""DAgger labels: the teacher's next turn at every state the student visited. Training data only.

    python training/dagger/label.py --run <student run dir> --out data/dagger/labels/<name> [--max-usd 30]
    python training/dagger/label.py ... --dry-run      # count states and estimate cost; no API call, no key needed

A student run dir comes from tools/agent_eval.py --split pool --log-requests (kaggle/dagger-rollout): results.jsonl,
requests/<iid>.jsonl (every LLM call: the exact messages, tools sha, params, response), requests/tools-*.json. For
each main-agent call (its tools include submit_patch; sub-agent and compaction calls are skipped) the teacher gets
the same request the student got, through the same client path the paid teacher runs used (ADK's LiteLLM call:
litellm.completion with model openai/<teacher>, the logged messages and tools, and the bundle's sampling params), so
its answer is what the teacher would have done in the student's place. One label per state; the student's own
action is what was executed (DAgger with the student in control, labels offline: no API latency in GPU sessions).

Calls of one task go in order so DeepSeek's prefix cache hits; tasks run in parallel. Cost is computed from each
response's usage (cache hit / miss / output tokens) and the run stops issuing requests at --max-usd (resumable:
existing labels are kept and counted). The key comes from DEEPSEEK_API_KEY (or --key-env), is never printed or
written; a label line containing it is refused. Output: <out>/<iid>.jsonl ({k, t, response, usage, usd} or
{k, t, error}), <out>/provenance.json, <out>/summary.json."""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEV_REPOS = {"fastapi/fastapi", "Textualize/rich", "psf/requests", "encode/httpx"}


def forbidden_ids() -> set[str]:
    out = set()
    for name in ("dev.txt", "eval.txt", "invalid.txt"):
        p = ROOT / "eval" / name
        if p.exists():
            out |= {l.split()[0] for l in p.read_text().splitlines() if l.strip() and not l.startswith("#")}
    return out


def main_calls(calls: list, tools_by_sha: dict) -> list:
    """The main agent's calls in order (convert.py's rule: its tool list has submit_patch)."""
    return [c for c in sorted(calls, key=lambda c: c["t"])
            if any((t.get("function") or {}).get("name") == "submit_patch" for t in tools_by_sha[c["tools_sha"]])]


def plain(o):
    return o.model_dump() if hasattr(o, "model_dump") else dict(o) if hasattr(o, "keys") else str(o)


class Budget:
    def __init__(self, max_usd: float, prices: tuple[float, float, float]):
        self.max_usd, self.prices, self.spent, self.lock, self.stop = max_usd, prices, 0.0, threading.Lock(), None

    def cost(self, usage: dict) -> float:
        hit_p, miss_p, out_p = self.prices
        hit = usage.get("prompt_cache_hit_tokens")
        miss = usage.get("prompt_cache_miss_tokens")
        if hit is None or miss is None:  # no cache fields: count the whole prompt as a miss (upper bound)
            hit, miss = 0, usage.get("prompt_tokens") or 0
        return (hit * hit_p + miss * miss_p + (usage.get("completion_tokens") or 0) * out_p) / 1e6

    def add(self, usd: float):
        with self.lock:
            self.spent += usd
            if self.spent >= self.max_usd and not self.stop:
                self.stop = f"spend cap ${self.max_usd} reached (${self.spent:.2f})"

    def ok(self) -> bool:
        return not self.stop


def label_task(iid, calls, tools_by_sha, a, budget, key, done_k, out_file, stats):
    import litellm

    for k, c in enumerate(calls[: a.max_states]):
        if k in done_k:
            continue
        if not budget.ok():
            return
        params = dict(c.get("params") or {})
        req = dict(model=f"openai/{a.teacher_model}", messages=c["messages"], tools=tools_by_sha[c["tools_sha"]] or None,
                   api_base=a.api_base, api_key=key, timeout=a.timeout, **params)
        if a.mock:
            req["mock_response"] = "mock"
        line, t0 = None, time.time()
        for attempt in range(5):
            try:
                resp = plain(litellm.completion(**req))
                usage = resp.get("usage") or {}
                usd = budget.cost(usage)
                budget.add(usd)
                line = {"k": k, "t": c["t"], "latency_s": round(time.time() - t0, 2), "usage": usage,
                        "usd": round(usd, 6), "response": resp}
                break
            except Exception as e:  # never print the request (it holds the key)
                code = getattr(e, "status_code", None)
                msg = f"{type(e).__name__} {code}: {str(e)[:300]}".replace(key, "<key>") if key else str(e)[:300]
                if code == 402 or "Insufficient Balance" in msg:
                    budget.stop = "insufficient balance (HTTP 402)"
                    return
                if code in (400, 401, 403, 404, 413, 422) or attempt == 4:
                    line = {"k": k, "t": c["t"], "error": msg}
                    break
                time.sleep(min(60, 5 * 2 ** attempt))
        text = json.dumps(line, default=plain)
        if key and key in text:
            raise RuntimeError("a label line would contain the API key; not written")
        with open(out_file, "a") as f:
            f.write(text + "\n")
        with budget.lock:
            stats["labelled" if "response" in line else "errors"] += 1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True, help="student run dir (agent_eval --split pool --log-requests)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--teacher-model", default="deepseek-v4-pro")
    ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
    ap.add_argument("--key-env", default="DEEPSEEK_API_KEY")
    ap.add_argument("--max-usd", type=float, default=30.0, help="hard cap; the user approved up to ~$30 (Nov 19)")
    ap.add_argument("--price-hit", type=float, default=0.10, help="$/M cached input tokens (conservative)")
    ap.add_argument("--price-miss", type=float, default=0.435, help="$/M uncached input tokens (V4 Pro list price)")
    ap.add_argument("--price-out", type=float, default=0.87, help="$/M output tokens")
    ap.add_argument("--max-states", type=int, default=80, help="label at most this many main calls per task")
    ap.add_argument("--workers", type=int, default=8, help="tasks in parallel (calls of one task stay in order)")
    ap.add_argument("--limit-tasks", type=int, help="first N tasks only (plumbing tests)")
    ap.add_argument("--ids", type=Path, help="only these instance ids")
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--dry-run", action="store_true", help="count states, estimate cost; no API call")
    ap.add_argument("--mock", action="store_true", help="litellm mock_response: exercises the call path, no API call")
    ap.add_argument("--allow-any-task", action="store_true", help="plumbing tests on non-pool logs only")
    a = ap.parse_args()

    run = a.run
    tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (run / "requests").glob("tools-*.json")}
    results = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines()]
    repos = {r["instance_id"]: r.get("repo") for r in map(json.loads, (run / "task_results.jsonl").read_text().splitlines())} \
        if (run / "task_results.jsonl").exists() else {}
    env = json.loads((run / "env.json").read_text()) if (run / "env.json").exists() else {}
    if env.get("split") not in (None, "pool") and not a.allow_any_task:
        raise SystemExit(f"run split is {env.get('split')!r}, not the training pool; refusing")
    banned = forbidden_ids()
    ids = [r["instance_id"] for r in results if not r.get("skipped")]
    if a.ids:
        want = {l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()}
        ids = [i for i in ids if i in want]
    ids = ids[: a.limit_tasks] if a.limit_tasks else ids
    tasks = {}
    for iid in ids:
        if (iid in banned or repos.get(iid) in DEV_REPOS) and not a.allow_any_task:
            raise SystemExit(f"{iid}: dev/eval task in DAgger input; refusing")
        log = run / "requests" / f"{iid}.jsonl"
        if log.exists():
            tasks[iid] = main_calls([json.loads(l) for l in log.read_text().splitlines()], tools_by_sha)
    n_states = sum(min(len(c), a.max_states) for c in tasks.values())
    prompt_tok = sum((c.get("response") or {}).get("usage", {}).get("prompt_tokens") or 0
                     for cs in tasks.values() for c in cs[: a.max_states])
    # paid teacher runs: ~85-90% of prompt tokens were cache hits; estimate with 80% and ~400 output tokens per call
    est = (prompt_tok * (0.8 * a.price_hit + 0.2 * a.price_miss) + n_states * 400 * a.price_out) / 1e6
    print(f"tasks {len(tasks)} | states {n_states} | student prompt tokens {prompt_tok:,} | estimate ${est:.2f} "
          f"(cap ${a.max_usd})", flush=True)
    if a.dry_run:
        return 0
    key = None if a.mock else os.environ.get(a.key_env)
    if not a.mock and not key:
        raise SystemExit(f"{a.key_env} is not set (load it into the environment without printing it)")
    import litellm

    litellm.drop_params = True
    a.out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    prov = {"kind": "DAgger teacher labels at student-visited states (training data)", "teacher_model": a.teacher_model,
            "api_base": a.api_base, "student_run": str(run), "student_env": {k: env.get(k) for k in ("bundle", "model", "server")},
            "max_states": a.max_states, "git_commit": commit, "mock": a.mock,
            "started_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (a.out / "provenance.json").write_text(json.dumps(prov, indent=1, default=str))
    budget = Budget(a.max_usd, (a.price_hit, a.price_miss, a.price_out))
    done, stats = {}, {"labelled": 0, "errors": 0}
    for iid in tasks:  # resume: keep earlier labels and their spend
        f = a.out / f"{iid}.jsonl"
        lines = [json.loads(l) for l in f.read_text().splitlines()] if f.exists() else []
        done[iid] = {x["k"] for x in lines if "response" in x}
        if lines:  # drop earlier errors so they are retried
            f.write_text("".join(json.dumps(x) + "\n" for x in lines if "response" in x))
        budget.spent += sum(x.get("usd") or 0 for x in lines)
    print(f"resume: {sum(map(len, done.values()))} labels kept, ${budget.spent:.2f} already spent", flush=True)
    t0 = time.time()
    with ThreadPoolExecutor(a.workers) as ex:
        futs = [ex.submit(label_task, iid, calls, tools_by_sha, a, budget, key, done[iid], a.out / f"{iid}.jsonl", stats)
                for iid, calls in tasks.items()]
        while any(not f.done() for f in futs):
            time.sleep(30)
            print(f"{(time.time() - t0) / 60:.0f} min | labelled {stats['labelled']} | errors {stats['errors']} | "
                  f"${budget.spent:.2f}" + (f" | STOP: {budget.stop}" if budget.stop else ""), flush=True)
        for f in futs:
            f.result()
    summary = {**stats, "usd": round(budget.spent, 4), "stop": budget.stop, "tasks": len(tasks), "states": n_states,
               "minutes": round((time.time() - t0) / 60, 1),
               "finished_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
    (a.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0 if not budget.stop or budget.stop.startswith("spend cap") else 1


if __name__ == "__main__":
    sys.exit(main())
