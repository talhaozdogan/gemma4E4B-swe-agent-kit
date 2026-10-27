#!/usr/bin/env python3
"""Gold / empty patch calibration through the official swegemma Evaluator, in scorer-like sandboxes.

Phase 1 (the agent) is replaced; Phase 2 (verify_task: patch apply, protected-file reset,
test_patch, hermetic pytest, JUnit checks) runs unchanged, exactly as on the scorer.
  empty: config.skip_agent_patch (built-in) -> expect resolved = False
  gold:  _run_agent_sandbox returns task.patch  -> expect resolved = True

Sandboxes come from tools/scorer_env.py (Linux only; Python 3.13, the harness's own Docker setup path, each
task's dependencies resolved from PyPI as of its month). The canary tasks must pass gold first or the run aborts. Writes the Evaluator's own
task_results.jsonl / summary.json / test_outputs/ plus env.json (versions, scorer_env sha) under --out.

    python tools/calibrate.py --mode gold --data /kaggle/input/.../gemma-4-developer-agent --out cal/gold
Mac: `--stock-sandbox` for plumbing smoke tests only (host packages leak in; not comparable).
"""
import argparse
import asyncio
import json
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gold", "empty"], required=True)
    ap.add_argument("--data", type=Path, required=True, help="competition data dir (tasks.jsonl, snapshots/, wheels/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task-ids", nargs="+", default=None)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--verification-timeout", type=int, default=300, help="scorer value: 300")
    ap.add_argument("--stock-sandbox", action="store_true", help="Mac smoke only: swegemma's stock subprocess sandbox")
    ap.add_argument("--skip-canaries", action="store_true", help="only for a run that checks the canaries itself")
    args = ap.parse_args()

    sys.path.insert(0, str(Path(__file__).parent))
    import scorer_env
    from adk_eval_core.tracing import SessionTrace
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    args.out.mkdir(parents=True, exist_ok=True)
    if args.stock_sandbox:
        wheels, env = args.data / "wheels", {"sandbox": "stock subprocess (smoke only)"}
    else:
        wheels = scorer_env.apply(args.data)
        ids = None if args.task_ids is None else sorted(set(args.task_ids) | set(scorer_env.CANARIES))
        print("deps environments:", scorer_env.prepare(args.data, ids), flush=True)
        env = scorer_env.run_env()
        if not args.skip_canaries:
            scorer_env.check_canaries(args.data, wheels, args.out / "canaries", scorer_env.CANARIES)
    (args.out / "env.json").write_text(json.dumps({**env, "mode": args.mode, "argv": sys.argv}, indent=1))

    config = EvalConfig(
        tasks_path=args.data / "tasks.jsonl",
        snapshots_dir=args.data / "snapshots",
        results_dir=args.out,
        submission_dir=args.out,  # unused: Phase 1 never compiles a submission here
        models=ModelRegistry(),
        sandbox="subprocess",
        verification_timeout_seconds=args.verification_timeout,
        task_ids=args.task_ids,
        skip_agent_patch=args.mode == "empty",
        concurrency=args.concurrency,
        graph_dir=str(args.data / "graphs"),
        embeddings_dir=str(args.data / "embeddings"),
        wheels_dir=wheels,
        display_mode="quiet",
    )
    evaluator = Evaluator(config)

    if args.mode == "gold":
        async def gold_patch(task, snapshot_path, task_index, total_tasks, **kwargs):
            return task.patch, None, SessionTrace()

        evaluator._run_agent_sandbox = gold_patch

    result = asyncio.run(evaluator.run())
    print(f"{args.mode}: {result.resolved}/{result.total} resolved -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
