#!/usr/bin/env python3
"""Gold / empty patch calibration through the official swegemma Evaluator.

Phase 1 (the agent) is replaced; Phase 2 (verify_task: patch apply, protected-file reset,
test_patch, hermetic pytest, JUnit checks) runs unchanged, exactly as on the scorer.
  empty: config.skip_agent_patch (built-in) -> expect resolved = False
  gold:  _run_agent_sandbox returns task.patch  -> expect resolved = True

    python tools/calibrate.py --mode gold --data harness/comp --out eval/calibration/gold-mac
Writes the Evaluator's own task_results.jsonl / summary.json / test_outputs/ under --out.
"""
import argparse
import asyncio
import sys
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["gold", "empty"], required=True)
    ap.add_argument("--data", type=Path, required=True, help="competition data dir (tasks.jsonl, snapshots/, wheels/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--task-ids", nargs="+", default=None)
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--sandbox", choices=["subprocess", "docker"], default="subprocess")
    ap.add_argument("--fixes", action="store_true", help="apply tools/sandbox_fixes.py (src-layout .pth)")
    ap.add_argument("--verification-timeout", type=int, default=300, help="scorer value: 300")
    args = ap.parse_args()

    if args.fixes:
        sys.path.insert(0, str(Path(__file__).parent))
        import sandbox_fixes

        sandbox_fixes.apply()
    from adk_eval_core.tracing import SessionTrace
    from adk_submission import ModelRegistry
    from swegemma.config import EvalConfig
    from swegemma.evaluate import Evaluator

    args.out.mkdir(parents=True, exist_ok=True)
    config = EvalConfig(
        tasks_path=args.data / "tasks.jsonl",
        snapshots_dir=args.data / "snapshots",
        results_dir=args.out,
        submission_dir=args.out,  # unused: Phase 1 never compiles a submission here
        models=ModelRegistry(),
        sandbox=args.sandbox,
        verification_timeout_seconds=args.verification_timeout,
        task_ids=args.task_ids,
        skip_agent_patch=args.mode == "empty",
        concurrency=args.concurrency,
        graph_dir=str(args.data / "graphs"),
        embeddings_dir=str(args.data / "embeddings"),
        wheels_dir=args.data / "wheels",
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
