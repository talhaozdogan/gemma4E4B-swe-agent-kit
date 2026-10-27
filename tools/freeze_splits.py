#!/usr/bin/env python3
"""Freeze eval/holdout.txt, eval/train.txt and eval/invalid.txt from a gold/empty calibration run.

A task is in the pool if gold resolves and empty does not, or if gold failed only on test-only
modules missing from the environment (PENDING_MODULES; re-checked by the next calibration run).
The holdout is drawn from the pool, stratified by repo x single/multi-file gold patch, with a
deterministic hash order, so re-running on the same inputs gives the same split.

    python tools/freeze_splits.py --cal eval/calibration/kaggle-v1/cal --tasks harness/comp/tasks.jsonl
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

PENDING_MODULES = {"inline_snapshot", "dirty_equals"}


def load(path: Path) -> dict[str, dict]:
    return {r["instance_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def files_touched(patch: str) -> set[str]:
    return {p for p in re.findall(r"^(?:---|\+\+\+) [ab]/(\S+)", patch, re.M)}


def failure_reason(log: Path) -> str:
    if not log.exists():
        return "no test log"
    text = log.read_text(errors="replace")
    mods = set(re.findall(r"No module named '([^']+)'", text))
    if mods:
        return "missing modules: " + ",".join(sorted(mods))
    if "ConnectionError" in text:
        return "network (ConnectionError)"
    m = re.search(r"^E\s+(\w+Error[^\n]{0,80})", text, re.M)
    return m.group(1).strip() if m else "tests failed"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", type=Path, required=True, help="dir with gold/ and empty/ Evaluator outputs")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--holdout", type=int, default=38)
    ap.add_argument("--seed", default="2026-10-27")
    args = ap.parse_args()

    gold = load(args.cal / "gold" / "task_results.jsonl")
    empty = load(args.cal / "empty" / "task_results.jsonl")
    tasks = load(args.tasks)

    pool, pending, invalid = [], [], {}
    for iid in sorted(tasks):
        g, e = gold[iid], empty[iid]
        if e["resolved"]:
            invalid[iid] = "empty patch resolves"
        elif g["resolved"]:
            pool.append(iid)
        else:
            reason = g["error"] or failure_reason(args.cal / "gold" / "test_outputs" / f"{iid}.log")
            mods = set(re.findall(r"[\w_]+", reason.split(":", 1)[1])) if reason.startswith("missing modules") else set()
            if mods and mods <= PENDING_MODULES:
                pool.append(iid)
                pending.append(iid)
            else:
                invalid[iid] = f"gold fails: {reason}"

    strata = defaultdict(list)
    for iid in pool:
        multi = len(files_touched(tasks[iid]["patch"])) > 1
        strata[(tasks[iid]["repo"], multi)].append(iid)
    for ids in strata.values():
        ids.sort(key=lambda i: hashlib.sha256(f"{args.seed}:{i}".encode()).hexdigest())

    # Largest-remainder allocation of the holdout across strata.
    quota = {k: args.holdout * len(v) / len(pool) for k, v in strata.items()}
    take = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True)[: args.holdout - sum(take.values())]:
        take[k] += 1
    holdout = sorted(i for k, ids in strata.items() for i in ids[: take[k]])
    train = sorted(set(pool) - set(holdout))

    src = f"# frozen {args.seed} from {args.cal} (seed {args.seed}); see eval/README.md\n"
    (args.out / "holdout.txt").write_text(src + "\n".join(holdout) + "\n")
    (args.out / "train.txt").write_text(src + "\n".join(train) + "\n")
    (args.out / "invalid.txt").write_text(
        src + "".join(f"{i}\t{tasks[i]['repo']}\t{r}\n" for i, r in sorted(invalid.items()))
    )
    (args.out / "pending.txt").write_text(
        f"# gold failed only on missing test modules {sorted(PENDING_MODULES)}; confirm in the next calibration run\n"
        + "\n".join(pending) + "\n"
    )

    print(f"pool {len(pool)} (pending deps {len(pending)}), invalid {len(invalid)}")
    for k in sorted(strata):
        n_hold = take[k]
        n_pend = sum(i in pending for i in strata[k][:n_hold])
        print(f"  {k[0]:18} {'multi' if k[1] else 'single':6} pool {len(strata[k]):3}  holdout {n_hold:2} ({n_pend} pending)")
    print(f"holdout {len(holdout)}, train {len(train)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
