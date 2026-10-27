#!/usr/bin/env python3
"""Freeze eval/holdout.txt, eval/shadow.txt, eval/dev.txt and eval/invalid.txt from a gold/empty calibration.

Valid = gold resolves and empty does not, in the scorer-like environment (tools/scorer_env.py). The calibration
canaries go to the dev pool and are never drawn into holdout or shadow. The other valid tasks are split ~50/25/25 into holdout, shadow and the dev
pool (pilot and debugging only, never training), stratified by repo x single/multi-file gold patch with a
deterministic hash order, so re-running on the same inputs gives the same split.

    python tools/freeze_splits.py --cal eval/calibration/kaggle-v4/cal --tasks harness/comp/tasks.jsonl
"""
import argparse
import hashlib
import json
import re
from collections import defaultdict
from pathlib import Path

SPLITS = (("holdout", 0.50), ("shadow", 0.25), ("dev", 0.25))


def load(path: Path) -> dict[str, dict]:
    return {r["instance_id"]: r for r in map(json.loads, path.read_text().splitlines())}


def files_touched(patch: str) -> set[str]:
    return {p for p in re.findall(r"^(?:---|\+\+\+) [ab]/(\S+)", patch, re.M)}


def allocate(strata: dict, n_total: int, n: int) -> dict:
    """Largest-remainder allocation of n draws across strata."""
    quota = {k: n * len(v) / n_total for k, v in strata.items()}
    take = {k: min(int(q), len(strata[k])) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: quota[k] - take[k], reverse=True):
        if sum(take.values()) >= n:
            break
        if take[k] < len(strata[k]):
            take[k] += 1
    return take


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cal", type=Path, required=True, help="dir with gold/ and empty/ Evaluator outputs")
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--reasons", type=Path, help="TSV instance_id<TAB>class<TAB>reason for invalid tasks")
    ap.add_argument("--canaries", nargs="*", default=["httpx_3672", "rich_3061"])
    ap.add_argument("--out", type=Path, default=Path("eval"))
    ap.add_argument("--seed", default="2026-10-27")
    args = ap.parse_args()

    gold = load(args.cal / "gold" / "task_results.jsonl")
    empty = load(args.cal / "empty" / "task_results.jsonl")
    tasks = load(args.tasks)
    reasons = {}
    if args.reasons and args.reasons.exists():
        for line in args.reasons.read_text().splitlines():
            if line and not line.startswith("#"):
                iid, *rest = line.split("\t")
                reasons[iid] = "\t".join(rest)

    valid, invalid = [], {}
    for iid in sorted(tasks):
        g, e = gold[iid], empty[iid]
        if g["resolved"] and not e["resolved"]:
            valid.append(iid)
        else:
            invalid[iid] = reasons.get(iid) or ("empty patch resolves" if e["resolved"] else "gold fails")

    canaries = sorted(set(args.canaries) & set(valid))
    strata = defaultdict(list)
    for iid in valid:
        if iid in canaries:  # dev pool only; they are checked before every run anyway
            continue
        multi = len(files_touched(tasks[iid]["patch"])) > 1
        strata[(tasks[iid]["repo"], multi)].append(iid)
    for ids in strata.values():
        ids.sort(key=lambda i: hashlib.sha256(f"{args.seed}:{i}".encode()).hexdigest())

    out, cursor = {}, {k: 0 for k in strata}
    pool = len(valid) - len(canaries)
    remaining = pool
    for name, frac in SPLITS:
        n = round(pool * frac) if name != "dev" else remaining
        left = {k: v[cursor[k]:] for k, v in strata.items()}
        take = allocate(left, sum(map(len, left.values())), n)
        out[name] = sorted(i for k in strata for i in left[k][: take[k]])
        for k in strata:
            cursor[k] += take[k]
        remaining -= len(out[name])
    out["dev"] = sorted(out["dev"] + canaries)

    src = f"# frozen from {args.cal} (seed {args.seed}); see eval/README.md\n"
    for name, ids in out.items():
        (args.out / f"{name}.txt").write_text(src + "\n".join(ids) + "\n")
    (args.out / "invalid.txt").write_text(
        src + "# columns: instance_id, repo, class, reason\n"
        + "".join(f"{i}\t{tasks[i]['repo']}\t{r}\n" for i, r in sorted(invalid.items()))
    )

    print(f"valid {len(valid)} (canaries {canaries} -> dev), invalid {len(invalid)}")
    for k in sorted(strata):
        counts = " ".join(f"{n} {sum(i in out[n] for i in strata[k]):2}" for n, _ in SPLITS)
        print(f"  {k[0]:18} {'multi' if k[1] else 'single':6} valid {len(strata[k]):3}  {counts}")
    print(" ".join(f"{n} {len(v)}" for n, v in out.items()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
