#!/usr/bin/env python3
"""Monte Carlo risk that a full hidden run exceeds the global time limit.

Bootstraps per-task durations measured locally (or on Kaggle), inflates them because hidden
private repos tend to be harder than the public dev repos, caps each at the per-task limit,
adds setup overhead, and sums over the hidden task count.

durations.csv columns: instance_id, minutes [, setup_minutes]

Usage:
  python tools/budget_model.py --durations eval/results/E001/holdout-s0/durations.csv \
      --cap 5 --inflate 1.2 --tasks 120
"""
from __future__ import annotations

import argparse
import csv
import random
import statistics
import sys


def load(path: str) -> tuple[list[float], list[float]]:
    minutes, setup = [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            minutes.append(float(row["minutes"]))
            if row.get("setup_minutes"):
                setup.append(float(row["setup_minutes"]))
    if not minutes:
        sys.exit("no rows in durations file")
    return minutes, setup


def simulate(minutes, setup, cap, inflate, tasks, setup_default, sims, seed):
    rng = random.Random(seed)
    totals = []
    for _ in range(sims):
        t = 0.0
        for _ in range(tasks):
            d = min(rng.choice(minutes) * inflate, cap)
            s = rng.choice(setup) if setup else setup_default
            t += d + s
        totals.append(t / 60)
    totals.sort()
    return totals


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--durations", required=True)
    ap.add_argument("--cap", type=float, required=True, help="per-task max_time_minutes")
    ap.add_argument("--inflate", type=float, default=1.2)
    ap.add_argument("--tasks", type=int, default=120)
    ap.add_argument("--setup", type=float, default=0.5, help="setup minutes per task if not in the CSV")
    ap.add_argument("--limit", type=float, default=12.0)
    ap.add_argument("--margin", type=float, default=11.0)
    ap.add_argument("--sims", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    minutes, setup = load(args.durations)
    totals = simulate(minutes, setup, args.cap, args.inflate, args.tasks, args.setup, args.sims, args.seed)
    p_margin = sum(t > args.margin for t in totals) / len(totals)
    p_limit = sum(t > args.limit for t in totals) / len(totals)
    hit_cap = sum(m * args.inflate >= args.cap for m in minutes) / len(minutes)

    print(f"tasks measured: {len(minutes)}; mean {statistics.mean(minutes):.2f} min; "
          f"p90 {sorted(minutes)[int(0.9 * (len(minutes) - 1))]:.2f} min; share hitting cap after inflation {hit_cap:.0%}")
    print(f"projected total for {args.tasks} tasks (inflate x{args.inflate}, cap {args.cap} min): "
          f"median {totals[len(totals) // 2]:.2f} h, p99 {totals[int(0.99 * (len(totals) - 1))]:.2f} h")
    print(f"P(total > {args.margin} h) = {p_margin:.2%}   P(total > {args.limit} h) = {p_limit:.2%}")

    if p_margin < 0.02:
        print("SAFE")
        return 0
    for cap in [c / 2 for c in range(int(args.cap * 2) - 1, 1, -1)]:
        t = simulate(minutes, setup, cap, args.inflate, args.tasks, args.setup, 4000, args.seed)
        if sum(x > args.margin for x in t) / len(t) < 0.02:
            print(f"UNSAFE — largest cap with P(> {args.margin} h) < 2%: {cap} min")
            return 1
    print("UNSAFE — no cap >= 1 min is safe; durations or setup are too long")
    return 1


if __name__ == "__main__":
    sys.exit(main())
