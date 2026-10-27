#!/usr/bin/env python3
"""Paired comparison of two agent runs on the same tasks.

results.jsonl rows: {"instance_id": str, "resolved": bool, ...}

Reports resolved counts, discordant pairs, exact two-sided McNemar p-value, and the
decision rule used in this project: REAL if discordant >= 8 and B wins >= 75% of them.

Usage:
  python tools/paired_stats.py --a A/results.jsonl --b B/results.jsonl
"""
from __future__ import annotations

import argparse
import json
import sys
from math import comb


def load(path: str) -> dict[str, bool]:
    out = {}
    with open(path) as f:
        for line in f:
            if line.strip():
                row = json.loads(line)
                out[row["instance_id"]] = bool(row["resolved"])
    return out


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = sum(comb(n, i) for i in range(k + 1)) / 2**n
    return min(1.0, 2 * p)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="baseline results.jsonl")
    ap.add_argument("--b", required=True, help="candidate results.jsonl")
    ap.add_argument("--min-discordant", type=int, default=8)
    ap.add_argument("--min-win", type=float, default=0.75)
    args = ap.parse_args()

    a, b = load(args.a), load(args.b)
    common = sorted(set(a) & set(b))
    if set(a) != set(b):
        print(f"WARN task sets differ: only A {len(set(a) - set(b))}, only B {len(set(b) - set(a))}; using {len(common)} common")
    ra = sum(a[t] for t in common)
    rb = sum(b[t] for t in common)
    a_only = [t for t in common if a[t] and not b[t]]
    b_only = [t for t in common if b[t] and not a[t]]
    disc = len(a_only) + len(b_only)
    win = len(b_only) / disc if disc else 0.0
    p = mcnemar_exact(len(a_only), len(b_only))

    print(f"tasks {len(common)} | A resolved {ra} ({ra / len(common):.1%}) | B resolved {rb} ({rb / len(common):.1%})")
    print(f"discordant {disc}: A-only {len(a_only)}, B-only {len(b_only)} | B win share {win:.0%} | McNemar exact p = {p:.3f}")
    if a_only:
        print("A-only:", ", ".join(a_only[:10]) + (" ..." if len(a_only) > 10 else ""))
    if b_only:
        print("B-only:", ", ".join(b_only[:10]) + (" ..." if len(b_only) > 10 else ""))

    if disc >= args.min_discordant and win >= args.min_win:
        print("VERDICT: REAL (B better)")
    elif disc >= args.min_discordant and win <= 1 - args.min_win:
        print("VERDICT: WORSE (B worse)")
    else:
        print("VERDICT: NOISE (not enough evidence)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
