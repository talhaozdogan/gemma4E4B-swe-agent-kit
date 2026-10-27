#!/usr/bin/env python3
"""Estimate the API cost of a teacher-trajectory run before spending money.

Model of one attempt: `calls` model calls; the prompt grows from `first_prompt` tokens by
`growth` tokens per call (previous output + new observation); each call emits `out` tokens.
With prefix caching, only the new tokens of each call are billed at the uncached rate.

Usage:
  python tools/teacher_cost.py --attempts 90 --price-in 0.14 --price-out 0.28
  python tools/teacher_cost.py --attempts 10000 --price-in 0.30 --price-out 1.00 --price-cached 0.10
"""
from __future__ import annotations

import argparse


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--attempts", type=int, required=True)
    ap.add_argument("--price-in", type=float, required=True, help="$ per million uncached input tokens")
    ap.add_argument("--price-out", type=float, required=True, help="$ per million output tokens")
    ap.add_argument("--price-cached", type=float, default=None, help="$ per million cached input tokens (omit if no caching)")
    ap.add_argument("--calls", type=int, default=30, help="model calls per attempt")
    ap.add_argument("--first-prompt", type=int, default=4000, help="tokens in the first prompt (system + tools + issue)")
    ap.add_argument("--growth", type=int, default=690, help="tokens added to the prompt per call (690 → ~14k average prompt)")
    ap.add_argument("--out", type=int, default=250, help="output tokens per call")
    args = ap.parse_args()

    prompts = [args.first_prompt + i * args.growth for i in range(args.calls)]
    inp = sum(prompts)
    new = args.first_prompt + (args.calls - 1) * args.growth  # tokens that are new across the attempt
    cached = inp - new
    out = args.calls * args.out

    n = args.attempts
    if args.price_cached is None:
        cost_in = n * inp * args.price_in / 1e6
        cache_note = "no caching"
    else:
        cost_in = n * (new * args.price_in + cached * args.price_cached) / 1e6
        cache_note = f"{cached / inp:.0%} of input billed as cached"
    cost_out = n * out * args.price_out / 1e6

    print(f"per attempt: {args.calls} calls, avg prompt {inp // args.calls:,} tokens, "
          f"input {inp:,} tokens, output {out:,} tokens ({cache_note})")
    print(f"{n:,} attempts: input {n * inp / 1e6:,.1f}M tokens, output {n * out / 1e6:,.2f}M tokens")
    print(f"estimated cost: input ${cost_in:,.2f} + output ${cost_out:,.2f} = ${cost_in + cost_out:,.2f}")
    if cost_in + cost_out > 20:
        print("NOTE: above $20 — ask the user before running.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
