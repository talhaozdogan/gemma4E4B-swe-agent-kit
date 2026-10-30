#!/usr/bin/env python3
"""Run targeted pytest and print a short report. Stdlib only.

Usage: python run_tests.py --targets "tests/test_a.py tests/test_b.py::test_x" [--timeout SECONDS] [--repo /workspace]
"""
import argparse
import os
import re
import subprocess
import sys


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--targets", dest="targets_str", default="", help="space-separated test files or node IDs")
    ap.add_argument("--timeout", type=int, default=180)
    ap.add_argument("--repo", default="/workspace")
    ap.add_argument("--tail", type=int, default=30)
    args = ap.parse_args()
    args.targets = [*args.targets, *args.targets_str.split()]

    if not args.targets:
        print("REFUSED: give test files or node IDs; full-suite runs waste the task budget.")
        return 2

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-rfE", "-p", "no:cacheprovider",
           "--maxfail=5", *args.targets]
    try:
        proc = subprocess.run(cmd, cwd=args.repo, env=env, capture_output=True, text=True, timeout=args.timeout)
    except subprocess.TimeoutExpired:
        print(f"TIMEOUT after {args.timeout}s running: {' '.join(args.targets)}")
        print("Narrow the targets to specific test functions.")
        return 1

    out = (proc.stdout or "") + (proc.stderr or "")
    lines = out.splitlines()
    summary = next((l for l in reversed(lines) if re.search(r"\b(passed|failed|error|no tests ran)\b", l)), "")
    failed = [l for l in lines if l.startswith(("FAILED ", "ERROR "))]

    print(f"EXIT {proc.returncode}  {summary.strip('= ')}")
    for l in failed[:10]:
        print("  " + l[:200])
    if proc.returncode != 0:
        start = next((i for i, l in enumerate(lines) if l.startswith("_") and "_ " in l), None)
        chunk = lines[start:start + args.tail] if start is not None else lines[-args.tail:]
        print("--- first failure ---")
        for l in chunk:
            print(l[:200])
    return 0 if proc.returncode == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
