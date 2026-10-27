#!/usr/bin/env python3
"""Pre-submit review of the working-tree diff. Stdlib only.

Usage: python check_patch.py [--repo /workspace]
"""
import argparse
import os
import re
import subprocess
import sys

PROTECTED = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|"
                       r"(^|/)(pytest\.ini|tox\.ini|setup\.cfg|noxfile\.py)$|(^|/)\.github/")
DEBUG = re.compile(r"^\+(?!\+\+).*\b(print\(|breakpoint\(|pdb\.set_trace|import pdb|ipdb)")


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/workspace")
    args = ap.parse_args()
    repo = args.repo
    problems = []

    status = git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
    changed = [l[3:].strip() for l in status if not l.startswith("??")]
    untracked = [l[3:].strip() for l in status if l.startswith("??")]

    stat = git(repo, "diff", "HEAD", "--stat").strip()
    print("DIFF STAT")
    print(stat if stat else "  (no tracked changes)")

    if not changed and not untracked:
        problems.append("empty diff: nothing would be submitted")

    for path in changed + untracked:
        if PROTECTED.search(path):
            problems.append(f"protected file touched: {path} (grader resets tests/config; revert unless it is new source)")

    for path in untracked:
        if path.endswith((".pyc", ".log", ".orig", ".rej", ".bak")) or "__pycache__" in path or path.startswith("tmp"):
            problems.append(f"stray file: {path} (delete it; untracked files enter the patch)")
        elif not PROTECTED.search(path):
            print(f"  note: new file {path} will be included; keep only if the fix needs it")

    diff = git(repo, "diff", "HEAD", "--unified=0")
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif DEBUG.search(line) and current and not PROTECTED.search(current):
            problems.append(f"debug output added in {current}: {line[1:].strip()[:100]}")

    for path in changed + untracked:
        full = os.path.join(repo, path)
        if path.endswith(".py") and os.path.isfile(full):
            try:
                with open(full, encoding="utf-8", errors="replace") as f:
                    compile(f.read(), path, "exec")
            except SyntaxError as e:
                problems.append(f"syntax error in {path}:{e.lineno}: {e.msg}")

    if problems:
        print("\nPROBLEMS")
        for p in problems[:20]:
            print("  - " + p)
        print("\nFIX")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
