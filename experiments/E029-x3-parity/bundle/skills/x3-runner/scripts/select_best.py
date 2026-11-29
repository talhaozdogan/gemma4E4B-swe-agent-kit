#!/usr/bin/env python3
"""select_best (E027, x3-runner): record run_3, rank the candidates, apply the winner, write FINAL. Zero args.

Deterministic hierarchy (x3_state.rank, user spec 2026-11-29):
 (1) valid: a non-empty diff touching only non-test source files;
 (2) negative test filter: drop candidates whose own pytest runs left failed or errored tests (pytest's last-failed
     cache, read before each reset); "passed" and "no test run" count the same; if every valid candidate failed or
     errored, all are kept;
 (3) the largest group of candidates with the exact same normalized code diff (code files, whitespace ignored);
 (4) tiebreak: clean normal exit + last patch checker OK on the final code, then the earliest run (run_1 > run_2 >
     run_3). The smallest diff is never used.
The winner is applied to a reset workspace and FINAL written; the finalizer then calls submit_patch.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x3_state as S  # noqa: E402


def main() -> int:
    print(S.clip(S.finalize()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
