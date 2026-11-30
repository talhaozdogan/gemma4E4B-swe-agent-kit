#!/usr/bin/env python3
"""gate_1 (E030, x3-runner): record the previous run, reset the workspace and start run_1 (the gate then calls it as a tool), or finish early
(too late, too few tool calls, or the off-by-default 2-of-2 lock). Args: calls_remaining, elapsed_s (from get_status)."""
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x3_state as S  # noqa: E402


def main() -> int:
    calls, el = S.parse_args(sys.argv[1:])
    print(S.clip(S.gate(1, calls, el)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
