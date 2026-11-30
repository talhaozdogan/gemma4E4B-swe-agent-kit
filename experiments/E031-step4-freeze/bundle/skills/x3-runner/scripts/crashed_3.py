#!/usr/bin/env python3
"""crashed_3 (E030, x3-runner): run_3 came back to gate_3 as a tool error (context overflow or any exception): mark it crashed
before the next gate records it and resets the workspace. Args: error_type (from the error result)."""
import os
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import x3_state as S  # noqa: E402


def main() -> int:
    a, et = sys.argv[1:], ''
    for i, x in enumerate(a):
        key, _, v = x.lstrip('-').partition('=')
        if key.replace('-', '_').lower() in ('error_type', 'error', 'type'):
            et = v or (a[i + 1] if i + 1 < len(a) else '')
            break
    print(S.clip(S.mark_crashed(3, et)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
