#!/usr/bin/env python3
"""PreToolUse hook (Bash): block commands that can destroy days of work.

Exit code 2 blocks the call and shows stderr to Claude.
"""
import json
import re
import sys

BLOCKED = [
    (r"\bgit\s+push\b.*(--force\b|\s-f\b|--force-with-lease\b)", "Force pushes are blocked. Push normally or ask the user."),
    (r"\bgit\s+reset\s+--hard\b", "git reset --hard is blocked. Stash or commit instead."),
    (r"\bgit\s+clean\s+-[a-z]*f", "git clean -f is blocked."),
    (r"\brm\s+-[a-z]*r[a-z]*\s+.*\b(data|experiments|eval/results|training/data)\b", "Deleting data/, experiments/ or results is blocked."),
    (r"\brm\s+-[a-z]*r[a-z]*\s+(/|~|\$HOME)(\s|$)", "Recursive delete of / or home is blocked."),
]


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("tool_name") != "Bash":
        return 0
    command = (payload.get("tool_input") or {}).get("command", "")
    for pattern, message in BLOCKED:
        if re.search(pattern, command):
            print(f"[guard_bash] {message}\nCommand: {command}", file=sys.stderr)
            return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
