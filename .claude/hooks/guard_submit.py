#!/usr/bin/env python3
"""PreToolUse hook (Bash): guard `kaggle competitions submit`.

Blocks the submit unless
  1. the file passed with -f/--file has a validation marker at .state/validated/<sha256>.ok
     (written by `tools/validate_bundle.py --zip`), and
  2. no submission is logged for today (UTC) in .state/submissions.log
     (the /submit-kaggle skill appends a line after a successful submit).

Exit code 2 blocks the call and shows stderr to Claude.
"""
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import sys
from pathlib import Path

ROOT = Path(os.environ.get("CLAUDE_PROJECT_DIR", ".")).resolve()
STATE = ROOT / ".state"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def submitted_today() -> str | None:
    log = STATE / "submissions.log"
    if not log.exists():
        return None
    today = dt.datetime.now(dt.timezone.utc).date().isoformat()
    for line in log.read_text().splitlines():
        if line.startswith(today):
            return line
    return None


def block(msg: str) -> int:
    print(f"[guard_submit] {msg}", file=sys.stderr)
    return 2


def main() -> int:
    try:
        payload = json.load(sys.stdin)
    except json.JSONDecodeError:
        return 0
    if payload.get("tool_name") != "Bash":
        return 0
    command = (payload.get("tool_input") or {}).get("command", "")
    if not re.search(r"\bkaggle\s+competitions\s+submit\b", command):
        return 0

    try:
        tokens = shlex.split(command)
    except ValueError:
        return block("Could not parse the submit command; run it through /submit-kaggle.")

    file_arg = None
    for i, tok in enumerate(tokens):
        if tok in ("-f", "--file") and i + 1 < len(tokens):
            file_arg = tokens[i + 1]
    if not file_arg:
        return block("Submit command has no -f <submission.zip>.")

    path = (ROOT / file_arg).resolve() if not os.path.isabs(file_arg) else Path(file_arg)
    if not path.exists():
        return block(f"{path} does not exist.")

    digest = sha256(path)
    marker = STATE / "validated" / f"{digest}.ok"
    if not marker.exists():
        return block(
            f"No validation marker for {path.name} (sha256 {digest[:12]}). "
            "Run: python tools/validate_bundle.py agent/ --zip " + file_arg
        )

    prior = submitted_today()
    if prior:
        return block(f"Today's slot (UTC) is already used: {prior}. Ask the user before overriding.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
