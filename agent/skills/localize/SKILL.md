---
name: localize
description: Rank the repository's source files and functions by relevance to the issue text with BM25 and identifier matching, and list related test files. Use as the first call on every task.
---

Write the issue text to /tmp/issue.txt, then run this skill's script:

    python scripts/localize.py --repo /workspace --issue-file /tmp/issue.txt

Output, under 60 lines:

- top files with scores (test files excluded)
- top functions and classes as path:start-end, including async functions
- test files related to the top files

Read the top two or three function ranges first. If none of them mention the behaviour in the
issue, search for exact strings from the issue (error messages, option names) with grep -rn.
