---
name: localize
description: Rank the repository's source files and functions by relevance to the issue (BM25 plus identifier matching) and list related test files. Use as the first call on every task.
---

Call run_skill_script with skill_name localize, file_path scripts/localize.py, and args as key-value
pairs with one key, query. The query is a single string: every identifier, file name, error message and option
name the issue mentions, separated by spaces. Do not pass args as a list.

Output, under 60 lines:

- top files with scores (test files excluded)
- top functions and classes as path:start-end, including async functions
- test files related to the top files

Read the top two or three function ranges first with read_file (start_line, end_line). If none of them mention
the behaviour in the issue, search for exact strings from the issue (error messages, option names) with
grep -rn.
