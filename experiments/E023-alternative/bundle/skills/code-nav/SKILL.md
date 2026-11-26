---
name: code-nav
description: "Find, read and package the code to change: AST symbol search, line-numbered reading, test mapping and the target packet for later stages."
---

Call run_skill_script with skill_name code-nav, file_path scripts/nav.py and args mode plus one more key (file_path is always scripts/nav.py, never a repository file; args is an object, never one string):
- mode search, query: identifiers, error messages and file names from the issue -> Top-5 path::Name.
- mode read_symbol, symbol: path::Name (or path:start:end) -> the code with L123: line prefixes.
- mode find_tests, file: a source path -> existing test files that cover it.
- mode write_packet, sites: one to three path::Name separated by commas (locator stages only).
