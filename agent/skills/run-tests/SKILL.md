---
name: run-tests
description: Run only the named test files or test node IDs with pytest and print a condensed report. Refuses to run the whole suite. Use after every edit to verify the fix.
---

Call run_skill_script with skill_name run-tests, file_path scripts/run_tests.py, and args as key-value pairs:
targets (required) is one string of test files or node IDs separated by spaces, for example
tests/test_text.py::test_extend_tabs; timeout (optional) is seconds, default 180. Do not pass args as a list.

The report shows the pass/fail summary, the failing test names, and the tail of the first failure. It writes no
cache files into /workspace. It refuses to run without targets.
