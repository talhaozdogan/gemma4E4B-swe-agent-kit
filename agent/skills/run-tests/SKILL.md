---
name: run-tests
description: Run the tests for the files you edited, compare every failure with the original code, and print a verdict (PASS, FIX, WRONG TARGET). Use after every edit.
---

Call run_skill_script with skill_name run-tests and file_path scripts/run_tests.py. With no args it picks the test
files that match the source files you edited. To choose tests, pass args with one key, targets: one string of test
files or node IDs separated by spaces, for example tests/test_text.py::test_split. Do not pass args as a list.

It reruns each failing test on the original code (your edit is restored afterwards) and labels it BROKEN BY YOUR EDIT
or pre-existing. The last line is the verdict:

- VERDICT: PASS - the tests pass, or the only failures also fail on the original code.
- VERDICT: FIX - tests that pass on the original code fail with your edit. Fix the source code, never the test.
- VERDICT: WRONG TARGET or NO TARGETS - no tests ran. Find the test file (grep -rl NAME tests | head -5) and pass it.
- VERDICT: UNKNOWN - timeout or no time to compare; read the printed failure.

It refuses the whole suite and finishes in under a minute.
