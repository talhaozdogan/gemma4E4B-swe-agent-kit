---
name: run-tests
description: Run the tests for the files you edited, compare every failure with the original code, and print a verdict (PASS, FIX, CHECK, WRONG TARGET). Use after every edit.
---

Call run_skill_script with skill_name run-tests and file_path scripts/run_tests.py. With no args it picks the test
files that match the source files you edited. To choose tests, pass args with one key, targets: one string of test
files or node IDs separated by spaces, for example tests/test_text.py::test_split. Do not pass args as a list.

It reruns each failing test on the original code (your edit is restored afterwards) and labels it CRASH IN YOUR
CODE, CHANGED (passed before your edit) or pre-existing. The last line is the verdict:

- VERDICT: PASS - the tests pass, or the only failures also fail on the original code.
- VERDICT: FIX - a test that passed before now raises an error inside a file you edited. Fix the source code.
- VERDICT: CHECK - a test that passed before now sees different behaviour. Keep your fix only if the issue asks for
  exactly that new behaviour; otherwise fix the source code. Never edit the test.
- VERDICT: WRONG TARGET or NO TARGETS - no test could run. Find the test file (grep -rl NAME tests | head -5) and
  pass it.
- VERDICT: UNKNOWN - timeout or no time to compare; read the printed failure.

Before a PASS it reports how many of your changed lines the tests executed. `NOT RUN` means none: the pass says
nothing about your fix, so run a test that calls the changed code or reproduce the issue with a script in /tmp.
It finishes in under a minute.
