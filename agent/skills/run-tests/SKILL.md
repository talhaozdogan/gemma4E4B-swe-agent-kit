---
name: run-tests
description: Run only the named test files or test node IDs with pytest and print a condensed report. Refuses to run the whole suite. Use after every edit to verify the fix.
---

Run this skill's script with one or more test targets:

    python scripts/run_tests.py tests/test_module.py
    python scripts/run_tests.py tests/test_module.py::TestThing::test_case --timeout 120

The report shows the pass/fail summary, the failing test names, and the tail of the first
failure. It writes no cache files into /workspace. Never call it without targets.
