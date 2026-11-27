#!/usr/bin/env python3
"""patch-harness scripts/save_test.py (E023 Step 3a; locator_a, test writing on). No args.

locator_a writes its test for the issue with the built-in write_file (which only writes inside the project), as
issue_test.py. This script moves that file out of the project into the state dir (issue_tests.py), checks that it
parses and has test functions, and restores the project to the original code (safe_reset), which also undoes any
other file write_file changed. Two tries; then it gives up and locator_a ends. When the build ships probe_gold.json
next to this script (the probe only), probe_check.py then runs the saved tests on the original code and with the
task's official fix; the outcomes go to the state dir for the report and are never printed.
"""
import ast
import os
import shutil
import sys

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alt_state as S  # noqa: E402

NAME = "issue_test.py"
MAX_TRIES = 2


def find(repo: str):
    if os.path.isfile(os.path.join(repo, NAME)):
        return NAME
    return next((rel for rel in S.untracked() if os.path.basename(rel) == NAME), None)  # e.g. tests/issue_test.py


def main() -> int:
    st = S.load()
    msg = S.guard(st, "save_test")
    S.count_call(st, "save_test")
    if msg:
        S.save(st)
        print(msg)
        return 0
    if st.get("active_stage") != "locator_a":
        S.save(st)
        print("ERROR: save_test.py is for locator_a only.")
        return 0
    packet = bool((st.get("targets") or {}).get("a"))
    nxt = "output DONE" if packet else "now write the Target A packet with code-nav write_packet, then output DONE"
    if st.get("test_saved"):
        S.save(st)
        print(f"TEST SAVED already — {nxt}")
        return 0
    repo = S.repo()
    rel, names, src, problem = find(repo), [], "", None
    if rel is None:
        problem = f"there is no file {NAME} in the project folder. Write it with write_file, filepath {NAME}."
    else:
        src = open(os.path.join(repo, rel), encoding="utf-8", errors="replace").read()
        try:
            tree = ast.parse(src)
            names = [n.name for n in ast.walk(tree)
                     if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
            if not names:
                problem = f"{rel} has no test function: name each test function test_something."
        except SyntaxError as e:
            problem = f"{rel} line {e.lineno}: {e.msg}. Write the whole file again with write_file, filepath {NAME}."
    st["test_tries"] = st.get("test_tries", 0) + 1
    if problem:
        S.event(st, "test_not_saved", problem=problem[:200], tries=st["test_tries"], src=rel)
        if st["test_tries"] >= MAX_TRIES:
            st["test_gave_up"] = True
            st["stage_done"] = packet
            S.save(st)
            print(f"TEST NOT SAVED: {problem} No more tries — {nxt}")
            return 0
        S.save(st)
        print(f"TEST NOT SAVED: {problem} Then call save_test.py again.")
        return 0
    shutil.move(os.path.join(repo, rel), str(S.sdir() / "issue_tests.py"))
    S.safe_reset()
    st["test_saved"] = True
    st["stage_done"] = packet
    S.event(st, "test_saved", src=rel, tests=names[:20], chars=len(src), tries=st["test_tries"])
    S.save(st)
    gold = os.path.join(os.path.dirname(os.path.abspath(__file__)), "probe_gold.json")
    if os.path.exists(gold):  # the probe build only
        try:
            import probe_check
            probe_check.run(gold)
        except Exception as e:  # never let the probe's own check break the stage
            S._write("test_check.json", {"error": f"{type(e).__name__}: {e}"[:300]})
            S.safe_reset()
    print(f"TEST SAVED: {len(names)} test function(s) ({', '.join(names[:5])}) — {nxt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
