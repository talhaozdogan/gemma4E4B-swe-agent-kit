# E013-run-tests-skill

**Hypothesis.** E012 (a prompt rule for reading test results) made the agent run its test after editing (no pytest
after the last edit 12 -> 4 on dev) but it then submitted on red more often (8 -> 13): E4B labels its own failures
"unrelated". The run-tests skill makes that call mechanical: it reruns every failing test on the original code
(edit reverted from a saved diff, then restored and checked) and prints VERDICT: FIX only for tests that pass on
the original and fail with the edit. It also picks the test files from the edited source files (wrong-path runs:
1/10 resolved in screen-1031). Expected: eval +0 to +2 over the in-session E004 control.

**Diff (vs E004).** agent.yaml: `skills: [skills/run-tests]`; bundle/skills/run-tests (from agent/skills, commit
of 2026-10-31). prompts/system.md section 3 replaced by "Verify With the run-tests Skill" (call with no args, act on
the verdict line); line 42's "or the test cannot run for pre-existing reasons" becomes "run-tests ends with
VERDICT: PASS (or no test could be found after one search)". Section 4's manual compile/import check unchanged.

**Pre-checks.** tools/skill_check.py on the 31 dev tasks (kernel ozdogant/skill-check): gold patch -> PASS, gold +
injected bug -> FIX, edit intact after every run, under 50 s, at concurrency 4 without the /workspace link.

**Mechanism metrics (dev).** run-tests calls per task; verdict distribution; after FIX, share of tasks with another
edit before submit; submits after FIX or with no run-tests after the last edit (control: red or empty last pytest).

**Pre-check results (2026-10-31, kernel ozdogant/skill-check v6, 31 dev tasks, concurrency 4, no /workspace link).**
Gold patch: PASS 23, CHECK 5 (intended behaviour changes: 4 of the v5 cases are tests the grader's test_patch
rewrites), UNKNOWN 1 (requests test file timeout), NO TARGETS 2; FIX 0. Gold + injected `raise`: FIX 14, CHECK 4,
PASS 7 (targets do not execute the line), NO TARGETS 2. Edit intact after every run (58/58), max 30 s, no stray
files. Earlier versions: v5 had 5 false FIX on gold (before the FIX/CHECK split); v4 found targets for 9/14 mutants
(before edited-name discovery).

**Skill versions.** screen-skills-dev (pushed 2026-10-31 21:08 UTC) runs run-tests v2 (commit 61baff9). run-tests v3
(commit 32114ca, synced into this bundle afterwards, prompt unchanged) is what screen-skills and the teacher pilot
use: AST edited names + IDF ranking + one-hop callers (dev: auto targets include the grader's test file 18/25 ->
21/25), a line trace of the changed lines (NOT RUN note before PASS), SyntaxError -> FIX, WRONG TARGET when no test
could run, continue on collection errors, timeout fallback to the top target. skill-check v9 (31 dev): gold PASS 24,
CHECK 6 (each an intended behaviour change the grader's test_patch rewrites), WRONG TARGET 1, FIX 0, UNKNOWN 0;
mutants FIX 17 (v6: 14), CHECK 3, PASS 6 (2 of them flagged NOT RUN), WRONG TARGET 1; max 29 s; edit intact 58/58.

**screen-skills-dev result (2026-10-31, skills v2, dev only, concurrency 4).** dev 4/31 (E004 in screen-1101b: 4/31;
overlap 3). Mechanism: run-tests called on 27/31 tasks, 44 calls, 0 call errors; FIX 5 -> edit 5/5, 0 submits after
FIX; CHECK 19 -> edit 14, submit 5; PASS 14 -> submit 14 (2 resolved); submits with run-tests after the last edit
20/28; direct pytest 5 (E004: 22). Failures of v2 found in the traces: 6 of the 19 CHECK were SyntaxError /
IndentationError in the agent's edit (v3: FIX); in 13 of 19 CHECK outputs the error line was cut off by pytest and
importlib frames or a long parametrize list (v3: repo frames only; v3.1: head + tail). Overflows 1 (E014: 5, E004: 1).
v3.1 (this bundle now): failure excerpt keeps head + tail; saved diff and stamp per repo path (the fixed /tmp path
could lose an edit when concurrent sandboxes share /tmp); run-tests writes a stamp (diff fingerprint, verdict).
