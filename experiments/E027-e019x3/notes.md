# E027-e019x3: three independent E019 runs per task, then select_best

User spec, 2026-11-29: skip E026, retire the staged locator+patcher pipeline; the new Step 4 baseline runs the E019
agent three times per task from a clean workspace and picks one change with a fixed hierarchy. Every task keeps all
three candidates (diffs, pytest failures, patch-checker verdicts, timings) for Step 5 (verifier_lora).

## Layout (bundle/agent.yaml, a SequentialAgent)

gate_1, run_1, gate_2, run_2, gate_3, run_3, finalizer.

- gate_k (greedy helper; get_status, submit_patch, x3-runner skill): get_status, then scripts/gate_k.py with
  calls_remaining and elapsed_s. The script records the previous run as cand_(k-1), resets the workspace (hard git
  reset to the baseline commit, untracked scratch files and every .pytest_cache removed, virtualenvs kept), and starts
  run_k unless it is past the start gate (run_2: 330 s, run_3: 390 s, scaled) or fewer than 45 tool calls are left.
  Then it applies the best candidate so far and the gate submits; the harness ends the task (submit + text reply).
- run_k: E019 (system.md with the issue on top and its submit lines rewritten; tools minus submit_patch; same code
  analyzer, check-patch, sampling). include_contents none: a run sees only its instructions and the gate's START line.
- finalizer: scripts/select_best.py records run_3, ranks, applies the winner; then submit_patch.

## What the harness forces (explained to the user before building)

1. No submit_patch in a run: the harness ends the task once a patch is submitted and any agent then replies with text.
2. Separate histories (independent runs, 32k context): a run never sees the harness's first message, so the issue text
   ({problem_description}) heads its instructions. It also misses the harness's hints (0 of the 75 pool tasks have
   hints), workspace layout and environment notes; the only allowed placeholder is {problem_description}.
3. A run cannot be cut off mid-way (E019 uses the harness's own tools): the gates only decide whether a run starts.
4. select_best cannot read shell output: test results come from pytest's own last-failed cache (read before every
   reset); the patch checker writes its verdict and a code fingerprint to the runner's state (its output unchanged),
   and a verdict counts only if the code did not change after it.

## Checks

- test_skills.py: 44/44 ALL OK (real pytest cache, checker output identical to E019's, reset keeps venvs, filter,
  consensus, tiebreak, start gates by time and calls, scale 1.6, missing args, repeated gate, late baseline, commits,
  nested caches, non-code changes, the 2-of-2 flag, reruns after FINAL).
- validate_bundle GO (worst-case warning 21 h: only if every task used 10 min); official compile OK.
- Offline: 26/75 with the bundle's own ranking on the three saved E019 runs.
