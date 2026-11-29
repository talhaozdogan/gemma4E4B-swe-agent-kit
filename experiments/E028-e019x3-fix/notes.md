# E028-e019x3-fix: E027 with its two runner bugs fixed

User decision, 2026-11-29, after the E027 pool run (ozdogant/e027-pool, 23/75): fix both bugs, then a pool run.

## What went wrong in E027

1. The analyzer's answer ended the run. In the runs the code analyzer is attached the way E019 attaches it
   (skip_summarization true), which makes its answer the run's final reply. E019 survives this because the harness
   then says "Please continue your work..." (15-16 times per 75 tasks); inside the three-run chain that message never
   comes, so the next gate starts. 91 of 220 runs ended this way, 87 with no change; on 11 tasks all three did.
2. The runs never saw the folder tree. The harness puts the 3-level directory tree in its first message, which a run
   does not see. 137 of 220 runs opened with search_similar_code (E019: 8-14 of 75), and in the pool the code graph is
   missing for 68 of 75 tasks, so they turned to the analyzer and then stopped (bug 1).

## The fixes (one experiment, both chosen by the user)

- make_bundle.py: run_k.yaml attaches code_analyzer.yaml with skip_summarization false. Its answer is now a normal tool
  result and the run goes on. E019's own bundle is untouched (still true there).
- x3_state.py: start_line(run) writes the harness's layout block to <repo>/.git/x3_layout.txt using the harness's own
  tree command (swegemma agent_runner.build_workspace_tree_command: find, 3 levels, pruned, 200 lines) and adds to the
  START line: "First run this command to see the directory tree of /workspace (up to 3 levels): cat
  /workspace/.git/x3_layout.txt". The file sits in git's own folder, so it is never part of a diff and survives the
  resets. With no tree (the harness then shows none) the START line is E027's.
- Not chosen: the gate copying the tree into its reply (3 copies of up to 200 lines per task; estimate median
  10.3-10.9 h, P(>11 h) 3-36%).

## Checks

- test_skills.py 54/54 ALL OK; validate_bundle GO; official compile OK (compiled analyzer tools: skip_summarization
  False in E028's runs, True in E027 and E019).
- Budget estimate (not measured): median 10.00 h, p99 10.93 h for 120 tasks, SAFE.
- Pool run: kaggle/e028-pool/build.py (a copy of kaggle/e027-pool/build.py with new defaults) -> ozdogant/e028-pool.
