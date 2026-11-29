# E024-alt-pairs — notes

## Hypothesis

E023's Step 4 pool run (ozdogant/e023-step4-pool) found the right file in most tasks (Target A 91%) but lost them
to wrong fixes. Target B attempts landed in a right file only about 54% of the time. Picking chose a wrong-file
attempt over a right-file one in 6 tasks, and once (narwhals-2395) the stop-after-3-failures test count decided.
The user's spec of 2026-11-29 spends all six attempts on Target A, varies what each attempt is shown, repairs failed
attempts, stops early on a 3-way agreement, and ranks attempts by whether all existing tests pass rather than by how
many ran. Expected: more solves than E023's 20/75 on the same 75 tasks; judged against E019 in the same session.

## Exact changes from E023-alternative (src/ and make_bundle.py)

- Stages: locator_a, patcher_1..6, finalizer (locator_b and its prompt removed; locator_a's prompt, config and the
  code-nav skill text are byte-identical to E023's; nav.py only loses the locator_b and Target B branches).
- Pairs (alt_state PAIR / REPAIRS / VIEW / FRESH_VIEW): patcher_1 full packet; patcher_2 repairs cand_1 if failed,
  else fresh try from the packet without its TARGET blocks (file path, imports, class outline, test list); patcher_3
  Target A file path only; patcher_4 repairs cand_3 if failed, else fresh try from the file path; patcher_5 file path
  + existing test file paths; patcher_6 repairs cand_5 if failed (if cand_5 was never recorded: the failing candidate
  with the highest share of tests passed), else fresh try from the file + test paths. Repairs show the failed
  candidate's diff and test output plus the pair's view.
- "Failed": a test failed or errored, or the candidate is broken (syntax, test/config files). "All passed": tests
  ran (total > 0), none failed, no timeout. 0 tests run is neither (so no repair).
- Prompts: two templates, src/prompts/try.md (patcher_1/3/5) and repair.md (patcher_2/4/6), from E023's
  patcher_common.md; changes: packet description covers the file-only views, the reader may be called up to three
  times when the packet shows no code (first the file path alone for its outline); repair.md describes REPAIR and
  FRESH TRY. Each stage's prompt ends with its stage name, enter script and a one-line focus. finalizer.md loses the
  TIE / choose step.
- Temperature: patcher_2/4/6 0.55 (config "second"); others as E023 (patcher_1 0.0, patcher_3 0.3, patcher_5 0.8).
- Time gates, TAIL, RESERVE_CALLS, test budgets, eval_config: E023's values.
- Consensus lock (eval_candidate, after recording): 3 candidates passing all existing tests with the same normalized
  diff (alt_state.norm_diff: file names and +/- lines with spacing collapsed, blank lines, hunk headers and line
  numbers ignored) -> the ranking winner is applied and FINAL written (how consensus); later stages print
  FINAL_LOCKED, the finalizer is told to submit.
- select_best / apply_best (alt_state.ranking): valid candidates by (1) all passed, (2) normalized-diff group size,
  (3) smallest diff, then earliest; always APPLIED, no TIE; choose_a..f.py and alt_state.choose removed.
- Logging: cand_<k>.json adds pair, mode, view, repair_of, norm_diff; enter events carry pair/mode/view/repair_of.
  The pool notebook files each state dir under its task id and writes stage_timings.jsonl.

## Checks (2026-11-29)

test_skills.py 141/141 (new: views per stage, repair vs fresh choice, patcher_6 fallback, consensus 3 vs 2, failing
groups never lock, ranking order, normalized diff, outline view); validate_bundle GO; official compile OK.
