# E025-fresh-views — notes

## Hypothesis

E024's post-mortem (eval/results/E024-alt-pairs/pool/postmortem/): repairs rarely produced a passing fix (5 of 51 saved
attempts; patcher_2 0 of 20), half the repair tasks fail the same old tests whatever the change, and repairs often
edit the failed attempt's lines after the reset. Agreement of 3+ attempts solved 9 of 11 picks, while picks decided
by "all old tests pass" solved 4 of 36. The user's spec (2026-11-29, second) drops repairs, makes six independent
fresh tries alternating two views, locks on any 3 identical valid attempts, and ranks consensus first. Expected: more
solves than E024's 16/75 on the same 75 tasks; judged against E019 in the same session.

## Exact changes from E024-alt-pairs

- alt_state: PAIR / REPAIRS / FRESH_VIEW and repair_target removed; VIEW = full for patcher_1/3/5, outline_tests for
  patcher_2/4/6 (file path line, the packet's imports and class skeleton blocks, "Existing test files:" paths without
  -k); packet_outline also drops the packet's test block (its -k filter names the target); new test_paths().
- Early lock (consensus): 3 valid candidates (syntax ok, no test/config files) with the same normalized diff; no
  test requirement. Winner = the ranking's first.
- Ranking (select_best, apply_best, lock): group size, then all passed, then share passed, then smallest diff, then
  earliest.
- Prompts: the try template for all six patchers (repair.md not used); per-stage focus line names the view.
- Temperatures: patcher_1..6 = 0.25, 0.35, 0.40, 0.50, 0.55, 0.55 (configs t025..t055, top_p 0.95).
- Unchanged: locator_a (prompt, config, code-nav text byte-identical to E023), nav.py, edit.py, finalizer prompt,
  gates, budgets, eval_config, logging.

## Checks (2026-11-29)

test_skills.py 137/137; validate_bundle GO; official compile OK. Offline re-rank of E024's saved attempts with E025's
rules: 16 -> 18 confirmed (range 18-21), 0 confirmed losses (only the selector; E025's attempts will differ).
