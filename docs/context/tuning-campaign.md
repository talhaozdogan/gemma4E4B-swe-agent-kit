# Harness tuning campaign (prompt, skills, parameters) before LoRA

Goal: get the most out of stock E4B through the bundle alone, so the LoRA stage starts from the best
prompt-only parent. The Nov 15 checkpoint compares fine-tuned E4B against this parent.
Started 2026-10-30 from E001 (eval 9/87, dev 5/31; experiments/E001-stock-e4b/dev-failures.md).

## Method

1. **Screen** one variable per experiment against E001. Run dev then eval, seed 0, on Kaggle 4×L4, with the same
   settings as the E001 baseline (`kaggle/ab-run/build.py <id>`). Each arm takes about 4 h of session time,
   about 8 quota hours. Read two things:
   - eval resolved, paired against E001;
   - the variable's own mechanism metric (drops.json totals: aggregates only on eval; traces on dev).
2. **Keep** a change when its mechanism metric moves as predicted and eval resolved does not fall by more than
   one task. A single seed can't show a 2–3 task gain as REAL: the referee needs at least 8 discordant pairs,
   so screening judges direction and mechanism, not significance.
3. **Stack** the kept changes into one bundle (E0xx-stack). Confirm it with seeds 0 1 2 against E001 seeds
   0 1 2. E001 seeds 1–2 also measure the noise floor. The stats-referee judges this step, and the daily
   submission confirms it.
4. **Re-fit the budget** (time and call caps) on the stacked bundle, since new rules add calls. The 12 h limit
   has about 6 h of headroom. Then run /budget-check.

**Method change (2026-10-30, after E002): greedy forward selection.** Each screen now changes one variable
against the current best bundle (E002) instead of E001, so a kept change is tested in the context it will ship in
and the stack builds as we go. A screen can still be judged against E001 too, since all runs share the eval set.
The confirmation step (3 seeds against E001's 3 seeds) is unchanged.

## Queue (ordered by expected eval gain per run; mechanisms from the E001 and E002 dev analyses)

| ID | Variable (one) | Mechanism metric | Expected | Status |
|---|---|---|---|---|
| E002-edit-protocol | Editing Protocol section in system.md | edit_errors/edits < 25% (E001: 49%) | +2–4 | **kept**: eval 10/87, dev 6/31, dev edit errors 32% |
| E003-no-analyzer | remove the code_analyzer agent_tool | subagent_calls 0; time caps, overflows | +1–2 | dropped for now (dev 4/31) |
| E004-presubmit-check | prompt rule: py_compile + import the package before submit_patch; revert on failure | broken patches (E002 dev: 4) | +1–2 | **kept, new parent** (screen-1031: eval 13 vs 13, broken patches 5 -> 1) |
| E005-max-out-8k | sampling max_output_tokens 16384 → 8192 | context overflows (E002 dev: 4) | +0–2 | hold (screen-1031: overflows 2 -> 0, eval 10 vs 13) |
| E008-edit-anchors | Editing Protocol v2: anchors from the latest read, no quote or backslash lines, no escapes | dev "not found" (E002: 26) | +0–2 | not stacked (not found 20 vs 21; partial eval 9/50 vs 6/50) |
| E009-reproduce-first | step 1b: /tmp repro script before and after the fix | right file, wrong fix (E002 dev: 9 of 25) | +1–3 | dropped (step followed in 2/31 dev tasks) |
| E010-grep-localize | step 1: grep for identifiers instead of search_similar_code | first localization call; wrong file (screen dev) | +0–2 | hold (screen-1101: eval 12 vs 13; search_similar_code 35 -> 14, gold file touched 21 vs 21) |
| E011-worked-example | one short brace-free example session in system.md | edit errors, check@end, pytest use | +0–2 | dropped (screen-1101: eval 11 vs 13; edit errors 46% -> 32%, overflows 3 -> 0) |
| E012-test-verdict | section 3: rule for reading the targeted test result (replaces "IGNORE IT" and the line-42 escape) | submits after a red or empty last pytest | +0–2 | dropped (screen-1101b: eval 15 vs 16; red submits 8 -> 13) |
| E013-run-tests-skill | test verification via the run-tests skill (auto targets, every failure rerun on the original code, VERDICT PASS/FIX/CHECK) | submits after FIX or with no run-tests after the last edit | +0–2 | bundle ready; skill-check (dev, no model) passed; needs GPU |
| E014-check-patch-skill | pre-submit check via the check-patch skill (syntax, import of edited modules, test/stray/debug files) instead of manual py_compile/import | check-patch before submit; calls before submit | +0–1 | bundle ready; skill-check OK 31/31 on gold; needs GPU |
| E006-localize-skill | BM25 localize skill v2 (agent/skills/localize) | wrong-file rate (E001 dev: 7/26) | +0–2 | prereqs done; lower priority (see log) |
| E007-docs-src-rule | prompt rule: create a missing module that the task's tests import (docs_src) | E001 dev: fastapi_14953, 15280 | +0–1 | idea |

Prerequisites for skill experiments (E006 and later):
- **Skill scripts and /workspace.** ADK runs skill scripts from a temporary directory (os.chdir) inside the
  sandbox. On the scorer (Docker), `/workspace` is a real path. Our subprocess sandbox only rewrites
  `/workspace` in command strings, so a script that opens `/workspace` fails locally but works on the scorer.
  Fix this in scorer_env first (concurrency is 1, so a per-task `/workspace` symlink works on Kaggle), or
  local numbers will understate skills.
- **Array arguments.** run_skill_script takes array-typed arguments. Forum 753973 (unofficial) reports that
  vLLM 0.19.1's gemma4 parser hangs on unquoted arrays containing `]`. Skill instructions should pass
  object (key-value) args, and the scripts should take long options.

Later candidates, not yet backed by data: temperature, thinking_budget, the "under 8–10 turns" line in system.md
(E009 may show whether it holds runs back), and a write-up of the docs_src pattern.

## Log

- 2026-10-30: campaign opened. E002 and E003 running in parallel (kernels ozdogant/e002-edit-protocol,
  ozdogant/e003-no-analyzer, pushed 09:57 UTC, pack v3). E004 and E005 built; they embed scorer_env with the
  /workspace symlink (pack v4), which affects only skill scripts, so they stay comparable with E001.
- Localization benchmark (tools/loc_eval.py, kernel ozdogant/loc-eval, CPU) on dev: E001's agent touched a gold
  file in 19/31 tasks (61%) and covered all gold files in 12/31; the localize skill must beat that at top 3.
- Localize skill benchmark (eval/results/loc-eval/, kernel ozdogant/loc-eval v6, dev 31):
  | variant | query | hit@1 | hit@3 | hit@5 | fn hit@5 |
  |---|---|---|---|---|---|
  | v1 | full issue | 13 | 16 | 18 | 14 |
  | v1 | identifiers | 12 | 18 | 19 | 17 |
  | v2 | full issue | 13 | 18 | 20 | 15 |
  | v2 | identifiers | 12 | 19 | 20 | 17 |
  v2 skips scripts/ and demo files and caps near-duplicate names (tutorial001..009) at 2; per task it is better
  on 8 comparisons and worse on 1. Short identifier queries beat the full issue at top 3. The skill alone
  (19/31 at top 3) is no better than the agent's own localization (19/31), but the two miss different tasks
  (union 24/31), so E006 tests the skill as an extra signal, after the prompt-only screens. Many fastapi issues
  are bare PR titles; no lexical method finds `_compat/v2.py` from them.
- Skill prerequisites done: /workspace symlink in scorer_env (pack v4, preflight asserts it); skills take
  key-value args (localize --query, run-tests --targets as one string), never lists.
- E002 done (kernel ozdogant/e002-edit-protocol, 4.2 h, concurrency 1): eval 10/87 vs 9/87, dev 6/31 vs 5/31
  (both NOISE). Mechanism moved: dev edit errors 49% -> 32%, "occurs N times" 20 -> 0, identical retries 14 -> 3.
  Costs: median eval calls 9 -> 14, dev overflows 1 -> 4. Kept; parent of the next screens.
- E002 dev failures (25): right file, wrong fix 9; wrong file 5 (+1); broken patch 4 (3 SyntaxError, 1 circular
  import); missing docs_src module 1; no patch 4. 22 of 26 remaining "not found" edits use text that is not in the
  last read (half in fastapi `Doc(...)` blocks with escapes). 9 of 25 failures never ran any code; all 6 resolved
  tasks ran pytest. These give E008 (anchors) and E009 (reproduce first); E004 and E005 re-parented onto E002.
- Run order note: compare partial eval counts in execution order (task_results.jsonl task_index), not eval.txt
  order. E001 first-N: 5/41, 7/69.
- 2026-10-31: screen-1031 v1 (pushed 00:20 UTC, ran ~01:12–02:05) is VOID. At concurrency 4 the /workspace symlink
  (dd1d160, for skill scripts) followed the latest exec, and swegemma's file tools resolve Path('/workspace'), so
  read_file/edit_file hit other tasks' sandboxes: E002 control dev 0/31, patch>0 0/31, edit errors 33/35. Then the
  2nd arm crashed (no server_info file when the vLLM server is reused). Cost ~1.8 quota h. Fixes: agent_eval removes
  the link at concurrency > 1 and fails fast when none of the first 8 tasks has a patch; ab-run writes server_info
  for every arm (stubbed dry run of 5 arms x 2 splits passes). v2 pushed 02:08 UTC. E002's real run (concurrency 1,
  scorer_env f15c0962, no link) is unaffected.
- 2026-10-31: screen-1031 v2 queued ~1 h for GPUs, ran from ~03:05 UTC. Healthy: E002 control dev patch>0 24/31
  (v1: 0/31). Control drift vs E002 at concurrency 1 (same bundle): dev resolved 3/31 vs 6/31, time caps 4-5 vs 0,
  sandbox errors 2 vs 0, edit errors 24/67 (36%) vs 27/84 (32%). Cause: 4 slots share one vLLM server, so calls run
  ~11.9 s vs 7.2 s per call per slot and the bundle's 4-min session cap binds earlier. Consequences: (1) arms judged
  ONLY against the in-session control; (2) the screen is biased against arms that spend more calls (E004 check,
  E009 repro), so a loss there is not conclusive, while a win must still pass 3 seeds at concurrency 1; (3) at this
  speed 5 arms x (31+87) tasks need ~8 h, so the 5.5 h cap gives dev for all arms, eval for E002/E004/E005, part of
  E008 and likely none of E009 (split order dev-all-arms then eval arm by arm). Next screen: scale the session cap
  by the measured slowdown for all arms equally, or run 2 arms per session.
- 2026-10-31: screen-1031 v2 done (5.6 h, COMPLETE). Eval (in-session control E002 13/87): E004 13 (4 vs 4),
  E005 10 (3 vs 6), E008 9/50 vs 6/50 on its 50 tasks (5 vs 2), E009 not reached. Dev mechanisms (scratch
  arms.py/edits.py/notfound.py): E004 broken patches 5 -> 1, patch>0 24 -> 27; E005 overflows 2 -> 0; E008 "not
  found" 20 vs 21 (escapes fell); E009 repro script in 2/31 tasks, never before the first edit. Decisions: E004
  kept (new parent), E005 hold, E008 not stacked, E009 dropped.
- Pattern: E4B does not follow added workflow steps (E009) and cannot copy text verbatim on demand (E008: 17/20
  misses not in the last read, merged docstring lines). Prompt rules that ask for a new behaviour fail; rules that
  remove a bad instruction or add a cheap check work (E002 uniqueness, E004 compile check). Copy fidelity and
  reproduction go to LoRA. Next prompt screens target instructions that point the model at the wrong thing
  (E010: step 1 recommends the weakest localization tool) and show the whole sequence once (E011).
- 2026-10-31: screen-1101 v1 pushed 09:00 UTC (control E004, E010, E011; concurrency 4, time-scale 1.6, 5.0 h; ~10 quota h of 19.5).
- 2026-10-31, dev traces of all five screen-1031 arms (155 runs, aggregate): the last pytest before submit_patch
  vs resolved: passed 10/57, failed or error 0/16, "no tests ran"/"file not found" 1/10, no pytest after the last
  edit 1/23. The agent submits after red tests: some are real failures from its own patch (AttributeError on an
  attribute it introduced, DID NOT RAISE), some are wrong test paths. system.md lines 31-32 ("IGNORE IT") and line 42
  ("or the test cannot run for pre-existing reasons") license this. Candidate E012-test-verdict: replace them with a
  rule for reading the result (pass = passed and no failed/errors; wrong path -> find the file; traceback through an
  edited file -> fix and rerun; unrelated -> ignore). Built after screen-1101 decides the parent. Mechanism metric:
  submits after a red or empty last pytest (dev: 26/155). Loops (exact repeat calls ~10%, mostly intended re-reads)
  do not justify a temperature experiment yet.
- 2026-10-31, screen-1101 (control E004, concurrency 4, time scale 1.6 verified in the run logs; canaries ok):
  E004 dev 3/31, eval 13/87 (same as screen-1031; same-bundle rerun discordant 5 vs 5). E010 eval 12 (4 vs 5,
  NOISE): search_similar_code 35 -> 14 but gold file touched 21 vs 21; hold. E011 eval 11 (0 vs 2, NOISE): edit
  errors 46% -> 32%, overflows 3 -> 0, never copied; stop rule met, dropped. Pattern update: both prompts changed
  the behaviour they aimed at, and neither moved eval. Fewer failed edits and a different search tool do not fix
  wrong fixes, which dominate (dev, screen-1101 pooled: 22 submits right after a failing pytest, 3 resolved; 40 with
  no pytest after the last edit, 4 resolved). The screen's noise floor is ~5 discordant per side on one seed, so
  +1-2 task effects are invisible; the next screen should test the biggest remaining lever (E012) only.
- 2026-10-31, screen-1101b (control E004, concurrency 4, time scale 1.6; canaries ok; scorer_env pinned to the pack's
  dd1d160 version after v1 failed the pack sha assert): E004 dev 4/31, eval 16/87 (13/87 in screen-1101: the same
  bundle spreads 3 tasks across sessions). E012 dev 3/31, eval 15/87 (4 vs 5, NOISE). The rule moved half its
  mechanism: no pytest after the last edit 12 -> 4, but submits on a red last pytest 8 -> 13 (E4B labels its own
  failures "unrelated"). Stop rule met; dropped. Pattern after E008-E012: prompt changes move the behaviour they
  target and never move eval beyond noise; rules that ask E4B for a new judgment fail. Prompt-only screening has
  reached its resolution limit (one seed, ~5 discordant per side). Next levers: training data (the pool is ready,
  training/PLAN.md 6c) and deterministic skill checks tested at concurrency 1. E004 stays the parent.
- 2026-10-31, deterministic skills. Prompt-only screening is at its resolution limit (E008-E012), and rules that ask
  E4B for a judgment fail, so verification moves into skill scripts. Infrastructure: ADK runs a skill as
  `cd <workspace> && python3 <wrapper>` inside the task's sandbox (AdkSandboxCodeExecutor), so the scripts now find the
  repo through $PWD and need no /workspace link; agent_eval allows skills at concurrency > 1 for such scripts.
  tools/skill_check.py (kernel ozdogant/skill-check, CPU, 31 dev tasks, concurrency 4, no link, no model) runs each
  skill through ADK's own executor in real sandboxes: all calls work, max 30 s (limit 60), the edit is intact after
  every run-tests (58/58), no stray files. Iterations on the evidence: v4 gold patch -> check-patch 4 false FIX (bare
  print regex, imports of new example files) -> fixed, OK 31/31; run-tests on gold 5 false FIX of 31 in v5, 4 of them
  tests that the grader's test_patch changes (intended behaviour changes) -> FIX now only when the error is raised in
  an edited file, CHECK when a passing test sees different behaviour. Mutants (raise inserted in the gold code) caught
  18/27 by run-tests in v5. localize: gold file in top 5 for 19/31 with the statement title only.
