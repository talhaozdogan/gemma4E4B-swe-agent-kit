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

## Queue (ordered by expected eval gain per run; mechanisms from the E001 dev analysis)

| ID | Variable (one) | Mechanism metric | Expected | Status |
|---|---|---|---|---|
| E002-edit-protocol | Editing Protocol section in system.md | edit_errors/edits < 25% (E001: 49%) | +2–4 | running |
| E003-no-analyzer | remove the code_analyzer agent_tool | subagent_calls 0; time caps, overflows | +1–2 | running |
| E004-presubmit-check | prompt rule: py_compile + import the package before submit_patch; revert on failure | patches that fail at import or collection (E001 dev: 7) | +1–2 | built |
| E005-max-out-8k | sampling max_output_tokens 16384 → 8192 | context overflows (E001: 7/118) | +0–2 | built |
| E006-localize-skill | BM25 localize skill (agent/skills/localize) | wrong-file rate (E001 dev: 7/26) | +1–3 | needs prereqs |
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

Later candidates, not yet backed by data: temperature, thinking_budget, the "under 8–10 turns" line in system.md,
and a write-up of the docs_src pattern.

## Log

- 2026-10-30: campaign opened. E002 and E003 running in parallel (kernels ozdogant/e002-edit-protocol,
  ozdogant/e003-no-analyzer, pushed 09:57 UTC, pack v3). E004 and E005 built; they embed scorer_env with the
  /workspace symlink (pack v4), which affects only skill scripts, so they stay comparable with E001.
- Localization benchmark (tools/loc_eval.py, kernel ozdogant/loc-eval, CPU) on dev: E001's agent touched a gold
  file in 19/31 tasks (61%) and covered all gold files in 12/31; the localize skill must beat that at top 3.
