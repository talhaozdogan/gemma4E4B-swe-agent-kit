# E001-stock-e4b

Stock E4B (official sample bundle, model + 4 min / 40 calls only). Public score 0.03 (ref 57705122).

## Baseline run on the local sets (approved by the user 2026-10-29, one Kaggle 4xL4 session)

Kernel `ozdogant/e001-stock-e4b-baseline` (built by `kaggle/e001-baseline/build.py`), in order, stopping at the
first failure:
1. Serving check: untrained rank-16 LoRA on the text model's q/k/v/o and gate/up/down (`tools/serving_check.py`),
   served with the scorer's LoRA flags. Pass = loads, >= 1 of 5 greedy outputs differ from base, ~28k-token
   prompt completes.
2. Dev (31), one task at a time; traces kept; scan for dropped tool calls (forum thread 753521).
3. Eval (87), scores only.

Settings for this and every later A/B run: `tools/agent_eval.py` (Getting Started serving config: vLLM 0.19.1
TP 4, max_model_len 32768, gemma4 parsers, gpu_memory_utilization 0.90, LoRA flags from adapters/; bundle
eval_config budgets; ADK compaction 15/2/14336/5 and context cache 2048/1800/10; concurrency 1; scorer_env
sandboxes, canaries before each split). No hypothesis: this is the parent every E4B change is compared with.

## Results

### Run 2 (kernel ozdogant/e001-stock-e4b-baseline v2, 2026-10-29 17:17–21:20 UTC, git 8b85b32): the baseline

Step 1 not repeated (passed in run 1). check_git preflight OK; canaries 2/2 on both splits.

| split | resolved | submitted | time cap | call cap | context overflow | patch > 0 | mean min (agent/total) | calls |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev (31) | 5 (16.1%) | 28 | 2 | 0 | 1 | 27 | 1.89 / 2.24 | 16.1 |
| eval (87) | 9 (10.3%) | 79 | 0 | 2 | 6 | 76 | 1.48 / 1.84 | 13.2 |

- Dropped tool calls: none. 0 thoughts with call markup on dev (593 thoughts, 552 calls) and eval (1382, 1275);
  0 failed submits.
- /budget-check on eval: agent loop only 3.70 h median, p99 4.18 h; agent + setup + verification 5.18 h median,
  p99 5.64 h (120 tasks, x1.2, cap 4 min). SAFE; about 6 h of the 12 h unused.
- Context overflow (max_output_tokens 16384 caps input at 16k): 7/118 tasks.
- Results: eval/results/E001-stock-e4b/{dev-s0,eval-s0}; dev traces and patches kept, eval aggregates only.

### Run 1 (kernel ozdogant/e001-stock-e4b-baseline v1, 2026-10-29 10:30–16:30 UTC): steps 2–3 INVALID

- Step 1 PASS (eval/results/E001-stock-e4b-run1-invalid/serving/serving_check.json): rank-16 probe on 258
  text-model modules (regex target; 148 ClippableLinear tower modules excluded) loads; 5/5 greedy outputs differ;
  24,165-token prompt completes in 5.7 s; decode 116 tok/s base, 90 tok/s with the adapter; KV cache 262,912
  tokens with the adapter (298,464 without).
- Steps 2–3: dev 0/31, eval 0/87, not a measurement. Every submit_patch failed with GitDiffError ("Not a git
  repository", exit 129; 84/84 calls on dev). Cause: our scorer_env sandbox extracted snapshots with Python
  tarfile as root, keeping the archive owner (uid 786478), so git refused the workspace (dubious ownership).
  The scorer uses `tar --no-same-owner`. The model then announced "submitted" and ended: no_submit 19/31 dev.
- Valid from run 1: no dropped tool calls on dev (0 thoughts with call markup across 667 thoughts, 554 parsed
  calls; one text match is quoted file content). 5/31 dev and 9/87 eval ended in ContextWindowExceededError:
  sampling.yaml max_output_tokens 16384 leaves 16,384 input tokens, below the 32k the context suggests.
- Durations are not usable for /budget-check (no verification ran, agents stopped early): 4.9 h projected, SAFE,
  but understated.
- Fix: tools/scorer_env.py extracts with `tar --no-same-owner --unlink-first`; tools/agent_eval.py aborts when
  each of the first 3 tasks has a failed submit_patch.
