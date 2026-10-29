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

(pending)
