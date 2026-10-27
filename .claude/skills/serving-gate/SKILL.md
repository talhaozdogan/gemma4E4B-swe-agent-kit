---
name: serving-gate
description: Gate 1 for any LoRA adapter — prove the competition vLLM actually loads and applies it on the exact E4B QAT checkpoint, with a long prompt, before it can enter an eval or submission.
---

Adapter to check: $ARGUMENTS (path under `agent/adapters/` or a training output)

1. Check files: `adapter_config.json` + `adapter_model.safetensors`; base model refers to Gemma 4 E4B; rank ≤ 128
   (the scorer starts vLLM with `--max-lora-rank 128 --max-loras 8`); note target modules.
2. Delegate to the `trainer` subagent to run a Kaggle L4x4 notebook (or the optional 4×L4 replica) that serves
   `gemma-4-e4b-it-qat-w4a16-ct` with the competition wheelhouse vLLM and the adapter enabled, then:
   - greedy (temperature 0) outputs on 5 fixed prompts, base vs adapter — they must differ;
   - one ~28k-token agent-style prompt completes without hanging;
   - record KV-cache size, startup time, tokens/s with and without the adapter.
3. PASS only if all three hold. Write the result to the experiment's notes.md and the adapter's README.
