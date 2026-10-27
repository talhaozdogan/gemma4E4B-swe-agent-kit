# Training plan (E4B only)

Order: native teacher data → E4B LoRA fine-tuning → gates → (if it wins) on-policy distillation from the 31B or RL.
Data freeze Nov 12; fine-tuning checkpoint Nov 15; last training candidate ~Nov 24.

## 1. Data (teacher-runner, then data-engineer)

- Pilot (`/teacher-pilot`): DeepSeek V4 Flash, Qwen3-Coder-480B, Gemma 4 31B; 30 dev-set tasks × 3 samples (to choose a
  teacher; pilot trajectories are not training data).
- Full run with the winner (or a mix) on a rented CPU VM: ~10k attempts over the training pool (converted
  SWE-rebench / SWE-smith tasks + validated synthetic bugs; no dev tasks). Estimate with
  `tools/teacher_cost.py` and get the user's OK first.
- Keep resolved, minimal-diff runs within the E4B call cap; render in the Gemma chat format; ≤ 32k tokens;
  mask errored tool turns; exclude every dev task (eval/eval.txt, eval/dev.txt); dataset card with provenance.
- Ablation only: converted CoderForge / nebius trajectories (see data-engineer). Ships only if it wins.

## 2. E4B LoRA fine-tuning (trainer)

- Base: Gemma 4 E4B instruct bf16 (or a QAT-trained bf16 checkpoint if published).
- LoRA r=16, alpha=16 to start; lr ~1e-4; assistant-only loss; errored-turn masking; short-first curriculum;
  thinking off (matched to deployment). Ablate attention-only vs attention+MLP.
- Kaggle L4x4: internet off (ship wheels as a dataset), 12 h sessions, checkpoint and chain sessions.
- Standard PEFT safetensors. If Unsloth is used, gate 1 must prove vLLM applies the adapter.

## 3. Gates

- Gate 1 (`/serving-gate`): exact `gemma-4-e4b-it-qat-w4a16-ct` with the competition vLLM; greedy output differs
  from base; 28k-token prompt completes; KV cache, startup, tokens/s recorded.
- Gate 2 (`/run-eval` + stats-referee): paired eval set, 2 seeds; ≥ 8 discordant pairs and ≥ 75% won.

## 4. Nov 15 checkpoint

If fine-tuned E4B doesn't beat prompt-only E4B: change the data recipe first (teacher, filters, budget matching,
mixing in Gemma's own resolved runs) before trying distillation or RL.

## 5. Beyond fine-tuning (only if step 2 wins)

- On-policy distillation from the 31B: confirm tokenizers match (`tools/compare_tokenizers.py`; model card lists
  262k vocab for all sizes). E4B samples in the real harness; the 31B scores each student token (vLLM prompt
  logprobs); minimise per-token reverse KL. Needs the 31B served next to training: Kaggle L4x4 (tight) or a
  rented H100.
- RL: GRPO-style with an execution reward, timeouts penalised like failures; rollouts are minutes long, so keep
  the task set small and start from the fine-tuned adapter.
