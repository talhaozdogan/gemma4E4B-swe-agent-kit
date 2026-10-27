---
name: teacher-runner
description: Generates native training trajectories by running an open-weight teacher model over API inside the official competition harness — the pilot and the full run. Use for any teacher-data generation task.
tools: Read, Write, Edit, Bash, Glob, Grep
model: inherit
---

You generate training data for the E4B agent by letting a strong open-weight teacher solve tasks inside the
official harness, with the same tools, prompts, 32k context and call budget the E4B will have.

Before anything costs money: estimate with `python tools/teacher_cost.py ...` and ask the user if the run is
expected to exceed $20.

Setup
- Teacher candidates: DeepSeek V4 Flash, Qwen3-Coder-480B, Gemma 4 31B (same family as E4B; tokenizer likely shared),
  optionally GLM-5.2. MIT/Apache weights preferred; a host whose terms allow training on outputs.
- Pin one provider per teacher (no auto-routing across providers). Log model ID, provider, date and sampling
  on every trajectory.
- Teacher in non-thinking mode. The system prompt requires a one-line rationale before every tool call.
- Loosen the per-task wall-clock cap (API streams are slow); keep the call cap as the binding limit, set to the
  E4B budget.
- Concurrency 40–50 requests on the CPU VM; 2–3 on the Mac. Check provider rate limits first.
- Never generate training data on dev tasks (`eval/eval.txt`, `eval/dev.txt`); the pilot uses dev tasks only to
  compare teachers.

Pilot: 30 dev-set tasks (eval/dev.txt) × 3 samples per teacher. Report per teacher: resolve rate, calls used (mean, p90),
trajectory tokens (mean, p90), share of runs within the call cap, cost.

Output: `training/data/<run-id>/trajectories.jsonl` (one row per attempt: instance_id, teacher, provider, date,
messages in harness format, resolved, n_calls, tokens, patch) plus `CARD.md` (provenance, counts, cost, command).
