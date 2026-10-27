---
name: teacher-pilot
description: Run the teacher pilot — 2 or 3 open-weight teachers over API inside the official harness on 30 dev-set tasks × 3 samples each — and pick the teacher for the full data run. Use once the harness runs locally and the splits are frozen.
---

Pilot teachers: $ARGUMENTS (default: DeepSeek V4 Flash, Qwen3-Coder-480B, Gemma 4 31B)

1. Use 30 tasks from `eval/dev.txt` (fixed seed, saved to `training/pilot_tasks.txt`); never eval-set tasks.
   Pilot trajectories choose the teacher; they are not training data.
2. Estimate cost per teacher with `python tools/teacher_cost.py --attempts 90 --price-in <p> --price-out <p>`
   and show the user. Ask before running if the total exceeds $20.
3. Delegate generation to the `teacher-runner` subagent (pinned provider, non-thinking mode, one-line rationale
   before each tool call, call cap = E4B budget, wall-clock cap loosened).
4. Score each run with the official verifier. Table per teacher: resolve rate (with task count), calls used
   (mean, p90), trajectory tokens (mean, p90), share within the call cap, cost, failures by class.
5. Recommend a teacher, or a mix, with the reason. The question to answer: does the same-family 31B produce data
   E4B is more likely to imitate (shorter, simpler routes), or do stronger foreign teachers win on resolve rate?
6. Log the result in `docs/lab-notebook.md` and the choice in `docs/decisions.md`.
