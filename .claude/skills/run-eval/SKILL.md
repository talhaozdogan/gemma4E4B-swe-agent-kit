---
name: run-eval
description: Run the official evaluator for an experiment on the frozen splits (Kaggle L4x4 for numbers that count, local Mac E4B for debugging), then the budget model and the paired comparison against its parent.
---

Evaluate experiment: $ARGUMENTS

1. Delegate validation to `harness-validator`; stop on NO-GO.
2. Delegate the run to `experiment-runner` with the experiment ID. Use `target: kaggle` for anything that will
   inform a decision; `target: local` only to debug (never judged by the referee).
3. When results exist: `python tools/budget_model.py --durations eval/results/<ID>/holdout-s0/durations.csv --cap <cap>`.
4. Delegate the comparison with the parent to `stats-referee`, giving it only the two results paths per split and seed.
5. Delegate failure labelling to `trace-analyst`.
6. Append to `docs/lab-notebook.md`: date, ID, variable, target, resolved counts per split and seed, referee
   verdict, budget risk, top failure class, decision (keep / drop / rerun).
