---
name: budget-check
description: Estimate the risk that a bundle exceeds the 12-hour global limit, from measured per-task durations and the eval_config caps. Use before every submission and after any budget or prompt change.
---

Check the 12-hour risk for: $ARGUMENTS (a durations.csv path or an experiment ID)

1. Find `durations.csv` (columns: instance_id, minutes; optional setup_minutes).
2. Read `max_time_minutes` from `agent/eval_config.yaml` (or the experiment's copy).
3. Run: `python tools/budget_model.py --durations <csv> --cap <max_time_minutes> --inflate 1.2 --tasks 120`
4. Report P(total > 11 h), P(total > 12 h), median and p99 total hours.
5. Verdict: SAFE if P(>11 h) < 2%; otherwise propose the largest per-task cap that gets there,
   and how many tasks per run hit the cap today.
