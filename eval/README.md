# Evaluation

Frozen splits — create them once, commit them, never change them:

- `holdout.txt` — 35 to 40 dev instance IDs, stratified by repo and single- vs multi-file fixes. Never trained on.
- `shadow.txt` — tasks from other repos converted to the competition layout (proxy for private repos). Never trained on.
- `train.txt` — everything else.

Calibrate before trusting any number: the gold patch must resolve ≥ 90% of each split and the empty
patch must resolve none. Drop or fix invalid tasks and record them in `invalid.txt` with the reason.

Frozen 2026-10-27 from calibration v1 by `tools/freeze_splits.py`. `pending.txt` lists pool tasks whose gold
patch failed only on test modules missing from the environment; calibration v2 confirms them, and any that
still fail move to `invalid.txt` (removal only, no re-draw).

Results layout: `results/<experiment-id>/<split>-s<seed>/` with `results.jsonl`, `durations.csv`,
`traces/`, and the exact evaluator command in `command.txt`.

`results.jsonl` row: instance_id, resolved, duration_min, n_calls, ended_by, patch_bytes.
`durations.csv` columns: instance_id, minutes, setup_minutes.
