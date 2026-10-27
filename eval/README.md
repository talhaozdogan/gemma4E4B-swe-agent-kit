# Evaluation

Frozen splits of the 129 dev tasks, made by `tools/freeze_splits.py` from a gold/empty calibration in the
scorer-like environment (`tools/scorer_env.py`: Python 3.13, the scorer's install mechanics, each task's
dependencies resolved from PyPI as of its month). Valid = gold resolves, empty does not. Genuinely invalid
(excluded): needs Python < 3.11, async tests with the official anyio plugin disabled, empty patch resolves. Dev tasks are never used
for training (training data comes from converted tasks and teacher runs).

- `holdout.txt` — ~50% of valid tasks, stratified by repo and single- vs multi-file fixes. Decides experiments.
- `shadow.txt` — ~25%, same stratification. A second, untouched check before a submission or final choice.
- `dev.txt` — the rest: pilots and debugging only. Contains the canaries.
- `invalid.txt` — every task that is not valid, with class and reason.

Canaries (`scorer_env.CANARIES`: httpx_3672, src layout; rich_3061, flat layout): every calibration and eval run
first runs their gold patches and aborts unless both pass.

Results layout: `results/<experiment-id>/<split>-s<seed>/` with `results.jsonl`, `durations.csv`,
`traces/`, `env.json` (wheelhouse versions, sandbox Python, scorer_env sha) and the exact evaluator command in
`command.txt`.

`results.jsonl` row: instance_id, resolved, duration_min, n_calls, ended_by, patch_bytes.
`durations.csv` columns: instance_id, minutes, setup_minutes.
