# Evaluation

Two frozen sets of the 129 dev tasks, made by `tools/freeze_splits.py` from a gold/empty calibration in the
scorer-like environment (`tools/scorer_env.py`: Python 3.13, the scorer's install mechanics, each task's
dependencies resolved from PyPI as of its date). Valid = gold resolves, empty does not. Genuinely invalid
(excluded): needs Python < 3.11, async tests with the official anyio plugin disabled, empty patch resolves; the
other gold failures are listed with causes in `invalid.txt`. No dev task is ever used for training.

- `eval.txt` (87) — scores only. Decides experiments. Never inspect individual tasks, traces or patches from
  eval runs: no per-task reading, no failure labelling, no prompt or skill tuned to a specific eval task. Only
  aggregate numbers and the paired statistics (tools/paired_stats.py) leave an eval run.
- `dev.txt` (31) — anything goes: debugging, trace reading, failure labelling, pilots. Contains the canaries.

The daily Kaggle submission is the confirmation step for a change that wins on eval.

Canaries (`scorer_env.CANARIES`: httpx_3672, src layout; rich_3061, flat layout): every calibration and eval run
first runs their gold patches and aborts unless both pass.

Results layout: `results/<experiment-id>/<set>-s<seed>/` (set = eval or dev) with `results.jsonl`,
`durations.csv`, `traces/`, `env.json` (wheelhouse versions, sandbox Python, scorer_env sha, deps environments)
and the exact evaluator command in `command.txt`.

`results.jsonl` row: instance_id, resolved, duration_min, n_calls, ended_by, patch_bytes.
`durations.csv` columns: instance_id, minutes, setup_minutes.
