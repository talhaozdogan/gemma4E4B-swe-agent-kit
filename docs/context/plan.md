# Plan to Dec 2 (small-model track)

E4B fine-tuning results by Nov 15 decide the training path; everything that trains lands by Nov 27;
Nov 28 – Dec 2 is validation and final selection only.

## This week (Oct 26 – Nov 1)

- [x] Join, accept rules, download the data and the wheelhouse
- [x] Run the official Getting Started notebook unchanged and submit it as a probe
- [x] Gold and empty patch calibration on all 129 dev tasks (v1: valid 72 + 34 pending); splits frozen: holdout 38, train 68, invalid 23 (2026-10-27)
- [x] Calibration v2: 31/34 pending confirmed; final splits holdout 36 (fastapi 21, rich 15), train 66, invalid 27 (2026-10-27)
- [x] Scorer-like sandboxes (tools/scorer_env.py): calibration v4 valid 54/129; splits holdout 26, shadow 13, dev 15 (2026-10-27)
- [ ] Holdout is small (26): grow the evaluation set with converted tasks (docs/task-format.md) before trusting effects under ~5 tasks
- [x] Tokenizer check: E4B and 31B tokenizer.json identical; chat templates differ (2026-10-27)
- [x] Task-format spec: docs/task-format.md (2026-10-27)
- [x] Official harness installed on the Mac; gold/empty smoke on 3 tasks (rich valid; requests/httpx fail from host env)
- [ ] Teacher smoke: DeepSeek over API in the harness on 3 rich tasks (needs DEEPSEEK_API_KEY in .env)
- [ ] Local E4B server on the Mac (Oct 28)
- [ ] Prove skill scripts can read /workspace in the official sandbox
- [x] Submit a stock E4B probe (E001-stock-e4b, ref 57705122, 2026-10-27 15:09 UTC; score pending)
- [ ] Teacher pilot: 2–3 teachers × 30 training-pool tasks × 3 samples (include Gemma 4 31B)
- [ ] Paper go/no-go on Nov 1

## Nov 2 – 8

- Harness v1 for E4B: scripted flow, localize/run-tests/check-patch skills, budget fit; paired A/B vs prompt-only E4B
  on Kaggle L4x4; submit if it wins.
- Full teacher run on a rented CPU VM with the pilot winner.
- Label 30 failed E4B traces with the failure taxonomy; fix the top two classes.

## Nov 9 – 15

- Paper submitted by Nov 11 if it's a go.
- Training data frozen Nov 12 (dataset card with provenance).
- E4B LoRA fine-tuning on Kaggle L4x4; serving check (gate 1); paired holdout (gate 2); submit if both pass.
- **Nov 15 checkpoint:** if fine-tuned E4B doesn't beat prompt-only E4B, change the data recipe (teacher, filters,
  budget matching) before trying distillation or RL.

## Nov 16 – 24

- If fine-tuning wins: on-policy distillation from the 31B (confirm tokenizer match first) or GRPO-style RL with an
  execution reward; gates before any submission.
- Watch the small-model leaderboard; adjust if the bar moves.

## Nov 25 – 27

- Team merge by Nov 24 (gate is Nov 25). At most one structural change. Two scored E4B finalists.

## Nov 28 – Dec 2

- Freeze, validate both finalists, choose finals Dec 1 by holdout + shadow (public score as tiebreak). Upload nothing on Dec 2.
