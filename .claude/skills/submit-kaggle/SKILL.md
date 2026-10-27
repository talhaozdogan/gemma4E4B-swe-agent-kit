---
name: submit-kaggle
description: Validate, zip and submit an E4B bundle to the Kaggle competition, then log it. Spends the daily submission slot.
disable-model-invocation: true
---

Submit: $ARGUMENTS (experiment ID whose bundle to submit, or "probe" for a labelled probe)

Stop at the first failure and tell the user.

1. Evidence: the experiment has a stats-referee verdict of REAL on holdout and shadow, OR the user explicitly
   asked for a probe (say which in the message).
2. `/budget-check` verdict is SAFE for this bundle's measured E4B durations.
3. `harness-validator` says GO (model is `gemma-4-e4b-it-qat-w4a16-ct`).
4. Any adapter has passed `/serving-gate`.
5. Build: `python tools/validate_bundle.py agent/ --zip dist/<ID>.zip` (writes the validation marker).
6. Confirm with the user: bundle sha256, model, adapter, eval_config caps, message text.
7. Submit from the Kaggle notebook that builds the zip (the competition expects `/kaggle/working/submission.zip`),
   or with `kaggle competitions submit -c gemma-4-developer-agent -f dist/<ID>.zip -m "<ID> <sha12>"` if the
   CLI route works for this competition.
8. Append to `.state/submissions.log`: `<UTC date> <UTC time> <ID> <sha256> <message>`.
9. Add a row to `docs/submissions.md` (date, ID, sha, local holdout/shadow scores, public score: pending).

Later, record the public score (`kaggle competitions submissions -c gemma-4-developer-agent`) and compare it with
the small-model leaderboard.
