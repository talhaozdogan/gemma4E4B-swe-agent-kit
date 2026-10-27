# Lab notebook

One dated entry per experiment or decision, newest first. Numbers always carry their run ID.

<!--
## YYYY-MM-DD — E001-baseline
- Variable: none (reproduce public baseline)
- Holdout s0/s1/s2: x/38, y/38, z/38 | Shadow: a/30
- Referee: n/a | Budget: P(>11 h) = 0.4%
- Top failure: NO_PATCH (n)
- Decision: keep as parent for E002
-->

## 2026-10-27 — setup, E001-stock-e4b, calibration plumbing

- E001-stock-e4b (probe, not an experiment with a parent): official sample_submission, model -> E4B (root and
  sub-agent), 31B sample adapters removed, eval_config 4 min / 40 calls; nothing else. Bundle sha256
  ea6450c6b265…; our validator GO, official validate_directory + compile_submission OK
  (tools/official_check.py); Kaggle notebook ozdogant/e001-stock-e4b-submission v1 rebuilt the identical zip.
  Worst case 9.0 h (validator projection). Public score: pending submission.
- Calibration plumbing (tools/calibrate.py, official Evaluator, Phase 2 unchanged), Mac smoke on 3 tasks,
  subprocess sandbox: gold 1/3 (rich_3061), empty 0/3. requests_6592 gold fails with 185 errors (missing
  `httpbin` fixture), httpx_3672 imports the host's httpx. Mac numbers are plumbing checks only.
  Results: eval/calibration/mac-smoke/{gold4,empty}.
- Full gold/empty calibration on 129 dev tasks pushed to Kaggle CPU: ozdogant/gemma4-gold-empty-calibration v1.
- Tokenizers E4B vs 31B identical; chat templates differ (31B adds an empty thought block when thinking is off).
- Small-model LB (as of 2026-10-25 23:58 UTC): top 0.10.
- Decision: freeze holdout from the Kaggle calibration; shadow set needs converted tasks (docs/task-format.md).
