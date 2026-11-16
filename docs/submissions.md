# Submissions

| Date (UTC) | ID | Bundle sha256 (12) | Model | Eval | Public score | Note |
| --- | --- | --- | --- | --- | --- | --- |
| 2026-10-26 16:15 | baseline-probe (Kaggle 57672077) | — | gemma-4-31b-it-qat-w4a16-ct (confirmed by user 2026-10-27) | — | 0.03 | Official Getting Started notebook, unchanged |
| 2026-10-27 | E001-stock-e4b | ea6450c6b265 | gemma-4-e4b-it-qat-w4a16-ct, no adapter, 4 min / 40 calls | — | 0.03 (ref 57705122, submitted 15:09 UTC; checked 2026-10-29) | Probe: official sample, model + budget only; built by notebook ozdogant/e001-stock-e4b-submission v1 (sha matches) |
| 2026-10-30 16:47 | E002-edit-protocol | a4e95e7bc862 | gemma-4-e4b-it-qat-w4a16-ct, no adapter, 4 min / 40 calls | 10/87 (dev 6/31) | 0.03 (ref 57811776; checked 2026-10-31 15:43 UTC) | Probe requested by the user: E001 + Editing Protocol in system.md; zip built by notebook ozdogant/e002-edit-protocol-submission v1 (sha matches) |
| 2026-11-15 20:23 | E014-check-patch-skill | 8ac71358b2b1 | gemma-4-e4b-it-qat-w4a16-ct, no adapter, 4 min / 40 calls | 16/87 (dev 4/31; screen-skills, concurrency 4; E004 control 10/87) | 0.10 (ref 58400105; checked 2026-11-16 11:27 UTC) | Probe requested by the user: E004 + check-patch skill; also tests the local-vs-public gap; zip built by notebook ozdogant/e014-check-patch-skill-submission v1 (sha matches) |
