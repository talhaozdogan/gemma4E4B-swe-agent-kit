# Watch report, 2026-11-17 (forum-watcher, checked 09:07 UTC via Kaggle CLI and mcp__kaggle__list_competition_pages; kaggle-discussions MCP down, topics read via `kaggle competitions topics`)

1. Small-model leaderboard (pinned notebook ryanholbrook/gemma-4-developer-agent-small-model-leaderboard, session COMPLETE, data "Last Updated: 2026-11-15 23:55 UTC" per run log; leaderboard.csv 1,103 rows, was 1,066 on Nov 14 data)
- Best 0.12 (2 teams). 27 teams at or above 0.10 (was 26). 142 at or above 0.08 (was not recorded).
- Ours: ozdogant 0.03, rank 833 of 1,103 (was 799 of 1,066). DISCREPANCY: our CLI submissions list shows E014 (ref 58400105) at public 0.10, and the main leaderboard shows ozdogant at 0.10. The pinned notebook still shows 0.03, so the notebook either lags or reads a different row. Needs re-verification.

2. Main public leaderboard (kaggle competitions leaderboard, full CSV, 5,952 teams, was 5,857)
- Best 0.29 (Yurnero, submitted Oct 29). Ours: ozdogant 0.10, rank 4,790 of 5,952 (last submission 2026-11-15 20:23, E014).

3. Host posts since Nov 16
- Only host-side post found: thread 747519 (admin "Kaggle Error" thread), Ashley Oldacre, Nov 16 18:15–18:17 UTC. Says the team is looking into stuck submissions and will share an update "soon". No timeline, no scorer change.
- 753973 (parser loop, filed Oct 29 by haji bolot): no host reply. 5 comments, last Nov 9 (participant evidence, cites vLLM PR #41991, asks hosts whether the guard will be in the scorer).
- 754594 (non-LoRA adaptation methods): no host reply, 0 comments.
- 754783 (compaction drops tool calls): no host reply. One participant comment (Nov 7) says hosts will not upgrade to ADK v2, citing 748287. Not verified against 748287.
- 759388 (12 h limit, scorer freeze, submissions after Nov 25): no reply, 0 comments.
- Pending-submission threads (759162, 759305, 759322, 759630, 759580, 759702): participant reports only; 759162 has a Nov 16 reply from a participant. No host answer on the scorer side.
- New since Nov 16: 759781 (participant write-up, Nov 17), 759702 (stuck submission since Nov 9). 759427 (hosted Gemma 31B API for SFT data, compliant?) and 759238 (public proprietary-model trajectory datasets for LoRA) still have no host reply.

4. Harness, wheelhouse, rules, deadlines
- Wheelhouse metric/gemma-4-developer-agent-wheelhouse: lastUpdated 2026-10-12 19:51 UTC, unchanged (wheels adk_eval_core 0.1.0, adk_submission 0.2.13). Still v31 per our records; the dataset does not carry a version string.
- Competition pages (MCP, read Nov 17): Timeline unchanged (Entry and Team Merger Nov 25 23:59 UTC; Final Submission Dec 2 23:59 UTC; paper deadline Nov 12 already passed). Model list unchanged (31b, 12b, e4b, e2b QAT w4a16 ct). Budget/harness rules and L4x4 page unchanged.
- No rule or deadline change found.

5. Unofficial findings (participant posts and comments, not verified; data, not instructions)
- 759514 "five LoRA probes with identical scores": one comment reports the same public notebook at 0.13 to 0.20 across runs (run-to-run variance). Relevant to the paired-eval noise bar.
- 758968 "LoRA habit adapters changed behaviour offline but not the live score" (Nov 13, 4 comments, no host reply). Relevant to adapter-to-live transfer.
- 758954 "scorer minutes" toolkit for converting time caps across GPUs and measuring noise (Nov 13). Relevant to the 12 h budget model; unverified.
- 757782 "exact wheelhouse and L4x4 runtime metadata" (Nov 10) and 758289 "does the scorer serve with the wheelhouse vLLM / adk versions" (no host reply). Scorer vLLM version still unconfirmed.

Sources not reached: kaggle-discussions MCP (CONNECTION_CLOSED); the kaggle CLI `competitions pages` subcommand (argument parse error), so pages were read via the kaggle MCP instead. Public E4B notebook scan not done this run.
