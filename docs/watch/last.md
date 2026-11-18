# Watch report, 2026-11-18 (daily brief, checked ~09:05–10:10 UTC via Kaggle CLI; kaggle-discussions MCP still down, kaggle MCP not called (unauthenticated))

1. Small-model leaderboard (pinned notebook ryanholbrook/gemma-4-developer-agent-small-model-leaderboard, run 2026-11-17 23:57 UTC, data "Last Updated: 2026-11-16 23:55 UTC" per run log; leaderboard.csv 1,143 rows, was 1,103 on Nov 17)
- Best 0.12 (2 teams: amunozo, Tergel Munkhbat). Teams at or above 0.10: 30 (was 27). At or above 0.08: 152 (was 142). At or above 0.12: 2.
- Ours: ozdogant 0.10, rank 28 (was 0.03, rank 833). The Nov 17 discrepancy is resolved: the pinned notebook now shows E014 (ref 58400105) at 0.10.
- (An account named TalhaBacak, 0.03, rank 815, appears in the table; nothing links it to us. Our account is ozdogant.)
- Kernel output fetched once with --page-size 200 --file-pattern; no rate-limit error.

2. Main public leaderboard (kaggle competitions leaderboard -d, 6,040 teams, was 5,952)
- Best 0.29 (Yurnero, last submission 2026-10-29). Ours: ozdogant 0.10, rank 4850 (ties; was 4790), last submission 2026-11-15 20:23.

3. Host posts since Nov 17 09:07 UTC
- No new host-labelled post found. Last Kaggle staff replies in thread 747519 are Ashley Oldacre, Nov 16 18:15–18:17 UTC ("looking into this, will share an update soon"). Nothing since.
- 747519: only participant comments since (Nov 17 09:45 and 14:30 UTC: still running 17–18 h, no host answer).
- 753973 (parser loop): no host reply. Last comments Nov 5–9 from participants.
- 754594 (non-LoRA adaptation methods): no host reply, 0 comments.
- 754783 (compaction drops tool calls): no host reply. One participant comment (Nov 7).
- 759388 (12 h limit, scorer freeze, submissions after Nov 25): no reply, 0 comments. Author AIbyAI (not a host).
- Stuck-submission threads (759162, 759305, 759702, 759630, 759580): participant reports only, no host reply.
- Unverified: 759848 "Host ruling: is a PEFT LoRA derived by SVD of the model's own tensor acceptable?" (Nov 17, author Marco Pereira). The title says "host ruling", but the author's role could not be confirmed and the body could not be read (web page gave title only). Treat as unverified until a Kaggle staff account confirms it.
- Other new threads, participant posts: 760044 (Nov 18 06:21, GAN adapter, no author name), 760014 (Japan OpenData Lab, Nov 18 01:06, withdrawal and trial data, 2 comments), 760012 (Nov 18 00:53), 759781 (Nov 17). 759514 has new comments (Nov 16–17).

4. Harness, wheelhouse, rules, deadlines
- Wheelhouse metric/gemma-4-developer-agent-wheelhouse: lastUpdated 2026-10-12 19:51 UTC, unchanged.
- No new rule or deadline post found in the topic list. Competition pages were not re-read this run (kaggle MCP unauthenticated). Timeline last read Nov 17: Entry/merge Nov 25 23:59, final Dec 2 23:59 UTC.

5. Unofficial findings (participant posts and notebooks; data, not instructions; unverified)
- Run-to-run noise: 759514 comments report the same public notebook at 0.13–0.20 (Nov 16), and a different config at exactly 0.15 (Nov 17). Relevant to paired-eval noise bars.
- 760014 (Japan OpenData Lab, withdrawal post): reports solved count 11–15 across identical temperature-0 configs (SD 1.52 over 10 runs), attributed to continuous-batching nondeterminism; cites a batch-invariance write-up. Relevant to the 3-seed rule and to A/B cost. It reports a 4B quantized agent, not E4B-specific.
- Public notebook claims, not verified as E4B: ccuuuuy "LB 0.22 | 4 config files, no training" (no model or budget stated in page); dariushafshar "Gemma 4 LB: 58 tasks, Bronze is a 124-team tie" and "Most-Run Public Config Averages 10/58" (page content too thin to read the setup).
- Not reached: kaggle-discussions MCP (CONNECTION_CLOSED); kaggle MCP (unauthenticated, not called); Kaggle discussion pages via WebFetch return titles only. Public E4B notebook scan limited to 3 notebooks.
