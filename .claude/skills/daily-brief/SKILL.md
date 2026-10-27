---
name: daily-brief
description: Morning status for the small-model track — days left, overnight runs, small-model leaderboard, forum changes, today's submission slot and the one decision for today.
---

Produce today's brief (under 25 lines), saved to `docs/briefs/<YYYY-MM-DD>.md`:

1. Days left until Nov 1 (paper go/no-go), Nov 12 (paper and data freeze), Nov 15 (fine-tuning checkpoint),
   Nov 25 (entry/merge gate), Dec 2 (final).
2. Overnight runs: `eval/results/*` changed in the last 24 h, resolved counts, referee verdicts.
3. Delegate to `forum-watcher`: small-model leaderboard (best E4B/E2B score and our position), host posts,
   harness or wheelhouse changes.
4. Submission slot: used today? (`.state/submissions.log`) Last submission and its public score.
5. Kaggle GPU quota left this week if known (ask the user; L4x4 costs 2×).
6. Open experiments without a verdict; spend so far on API teachers.
7. One recommended decision for today with its reason, and at most three tasks from `docs/context/plan.md`.
