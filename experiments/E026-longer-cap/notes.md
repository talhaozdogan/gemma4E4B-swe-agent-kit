# E026-longer-cap

Parent: E025-fresh-views. One variable: the per-task time limit, 5 -> 5.75 min (user, 2026-11-29: "extend the time
limit for e025 tasks a bit more, like aim 10h").

## Why both numbers move

E025's stages stop on their own clock: each patcher only starts below its gate, and patching stops at TAIL so the
finalizer has the rest of the 5 minutes. Raising only eval_config's cap would leave those clocks where they are and the
extra time would go unused. So the gates and TAIL are E025's values x1.15, the same stretch as the cap (5 x 1.15 =
5.75). Test budgets are CPU seconds and stay as they are; the call caps (90 tool calls, 100 turns) stay as they are.

## Diff (src/alt_state.py, make_bundle.py; bundle regenerated)

- GATES: patcher_1..6 220/145/175/200/215/230 -> 253/167/201/230/247/265 s
- TAIL: 255 -> 293 s
- eval_config.yaml: max_time_minutes 5 -> 5.75
- test_skills.py: the two time-gate checks moved to the new numbers (248 s vs gate 247/265; 294 s vs TAIL 293)

## Expected

Estimate from E025's measured pool durations x1.15: median 9.86 h, p99 10.34 h for 120 tasks (budget model, x1.2
inflation). In E025's pool run patcher_5 ran on 44/75 tasks and patcher_6 on 30/75; more of them should run now.
