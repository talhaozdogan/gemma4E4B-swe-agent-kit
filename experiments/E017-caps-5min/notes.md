# E017-caps-5min

## Hypothesis

Raising the per-task caps (time 4 -> 5 min, tool calls 40 -> 60, turns 50 -> 70) changes E014's eval result by 0 to +1
task: E4B ends 77 of 82 eval runs by submitting on its own (median 2.2 min) and the 5 capped runs were all
unresolved. The point is headroom: adapters decode ~23% slower (88% of task time is LLM time on E014 dev), E4B's tool
calls already reach p90 37 of 40, and B/RL policies that verify more need room. The 12 h budget has it (projected p99
6.0 h at 5 min, 6.9 h with an adapter's slowdown); 5 min keeps even the worst case (every task to the cap) at 11.0 h.

## Planned diff

- `bundle/eval_config.yaml`: max_tool_calls 60, max_time_minutes 5, max_turns 70 (only change against E014).
- Used as the student bundle of the B rollouts (kaggle/dagger-rollout E017-caps-5min) and as the control arm in
  every B comparison, so the caps are not a second variable there.

## Results

## Referee verdict

## Decision

Adopted as the B student and control (user, Nov 20).
