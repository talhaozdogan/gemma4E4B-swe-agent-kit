# E029-x3-parity: E028 with the runs made like plain E019

User decision, 2026-11-29, after the E028 zero-GPU checks: keep the flat runner (gates, reset, limits, select_best
unchanged) and change the three runs only, then a pool run (nested tools not yet).

## The three changes

1. Output limit 16,384 -> 8,192 in the runs (sampling_run.yaml). The scorer's compaction starts at 14,336 prompt
   tokens; vLLM refuses a request whose prompt plus output limit passes 32,768. E028's 15 crashed requests are
   estimated at 16.4k-19.4k tokens, under the new 24,576. No answer in 8,450 run requests used more than 5,001 tokens.
2. The harness's first message in the run instructions. A run never sees the harness's first message (it is the
   user turn of the whole task); E028 restored only its layout. Now the budget E019 is given (5.0 min, 60 calls, 70
   turns; the pool copy scales the time line to 8.0 like agent_eval does for E019), the environment rules and
   instructions 0-5 follow E019's system.md in the instructions, with the issue in the Problem Statement slot.
3. The ending: targeted test first, then check-patch until OK, then a summary (E028 run_1: targeted test 27% vs
   E019 65-69%, no test at all 61% vs 20-27%).

## Remaining turn-0 differences from plain E019 (check_turn0.py, task redis__redis-py-3264)

- Order: E019 reads system.md + ADK's skills block, then the harness message as the user turn; a run reads
  system.md, the harness block, ADK's skills block, then gate_1's START line as the user turn.
- ADK's agent line: "Your internal name is run_1. The description about you is One independent rollout of the E019
  agent." (E019: swe_baseline_agent, no description).
- Adapted lines: the repository line ("for the repository at /workspace": the repo name is not available to a
  bundle), instructions 4 and 5, section 4 and the "Do NOT conclude" line (no submit_patch).
- The layout comes from cat /workspace/.git/x3_layout.txt (a tool result) instead of the first message.
- Task-dependent sections a run cannot get: Hints (0 of 75 pool tasks have hints) and Code Intelligence Tools
  (shown when the code graph exists; 7 of 75 pool tasks).
- gate_2 / gate_3 START lines say "tool calls left N" (task-wide), next to the 60-call budget line.
- Tools: no submit_patch; every other schema identical. Request: max_completion_tokens 8,192 (E019 16,384).
- After a compaction a run still keeps only the summary and may see earlier runs (unchanged from E028); the issue
  and the harness block survive it (they are in the instructions; E019's harness message does not).
