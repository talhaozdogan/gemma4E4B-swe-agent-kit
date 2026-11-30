# E030-x3-nested

E029 with the three runs nested in the gates (user, 2026-11-30). In E029 the scorer's compaction ran inside the flat
chain. After a compaction a run saw only its instructions and the summary, and the summary covered the earlier runs.
A run_2 that saw such a summary found 0 known fixes in 31 runs, against 7 in 33 for those that never saw one, and 19
of 32 run_2 first summaries said the fix was already done. A nested run has its own session: the harness's compaction
setting is on the App, and the runner that ADK's AgentTool starts has none. So a run is never compacted and never sees
another run's work.

Expected: run_2 and run_3 reach run_1's rate, no task lost to an overflow (a run that overflows comes back to its gate
as a tool error), runs as long as E019's, score toward the offline pick on E019's three runs (26/75).

## What changed (make_bundle.py, src/)

1. agent.yaml: gate_1, gate_2, gate_3, finalizer. gate_k has get_status, submit_patch, run_k as agent_tool
   (skip_summarization false) and the x3-runner skill. Its prompt (src/prompts/gate.md): get_status, gate_k.py; on
   START call run_k once with request set to the fixed text in its instructions (make_bundle.trigger: E029's START
   line with the layout cue); on an error result call crashed_k.py with the error_type; then DONE.
2. x3_state.mark_crashed (crashed_k.py): marks run_k crashed before the next gate records and resets. Only an
   exception-like error_type counts; "none", "ok", a sentence or nothing records nothing. record() writes crashed,
   finished = not crashed, error_type. rank(): crashed candidates take no part in the test filter, the groups or the
   tiebreak; when no finished run left a valid change they are used alone (no failed tests first, then the earliest
   run). Without crashed candidates rank() and describe() equal E029's (tested on 3,000 random pools).
3. configs/sampling_run.yaml: max_output_tokens 6144 (E029 8192). Thinking 4096, temperature 0.2, analyzer 16384.
4. Unchanged from E029: run.md (the harness's first message, the ending), run_k.yaml, the analyzer, check_patch,
   finalizer, start gates, limits.
5. A guard the nesting needs: a gate that calls its script again after its run left a change (or a check, or a crash
   flag) gets ALREADY_RAN instead of a reset, so the change stays for the next gate to record. In E029 a repeated
   gate call could only come before its run, where the reset is harmless.

## Remaining differences from plain E019 at turn 0 (turn0-diff.txt, task redis__redis-py-3264)

The nested run_1's first request equals E029's run_1 except the user message (the plain START text instead of
"For context:[gate_1] said: START ...") and max_completion_tokens 6144. So the E029 list holds:
- the harness block is in the system message, not the user turn; the user turn is the START text;
- ADK's agent line names run_1 and its description;
- adapted lines: the repository line, instructions 4-5, the ending section;
- the layout comes through cat (a tool result);
- no Hints section, no Code Intelligence Tools section;
- no submit_patch tool; every other tool schema is identical;
- max_completion_tokens 6144 vs 16384.
New in E030: the run is never compacted (E019 is). When its prompt passes 26,624 tokens the run ends with an
overflow, which comes back to the gate as a tool error.

## Per-run limits

No hard per-run call or turn limit is possible from a bundle: there is no per-agent setting, the scorer passes no
callbacks, and AgentTool starts the run with ADK's default ceiling of 500 model calls. The 60-call allowance stays an
instruction. The task-wide limits (180 calls, 210 turns, 10 min) and the start gates still apply.

## Budget (estimate, not measured)

E019's three saved pool runs per task in all 6 orders, plus 5.8 s of gate time per run (E029, uncompacted runs) and
4.8 s of other helper time, with the start gates applied. Cap 10, x1.2, 120 tasks: median 9.67 h, p99 10.61 h,
P(>11 h) 0.06%, SAFE. With runs 10% longer than E019's: median 10.45 h, P(>11 h) 10%, UNSAFE.
