# E003-no-analyzer

**Hypothesis.** The code_analyzer sub-agent shows up only in failures (8 of 26 failed dev runs, none of the 5
resolved). It re-reads files in 150-line pages (rich_2725: 22 inner reads of table.py), burns budget (rich_3480:
55 s, 23% of the 4 min), and its context overflowed twice (rich_3777, rich_4070). Removing it should cut time
caps and overflows and gain 1 to 2 eval tasks. Risk: the main agent may page files itself, so its own context
grows faster. Correlation is not causation: the sub-agent may be called on hard tasks that fail anyway; this run
tests that.

**Diff.** Only `bundle/agent.yaml`: the `agent_tool` entry for sub_agents/code_analyzer.yaml is removed. The
prompt never mentions the sub-agent. sub_agents/code_analyzer.yaml and prompts/analyzer.md stay in the bundle
unreferenced (the repo guard blocks deleting files under experiments/; a final bundle would drop them).

**Run.** `python kaggle/ab-run/build.py E003-no-analyzer`, push kaggle/ab-run/E003-no-analyzer. Mechanism:
drops.json subagent_calls must be 0; ended_by time_cap and sandbox_error (overflow) counts vs E001.

## Results

Run: kernel ozdogant/e003-no-analyzer v1, 2026-10-30 09:57 UTC, 4xL4. Cancelled by the user at 11:45 UTC during
eval: the weekly GPU quota (2h49m left) could not cover two parallel sessions. Kernel output was not saved;
numbers come from the live log (HEALTH lines and the dev summary).

- Dev: 4/31 resolved (E001: 5/31). ended_by: 26 submitted, 5 context overflow (E001: 1). subagent_calls 0
  (as designed); edits 81, edit_errors 38 (47%; E001: 49%). Mean 1.99 min/task.
- Eval (partial, first 13 tasks in execution order): 2 resolved; E001 on the same first 13: 1.
- Reading: no gain on dev. The predicted risk showed up: without the sub-agent the main agent reads more
  itself and overflows the 16k prompt cap more often (5 vs 1). Not a clean negative (n is small, the eval
  part is partial), but E003 is not worth stacking as is; re-test only together with E005 (max_out 8k),
  which removes the overflow cause.
- Decision: drop for now; revisit after E005.
