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

(pending)
