# E009-reproduce-first

**Hypothesis.** After E002 the largest failure class on dev is "right file, wrong fix": 9 of 25 failures touched a
gold file and still failed the hidden tests. 9 of 25 failures never executed any code before submitting, while
all 6 resolved tasks ran pytest. Several rich runs submit after 5 to 8 calls although the median run uses 14 of 40
calls and 1.5 of 4 minutes. Existing tests cannot check new behaviour, but a small script built from the issue can.
A reproduce-first step (fail before, pass after) should turn some wrong fixes into right ones: +1 to +3 eval tasks.
Risk: 2 to 4 more calls per task and more context; time and call caps may rise (E002 eval: 4 time, 1 call cap).

**Diff.** Only `bundle/prompts/system.md`: a new "### 1b. Reproduce the Problem First" section between steps 1
and 2 (3 bullets). The script goes to /tmp through run_command with a heredoc, because write_file only writes
inside /workspace (swegemma tools/workspace.py `_resolve_workspace_path`) and new files there enter the patch.
The "under 8–10 turns" line stays (one variable). No braces.

**Mechanism metrics (dev).** Tasks that run a /tmp script before the first edit; resolved among tasks that touch
a gold file (E002: 6 of 21); time and call caps.

**Run.** As an arm of `python kaggle/ab-run/build.py ...` (dev then eval, seed 0).

## Results

2026-10-31, screen-1031 v2 (kernel ozdogant/screen-1031, concurrency 4, seed 0, in-session control E002; results eval/results/E009-reproduce-first/screen-1031/). Control: dev 3/31, eval 13/87.

dev 3/31 (control 3), 6 time caps (control 4); eval not reached (session cap). The step was not followed:
calls mentioning a repro script appear in 2/31 dev tasks and never before the first edit. A prompt-added workflow
step does not change E4B behaviour; reproduction is a LoRA target (teacher trajectories). Decision: drop.
