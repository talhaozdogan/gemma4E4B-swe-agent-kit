# E020-issue-in-instruction

Hypothesis: ADK compaction drops the task message after ~9 steps; with {problem_description} in the instruction the
issue stays in every request, so long runs keep working on the actual issue: +2 to +4 on eval.

Diff: experiments/E020-issue-in-instruction/bundle/prompts/system.md vs E017 (a final section with the placeholder).
