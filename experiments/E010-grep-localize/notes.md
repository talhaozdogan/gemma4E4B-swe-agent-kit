# E010-grep-localize

**Hypothesis.** Step 1 of the stock system prompt tells the model to prefer `search_similar_code` over grep when the
issue names no file. That tool is the weakest localizer measured (hit@5 0.29 vs grep 0.41 vs BM25 non-test 0.64;
aghasalim, unofficial). In E002 dev traces its results mention a gold file in 7/29 calls, and it is the first
localization call in 7/31 tasks; wrong file is 5-6 of 25 failures. Removing a bad instruction is the kind of prompt
change that has worked on E4B (E002 uniqueness rule, E004 check), unlike asking for new behaviour (E009).

**Diff.** Only `bundle/prompts/system.md` step 1, third bullet replaced by two bullets: grep for identifiers,
error messages or option names (excluding tests; fictional example `def parse_header`), read the top matches;
`search_similar_code` only when grep finds nothing. No braces.

**Mechanism metrics (dev).** search_similar_code calls (screen-1031 E004 dev: 44 calls, first localization call in 11/31 tasks; tasks using it resolved 1/17 vs 2/14), first localization
call, tasks whose edits touch a gold file.

**Run.** Arm of screen-1101 (concurrency 4, --time-scale, in-session control E004).

## Results

(pending)

## Results

2026-10-31, screen-1101 (kernel ozdogant/screen-1101, concurrency 4, time scale 1.6, seed 0, in-session control
E004; results eval/results/E010-grep-localize/screen-1101/). Control: dev 3/31, eval 13/87.

dev 5/31, eval 12/87 (discordant 4 vs 5, NOISE; same-bundle control rerun vs screen-1031: 5 vs 5). Mechanism moved:
search_similar_code calls 35 -> 14, grep first in 18/31 tasks (control: search_similar_code first in 17/31). But the
target outcome did not: an edited file is a gold file in 21/31 tasks in both arms. Side effects: tasks running pytest
22 -> 13; mean 2.11 vs 2.28 min/task. Stop rule (eval 2+ below, or calls not halved) not met. Decision: hold, not
stacked. Wrong-file errors are not mainly a search-tool problem; localization stays a LoRA target.
