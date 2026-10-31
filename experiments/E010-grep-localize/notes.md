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
