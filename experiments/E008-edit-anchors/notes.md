# E008-edit-anchors

**Hypothesis.** E002's Editing Protocol removed uniqueness failures ("occurs N times" 20 -> 0) and most blind
retries (14 -> 3), but 26 dev edits still failed with "not found". The analysis (scratch scripts over E002 dev
traces, aggregate below) shows what is left:
- 22/26 old_strings are not in the agent's last read of the file: 10 share no line with it (retyped from memory
  or from outside the read window), 9 share some lines, 3 differ only in indentation or a dropped blank line.
- 13/26 come from three fastapi tasks that edit the long `Doc(...)` parameter blocks of fastapi/applications.py,
  with backslash-escaped quotes, literal backslash-n and extra trailing text.
- edit_file already retries with one or two JSON escape layers removed (adk_eval_core editing/edit.py, unescaped
  tier), so escapes fail only when the text is wrong too. In new_string they reach the file:
  fastapi_13713 died with "unexpected character after line continuation character".
Rules that keep the model on text it can see, and on anchor lines that need no escaping, should halve "not found"
and gain 0 to 2 eval tasks.

**Diff.** Only `bundle/prompts/system.md`, Editing Protocol: bullet 2 adds "grep -n, then read about 20 lines"
when the target is outside the last read; bullet 3 says old_string must be lines visible in the latest read output
and never retyped; a new bullet prefers anchors without quotes or backslashes (def lines, assignments, parameter
lines such as `openapi_url: Annotated[`) and anchoring on code next to docstrings and `Doc(...)` blocks; the
escape bullet now also covers new_string. No braces.

**Mechanism metrics (dev).** "not found" count (E002: 26); edit args with backslash-quote or literal backslash-n
(E002: 28 fields); patches that fail collection with a SyntaxError (E002: 3).

**Run.** As an arm of `python kaggle/ab-run/build.py ...` (dev then eval, seed 0).

## Results

2026-10-31, screen-1031 v2 (kernel ozdogant/screen-1031, concurrency 4, seed 0, in-session control E002; results eval/results/E008-edit-anchors/screen-1031/). Control: dev 3/31, eval 13/87.

dev 5/31 (control 3), eval stopped by the session cap after 50 tasks: 9/50 vs control 6/50 on the same
tasks (5 wins, 2 losses). Target metric did not move: dev "not found" 20 vs control 21 (stop rule: > 20), 17/20
not in the last read. Escape failures fell (failed edits with escapes 0 vs 6). Not-found causes (dev): retyped or
merged docstring lines (partial lines 6), edits to regions never read, e.g. imports after reading lines 800-900
(none of the lines 9), indent only 2. These are copy-fidelity errors of a 4B model; more prompt rules will not
fix them; they are a LoRA target. Other signals were good (0 time caps, patch>0 29, pytest in 28 tasks), so the
"grep -n then read" part may matter; it overlaps E010 (grep localization).
