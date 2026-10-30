# E002-edit-protocol

**Hypothesis.** Half of E001's edit_file calls fail on dev (52/107), and failed edits drive 4 no-patch endings,
2 loops and several right-file failures (experiments/E001-stock-e4b/dev-failures.md). The failures share a
pattern: long old_strings (19/29 "not found" were 6+ lines), stale reads (17/29 more than 2 calls after the last
read of the file), non-unique snippets (20 "occurs N times", 5 of them single lines), and a few escaped quotes
(5/29). A prompt section that makes the agent re-read the region and copy a short unique snippet should cut the
failure rate to under 25% and gain 2 to 4 eval tasks. Risk: one extra read per edit costs context and calls;
the budget has ~6 h of headroom and only 2/87 eval tasks hit the call cap.

**Diff.** Only `bundle/prompts/system.md`: the step-2 bullet now says to use edit_file under the protocol and
write_file only for new files, and a new "Editing Protocol" subsection follows step 2 (9 bullets). No braces.
Everything else is byte-identical to E001's bundle.

**Run.** `python kaggle/ab-run/build.py E002-edit-protocol`, then push kaggle/ab-run/E002-edit-protocol
(4xL4, dev then eval, seed 0, same settings as the E001 baseline). Mechanism metrics come from drops.json
totals (edits, edit_errors, subagent_calls; aggregate only on eval).

## Results (kernel ozdogant/e002-edit-protocol, git a3fbba9, bundle a4e95e7b…, 4xL4, seed 0, concurrency 1, 4.2 h session)

| | E001 | E002 |
|---|---|---|
| eval resolved | 9/87 | **10/87** (discordant 5: 2 vs 3, NOISE) |
| dev resolved | 5/31 | **6/31** (discordant 3: 1 vs 2, NOISE) |
| dev edit errors / edits | 52/107 (49%) | **27/84 (32%)** |
| dev "occurs N times" | 20 | **0** |
| dev identical retries of a failed edit | 14 | **3** |
| dev tasks with >= 3 edit errors | 9 | 4 |
| eval edit errors / edits | (not counted) | 98/235 (42%) |
| eval median tool calls | 9 | 14 |
| dev context overflows | 1 | 4 |
| dev time caps | 2 | 0 |
| dropped tool calls (dev / eval) | 0 / 0 | 1 / 2 |
| budget, 120 tasks agent time (cap 4) | median 3.70 h | median 4.02 h, SAFE |

Eval first-N in execution order (task_index) never diverged by more than one task: 5/41 vs 5/41, 7/69 vs 7/69.

**Mechanism.** The protocol removed the uniqueness failures and most blind retries. What is left (dev, 26 "not
found"): in 22 the old_string is not in the agent's last read of the file. 10 share no line with that read
(edits retyped from memory or outside the read window), 9 partly match, 3 differ only in indentation. Half of the
26 come from three fastapi tasks that edit the long `Doc(...)` parameter blocks of fastapi/applications.py,
often with `\"` and literal `\n` escapes plus extra text. edit_file already has an unescape tier, so escapes
fail only when the text is also wrong; when they reach new_string they land in the code (fastapi_13713:
"unexpected character after line continuation character").

**Costs.** The rereads raise median eval calls from 9 to 14 and dev overflows from 1 to 4 (input over 16k
because max_output_tokens reserves 16k). E005 (8k output) addresses this directly.

**Dev failures after E002 (25):** right file but tests fail 9; wrong file 5 (+1 that also broke collection);
patch breaks collection 4 (3 SyntaxError, 1 circular import) + 1 missing docs_src module; no patch 4. Every
resolved task ran pytest; 9 of 25 failures never executed any code; several rich runs submit after 5–8 calls
although the median run uses 14 of 40 calls and 1.5 of 4 minutes.

## Decision

Keep (stop rule: drop only if eval <= 9 AND dev edit failure > 35%; here eval 10, failure 32%). E002 becomes the
parent of the next screens (greedy forward selection, see the campaign doc). Follow-ups: E004 (broken patches),
E005 (overflows), an edit-protocol v2 for anchors (copy from the latest read, avoid quote and backslash lines),
and a reproduce step.
