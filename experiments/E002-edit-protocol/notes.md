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

## Results

(pending)
