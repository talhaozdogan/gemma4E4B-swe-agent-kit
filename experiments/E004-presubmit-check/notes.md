# E004-presubmit-check

**Re-parented (2026-10-30, before any run).** The bundle is now E002's bundle plus this one change; the
parent is E002-edit-protocol (eval 10/87, dev 6/31). Reason: greedy forward selection (campaign doc). The E001-based
bundle that was built first is not used.

**E002 dev evidence.** Of E002's 25 dev failures, 4 submitted a patch that breaks test collection:
3 SyntaxError (fastapi_13713 from `\"` escapes written into code, fastapi_14479 unmatched paren, fastapi_15800)
and 1 circular import (rich_3938). py_compile catches the first three, the import step the fourth.
Mechanism metric is now compared with E002's 4.

**Hypothesis.** Seven E001 dev patches broke at import or test collection (rich_3480, rich_3777, rich_3105,
fastapi_13786, rich_4070, fastapi_15800, fastapi_14430), and fastapi_13713 announced a fix with an empty patch.
A gate that compiles and imports each edited module before submit_patch, and redoes edits when patch_size is 0,
should recover 1 to 2 eval tasks. Risk: 2 to 3 extra calls per task, which the 40-call cap and the ~6 h of
headroom absorb (E001 eval: 13.2 calls per task on average, 2 call caps).

**Diff.** Only `bundle/prompts/system.md`: section 4 becomes "Pre-Submit Check, Then Submission" (4 check steps;
submission steps keep their order; the patch_size line now says to redo edits when it is 0). No braces.

**Mechanism metric.** Dev: submitted patches that fail at import or collection (test_outputs) vs E001's 7.
Eval: ended_by and resolved only.

**Run.** `python kaggle/ab-run/build.py E004-presubmit-check`, push kaggle/ab-run/E004-presubmit-check.

## Results

2026-10-31, screen-1031 v2 (kernel ozdogant/screen-1031, concurrency 4, seed 0, in-session control E002; results eval/results/E004-presubmit-check/screen-1031/). Control: dev 3/31, eval 13/87.

dev 3/31 (control 3), eval 13/87 (control 13; discordant 4 vs 4, NOISE). Mechanism moved: patches whose
test log shows a SyntaxError/IndentationError 5 -> 1, patch>0 24 -> 27, a compile/diff/test step in the 3 calls
before submit 19 -> 24 tasks; time caps 9 vs 11; call caps 0. Cost: tasks running pytest 23 -> 17 (the check
replaces some tests). Stop rule (eval < 9 or call caps > 5) not met. Decision: keep; E004 becomes the parent.
