---
name: failure-taxonomy
description: Label every failed task in a run with one failure class and turn the top two classes into concrete fixes. Use after each eval run and before deciding the next experiment.
---

Analyse failures for: $ARGUMENTS (experiment ID or results path)

1. Delegate to the `trace-analyst` subagent with the results path.
2. Read its `failures.md`. Check two sampled traces per class yourself to confirm the label.
3. For the top two classes, draft the fix as the smallest possible change (one prompt rule, one
   skill tweak or one budget number) and estimate tasks recovered.
4. Offer to create the experiment for the best one with `/new-experiment`.

Classes: NO_PATCH, WRONG_FILE, RIGHT_FILE_WRONG_FIX, CONTEXT_OVERFLOW, LOOP, TIMEOUT,
HARNESS_EDIT, TOOL_ERROR, ENV.
