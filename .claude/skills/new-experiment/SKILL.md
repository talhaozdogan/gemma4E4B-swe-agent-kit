---
name: new-experiment
description: Create a new experiment with an immutable ID, its own git worktree and a manifest. Use whenever we are about to test a change to the agent, budgets, data or training.
---

Create an experiment for: $ARGUMENTS

1. ID = `E<NNN>-<slug>` where NNN is one more than the highest existing `experiments/E*`.
2. `git worktree add ../wt-<ID> -b exp/<ID>` from the current main.
3. Copy `experiments/TEMPLATE/` to `experiments/<ID>/` and fill `manifest.yaml`:
   - `parent`: the experiment or bundle this changes
   - `variable`: the ONE thing that changes (refuse to continue if there are two)
   - `hypothesis`: expected effect in tasks on the eval set, and why (develop and debug on dev only)
   - `splits` and `seeds` (default eval, seeds 0 1 2; add dev for a debug run)
   - `stop_rule`: what result kills the idea
4. Write `notes.md` with the hypothesis in one paragraph and the exact diff planned.
5. Print the worktree path and the next command (`/run-eval <ID>`).
