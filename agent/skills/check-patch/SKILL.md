---
name: check-patch
description: Review the current diff before submitting. Flags edits to tests or harness files, stray untracked files, debug prints, syntax errors and empty diffs. Use right before every submit_patch.
---

Run this skill's script:

    python scripts/check_patch.py --repo /workspace

It prints the diff stat and a list of problems, then OK or FIX. Resolve every FIX item:
revert test and config edits with git checkout -- PATH, delete stray files, remove debug
output, and fix syntax errors. Then call submit_patch.
