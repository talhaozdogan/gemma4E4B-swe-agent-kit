---
name: check-patch
description: Review the current diff before submitting. Flags edits to tests or harness files, stray untracked files, debug prints, syntax errors, undefined names on changed lines, accidental large deletions, edited modules that no longer import, and empty diffs. Use right before every submit_patch.
---

Call run_skill_script with skill_name check-patch and file_path scripts/check_patch.py, with no args.

It prints the diff stat and a list of problems, then OK or FIX. Resolve every FIX item: revert test and config
edits with git checkout -- PATH, delete stray files, remove debug output, fix syntax and import errors, add the
missing import or fix the typo for an undefined name, and restore a file that lost code by mistake. Then call
submit_patch.
