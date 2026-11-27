---
name: patch-harness
description: "Stage entry, code edits, candidate recording and final selection for the staged pipeline. Only edit.py and nav.py take args."
---

Call run_skill_script with skill_name patch-harness and one of these file_path values (no args unless listed):
- scripts/enter_<stage>.py: the first call of every stage (prints its packet).
- scripts/edit.py: patchers, one code edit, args filepath (path from the repository root), old_string (copied from the code without the L123: prefixes) and new_string -> EDIT MADE, or EDIT NOT MADE and why.
- scripts/eval_candidate.py: patchers, once after all edits (prints RECORDED or FIX).
- scripts/select_best.py: the finalizer (prints APPLIED or TIE with options).
- scripts/choose_a.py to scripts/choose_f.py: the finalizer, to pick a tied option.
- scripts/nav.py: the same code reader as code-nav (args mode read_symbol and symbol path::Name).
- scripts/save_test.py: locator_a, after it wrote issue_test.py with write_file (prints TEST SAVED or TEST NOT SAVED and why).
