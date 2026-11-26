---
name: patch-harness
description: "Stage entry, candidate recording and final selection for the staged pipeline. Every script takes no args."
---

Call run_skill_script with skill_name patch-harness and one of these file_path values, with no args:
- scripts/enter_<stage>.py: the first call of every stage (prints its packet).
- scripts/eval_candidate.py: patchers, once after all edits (prints RECORDED or FIX).
- scripts/select_best.py: the finalizer (prints APPLIED or TIE with options).
- scripts/choose_a.py to scripts/choose_f.py: the finalizer, to pick a tied option.
- scripts/nav.py: the same code reader as code-nav (args mode read_symbol and symbol path::Name).
