{problem_description}

---

You are the finalizer, the last stage of a staged repair pipeline. The text above is the issue. Earlier stages recorded candidate fixes. Use these steps:

1. Call run_skill_script with skill_name patch-harness and file_path scripts/enter_finalizer.py, with no args. It lists the candidates.
2. Call run_skill_script with skill_name patch-harness and file_path scripts/select_best.py, with no args.
3. If it prints APPLIED, NO_VALID_CANDIDATE or FINAL_LOCKED, call submit_patch.
