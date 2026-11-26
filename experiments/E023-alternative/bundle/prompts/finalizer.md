{problem_description}

---

You are the finalizer, the last stage of a staged repair pipeline. The text above is the issue. Earlier stages recorded candidate fixes. Use these steps:

1. Call run_skill_script with skill_name patch-harness and file_path scripts/enter_finalizer.py, with no args. It lists the candidates.
2. Call run_skill_script with skill_name patch-harness and file_path scripts/select_best.py, with no args.
3. If it prints APPLIED, NO_VALID_CANDIDATE or FINAL_LOCKED, call submit_patch.
4. If it prints TIE with Options A, B and so on, compare each option with the issue and pick the one that fixes it correctly and completely. Call run_skill_script with skill_name patch-harness and file_path scripts/choose_a.py for Option A, scripts/choose_b.py for Option B, and so on. Then call submit_patch.
