---
name: x3-runner
description: Helper steps of the three-run pipeline. gate_1, gate_2 and gate_3 record the previous run, reset the workspace and start the next run (or finish early); select_best picks and applies the best recorded change.
---

Call run_skill_script with skill_name x3-runner and the file_path your instructions name. The gate scripts take args calls_remaining and elapsed_s from get_status; select_best takes no args.

Output START: reply with the START line. Output SUBMIT, APPLIED or FINAL_LOCKED: call submit_patch, then reply DONE.
