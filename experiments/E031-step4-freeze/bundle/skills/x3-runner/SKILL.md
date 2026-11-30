---
name: x3-runner
description: Helper steps of the three-run pipeline. gate_1, gate_2 and gate_3 record the previous run, reset the workspace and start the next run (or finish early); crashed_1, crashed_2 and crashed_3 mark a run that came back as an error; select_best picks and applies the best recorded change.
---

Call run_skill_script with skill_name x3-runner and the file_path your instructions name. The gate scripts take args calls_remaining and elapsed_s from get_status; the crashed scripts take args error_type; select_best takes no args.

Output START: call your run tool once with the request text your instructions give. A gate script output FINISHED_EARLY, FINAL_LOCKED, FLAGGED, NOT_FLAGGED or ALREADY_RAN: reply DONE (only the finalizer submits). select_best output APPLIED or FINAL_LOCKED: call submit_patch, then reply DONE.
