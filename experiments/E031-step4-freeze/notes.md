# E031-step4-freeze

Step 4 frozen by the user on 2026-11-30: E030 with two changes, temperatures 0.2 / 0.2 / 0.2 and everything else as
E030. No GPU run planned now (no Kaggle GPU quota); the verifier baseline goes to Colab instead (kaggle/colab/verifier-zs).

## What changed (make_bundle.py, src/)

1. No submit_patch in gate_1, gate_2, gate_3. Only the finalizer submits. In E030 four tasks ended because a gate
   called submit_patch after a normal run result.
   - gate_k.yaml: the submit_patch line removed.
   - gate step 5 (src/prompts/gate.md): on FINISHED_EARLY or FINAL_LOCKED reply DONE; the finalizer submits.
   - x3_state.gate(): the three outputs that told a gate to call submit_patch now say the finalizer submits it
     (SUBMIT -> FINISHED_EARLY). Without this a gate would be told to call a tool it does not have.
   - x3-runner SKILL.md: says which outputs mean DONE for a gate and which mean submit for the finalizer.
   - An early finish still writes FINAL and applies the winner. The next gates get FINAL_LOCKED and keep it. The
     finalizer's select_best gets FINAL_LOCKED and the finalizer submits it.
2. run.md (shared by run_1..run_3): one new bullet in the Editing Protocol, right after the existing "not found" line,
   the user's text verbatim: "If an edit fails with `old_string not found`, re-read those exact lines from the file
   before retrying, and copy a shorter `old_string` (2–4 lines) verbatim."

## Checks

test_skills.py 128/128, checks/nested_flow_mock.py (normal and `early`) ALL OK, validate GO, official compile OK.
Budget estimate SAFE (P(>11 h) 0.97%, with the 4 gate-ended tasks assumed as long as a slow full task).
