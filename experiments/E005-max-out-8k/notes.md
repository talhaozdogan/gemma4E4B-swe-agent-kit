# E005-max-out-8k

**Re-parented (2026-10-30, before any run).** The bundle is now E002's bundle plus this one change; the
parent is E002-edit-protocol (eval 10/87, dev 6/31). Reason: greedy forward selection (campaign doc). The E001-based
bundle that was built first is not used.

**E002 dev evidence.** E002's rereads raised dev context overflows from 1 to 4 (eval sandbox errors 6, same as
E001) and median eval calls from 9 to 14, so the 16k input cap binds more often on the new parent.

**Hypothesis.** max_output_tokens is reserved out of the 32,768-token window, so the E001 setting (16384)
caps the prompt at 16,384 tokens: 7/118 tasks crashed with ContextWindowExceededError (6 eval, 1 dev). Halving
it lets the prompt grow to ~24k. Completions are far shorter (largest E001 dev completion 2,367 tokens; thinking
budget 4,096), so truncation risk is low. Expected +0 to +2 eval tasks: the overflow tasks were long runs that
may fail anyway, which is why this ranks below E002–E004.

**Diff.** Only `bundle/configs/sampling.yaml`: max_output_tokens 16384 -> 8192.

**Mechanism metric.** ended_by sandbox_error (overflow) on eval and dev vs E001 (6 and 1).

**Run.** `python kaggle/ab-run/build.py E005-max-out-8k`, push kaggle/ab-run/E005-max-out-8k.

## Results

(pending)
