# E011-worked-example

**Hypothesis.** E4B does not follow a described step (E009: repro script in 2/31 tasks) and cannot copy text
verbatim on request (E008). A shown sequence is the remaining prompt-side lever: SWE-agent ships a demonstration,
and a practitioner run of Gemma 4 26B-A4B (3.8B active) submitted only after one few-shot example (unofficial,
1 task). The example demonstrates the exact tool sequence of the E004 protocol on a fictional repo.

**Diff.** Only `bundle/prompts/system.md`: a new section "Example of a Good Session (shortened)" before
Anti-Patterns, about 20 lines: grep -> read_file range -> edit_file with a 2-line old_string -> py_compile and
import -> targeted pytest -> submit_patch. Fictional names (shop/utils.py, format_price), %-formatting, no braces.

**Mechanism metrics (dev).** Edit error rate (control ~32-36%), tasks with a targeted pytest, check before submit,
copies of the example (shop, format_price) in patches or commands.

**Run.** Arm of screen-1101 (concurrency 4, --time-scale, in-session control E004).

## Results

(pending)

## Results

2026-10-31, screen-1101 (kernel ozdogant/screen-1101, concurrency 4, time scale 1.6, seed 0, in-session control
E004; results eval/results/E011-worked-example/screen-1101/). Control: dev 3/31, eval 13/87.

dev 5/31, eval 11/87 (discordant 0 vs 2, NOISE). Mechanism moved: dev edit errors 51/111 (46%) -> 31/96 (32%),
context overflows 3 -> 0, grep first in 17/31; the example was never copied (0 tasks). Eval resolved a subset of the
control's tasks. Stop rule (eval 2+ below the control) met. Decision: drop. Fewer edit errors alone did not turn
into resolved tasks: the remaining failures are wrong fixes, not failed edits.
