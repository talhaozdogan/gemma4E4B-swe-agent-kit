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
