# E001 dev-s0 failure analysis (run 2, 26 of 31 unresolved)

By trace-analyst, 2026-10-30, using dev data only (traces_legacy, patches, test outputs, and the dev rows of
tasks.jsonl). Edit-failure and sub-agent counts were re-checked from the traces by the main session.
"Call N" means the Nth tool call in trace order, sub-agent calls included.

## Labels

| task | primary | secondary / evidence |
|---|---|---|
| fastapi_13713 | NO_PATCH | TOOL_ERROR: 7/7 edits failed in applications.py, which is a gold file |
| fastapi_14479 | NO_PATCH | TOOL_ERROR: 3/3 edits "not found"; 3 read_file calls put the line in the path (`utils.py,start_line:370`) |
| fastapi_14512 | NO_PATCH | TOOL_ERROR: 10/10 edits failed (9× "occurs 2 times"); edited params.py, but the fix is in _compat/v2.py |
| fastapi_14873 | NO_PATCH | right file; 13 reads + 5 greps of routing.py; the 2nd edit undid the 1st, so patch_size 0 |
| rich_3061 | CONTEXT_OVERFLOW | call 15: an edit_file at 106.3 s with a 14.9 kB new_string pushed input past 16,384 tokens |
| rich_2725 | TIMEOUT | LOOP: code_analyzer called 4 times (22 inner reads of table.py in 150-line pages) |
| rich_3480 | TIMEOUT | call 12 edit left an unmatched ')'; 4 repair edits "not found" |
| fastapi_13786 | LOOP | 5 identical edit_file calls; then write_file wrote escaped `\n` text, causing a SyntaxError |
| rich_4070 | LOOP | 5 code_analyzer calls (25 inner calls, 1 overflowed); submitted patch fails import: NameError TracebackType |
| fastapi_14246 | WRONG_FILE | openapi/utils.py instead of _compat/v2.py; 2 edits "occurs 4 times" |
| fastapi_14430 | WRONG_FILE | _compat/shared.py instead of v2.py; same pytest command 5×; ImportError typing_inspection |
| fastapi_14482 | WRONG_FILE | encoders.py instead of _compat/v2.py |
| fastapi_14487 | WRONG_FILE | edited a docs .md file instead of docs_src/handling_errors/tutorial004.py |
| rich_3105 | WRONG_FILE | write_file wiped _ratio.py (IndentationError); gold file is _export_format.py |
| rich_3938 | WRONG_FILE | text.py instead of console.py |
| rich_4075 | WRONG_FILE | _unicode_data/__init__.py instead of console.py |
| fastapi_14953, fastapi_15280 | RIGHT_FILE_WRONG_FIX | gold also adds a docs_src module that the tests import; never created |
| fastapi_15800 | RIGHT_FILE_WRONG_FIX | its own edit imports StaticFiles from fastapi.utils, so test collection fails |
| httpx_3672 | RIGHT_FILE_WRONG_FIX | TOOL_ERROR: 6/8 edits failed; gold also changes ahttpx/_parsers.py |
| rich_3777 | RIGHT_FILE_WRONG_FIX | inserted an env-var check inside the Console.__init__ signature (SyntaxError); sub-agent overflowed |
| rich_3882 | RIGHT_FILE_WRONG_FIX | 3/6 edits failed |
| rich_3278, rich_3521, rich_3718 | RIGHT_FILE_WRONG_FIX | short runs (4–6 calls), assertion mismatches |
| rich_4006 | RIGHT_FILE_WRONG_FIX | the patched loop hangs; verification timed out (exit 124) |

Counts: RIGHT_FILE_WRONG_FIX 10, WRONG_FILE 7, NO_PATCH 4, TIMEOUT 2, LOOP 2, CONTEXT_OVERFLOW 1. TOOL_ERROR,
HARNESS_EDIT and ENV are 0 as primary. No patch touched tests or left stray files. All 26 tasks are gold-valid.

## Patterns across tasks (counts verified)

- **Edits fail often.** 52 of 101 edit_file calls failed in the failed runs, against 0 of 6 in the resolved runs.
  Of the 52: 29 "old_string not found", 20 "occurs N times" (the agent never added context and never used
  allow_multiple), 3 "identical". One cause seen: the old_string copies JSON-escaped text (`\"\"\"`) from the
  read_file output.
- **The sub-agent goes with failure.** code_analyzer ran in 8 failed runs (92 inner calls) and in none of the
  5 resolved runs.
- **Broken patches get submitted.** 7 submitted patches fail at import or test collection: rich_3480, rich_3777,
  rich_3105, fastapi_13786, rich_4070, fastapi_15800, fastapi_14430.
- **The model claims edits that never landed.** fastapi_13713: submit_patch returned patch_size 0 at 153.8 s, yet
  the final message says the parameter "has been added".

## Top fixes (each a single-variable experiment; expected effect on dev, 31 tasks)

1. **Editing protocol** (prompt rule, no braces needed): about +2 tasks (range 1–3). Rules: read_file with
   start_line/end_line right before each edit; old_string is 2–6 consecutive lines copied verbatim, never
   retyped and never with backslash escapes; on "occurs N times", add the enclosing def line; on "not found",
   re-read and never resend the same old_string; never rewrite a whole file with write_file. Targets 13713,
   14479, 13786, 3480, 3882 and httpx_3672. Follow-up if the prompt rule falls short: a stdlib skill that
   replaces by line number. Risk: one extra read per edit, so more context.
2. **Remove the code_analyzer agent_tool** (agent.yaml): about +1 (range 0–2). Frees 55 s in rich_3480 and the
   paging loops in 2725 and 4070; removes the sub-agent overflows in 3777 and 4070. Risk: the main agent may
   page by itself, so its context grows faster.
3. **Pre-submit gate** (prompt rule): about +1 (range 0–2). Before submit_patch, py_compile each edited file and
   import the package; on failure fix it or `git checkout -- <file>`. Targets the 7 patches that break at
   import or collection. Risk: 1–2 extra calls per task, absorbed by the ~6 h of spare budget.

Runner-up: `max_output_tokens` 16384 → 8192 (sampling.yaml), so input can reach about 24k tokens. Dev gain 0–1
(1 main-agent and 2 sub-agent overflows), but eval had 6 overflows in aggregate. The largest completion seen was
2,367 tokens, plus the 4,096 thinking budget, so 8192 leaves room. A higher time cap is low value (2 time caps).

## Implication for training

17 of 26 failures are WRONG_FILE or RIGHT_FILE_WRONG_FIX. Three fastapi tasks needed `_compat/v2.py`, which the
agent never opened. Prompt rules won't fix these; they need a localization skill (BM25) or fine-tuning.
