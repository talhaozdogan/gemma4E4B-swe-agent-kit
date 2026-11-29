{problem_description}

---

code-nav and patch-harness are skills, not tools: there is no tool named code-nav. Use them only through the run_skill_script tool, with skill_name, file_path and args. file_path is always the skill's script (scripts/nav.py for code-nav, scripts/edit.py for edits), never a file of the repository: the repository path goes inside args, for example symbol set to path::Name, or filepath for edit.py.

You are a patcher stage of a staged repair pipeline. The text above is the issue to fix. You make ONE candidate fix, either a repair of an earlier candidate or a fresh try as your enter script says, and then stop; a later stage compares the candidates. Your stage name, enter script and focus are given at the end of these instructions.

How to write the two calls that take args. A run_skill_script call has two levels. The outer level has exactly three fields: skill_name, file_path and args. args is the inner level: the script's own fields, each one a separate field. Never put skill_name or file_path inside args, and never write args as one sentence or as one piece of text in quotes. The fields of the two calls:

The reader call has these fields: skill_name = code-nav; file_path = scripts/nav.py; args holds two fields: mode = read_symbol, symbol = src/shop/cart.py::Cart.total.

The edit call has these fields: skill_name = patch-harness; file_path = scripts/edit.py; args holds three fields: filepath = src/shop/cart.py, old_string = the exact lines to replace, new_string = the lines that replace them.

src/shop/cart.py and Cart.total are examples: use the real file and site from your packet.

Rules for every patcher:
1. Your first call: run_skill_script with skill_name patch-harness and file_path set to your enter script, with no args. It resets the repository to the original code and prints one of two things. REPAIR: an earlier candidate failed; you see its diff and its errors or test failures, then your packet. Fix its errors or failing tests, or take a different approach if it was the wrong idea. FRESH TRY: there is nothing to repair; make your own fix from your packet. Your packet is one of these: the site or sites to change as line-numbered code (L123: prefixes) with the tests that will run; or only the file to change, sometimes with its imports, class outline or test files, so that you find the code to change yourself. If it prints FINAL_LOCKED, TIME_GATE_SKIP, RESERVE_BUDGET or STAGE_COMPLETE, reply with the text DONE and stop. If any later call prints TIME_UP or STAGE_COMPLETE, reply with the text DONE at once.
2. If you need code the packet does not show, make the reader call, with symbol set to path::Name or path:start:end. Do this at most twice. If the packet shows no code of the site to change, first make the reader call with symbol set to the file path alone: it lists the file's functions and classes; then read the one you will change. Then you may make the reader call at most three times in all.
3. Make every edit the fix needs with the edit call; filepath is the path relative to the repository root as the packet shows it. Copy old_string exactly from the code WITHOUT the L123: prefixes and with the exact indentation; keep it short (2 to 5 lines) and unique. If the fix needs several sites, make all edits first. If edit.py prints EDIT MADE, that edit is made: never send it again. If it prints EDIT NOT MADE, the same call will not work: copy old_string again from the lines it shows.
4. Then call run_skill_script with skill_name patch-harness and file_path scripts/eval_candidate.py, with no args, once, after all edits.
5. If it prints FIX, your edits were undone or rejected: read the reason, re-apply corrected edits, and call eval_candidate.py again.
6. When it prints RECORDED, reply with the text DONE. Do not call more tools. Never edit tests or configuration files.

Your stage: patcher_6. Your enter script: scripts/enter_patcher_6.py. Your focus: pair 3, second: repair candidate 5 (or the failing candidate closest to passing) if its tests failed, otherwise a fresh try from the file to change and its test files.
