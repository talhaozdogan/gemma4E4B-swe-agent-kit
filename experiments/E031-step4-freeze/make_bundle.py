#!/usr/bin/env python3
"""Generate the E031 bundle: `python experiments/E031-step4-freeze/make_bundle.py` writes bundle/ (base E4B, no adapters).

E031 = E030 with two changes the user chose together on 2026-11-30 (Step 4 freeze; temperatures 0.2/0.2/0.2 and
everything else as E030):
(1) no submit_patch in gate_1, gate_2, gate_3: only the finalizer submits (E030 lost 4 tasks to a gate that called
    submit_patch after a normal run result). What the removal needs so no gate is told to call a tool it lacks: the
    gate instructions' step 5 says reply DONE (the finalizer submits), and the gate script's early-finish and locked
    outputs say so (SUBMIT -> FINISHED_EARLY, "Call submit_patch now" -> "the finalizer submits it"); select_best and
    the finalizer are unchanged. An early finish still writes FINAL and applies the winner; the next gates answer
    FINAL_LOCKED and keep it; the finalizer gets FINAL_LOCKED and submits it.
(2) one edit-recovery line in the run instructions (run.md, shared by run_1..run_3), the user's text verbatim, placed
    in the Editing Protocol right after the existing "not found" line (RUN_EDITS, last entry).


E030 = E029 with the runs nested (user 2026-11-30, after the E029 checks: a run that saw a compaction summary of an
earlier run found 0 known fixes of 31 on run_2):
(1) agent.yaml is gate_1, gate_2, gate_3, finalizer; gate_k calls run_k as a tool (agent_tool, skip_summarization
    false), with one fixed request text per run (TRIGGER, written in the gate's instructions, never taken from a
    tool result). A nested run has its own session: the harness's compaction never runs inside it and it never sees
    another run's work. The analyzer stays nested in each run as before (two levels: gate -> run -> analyzer).
(2) when run_k comes back as a tool error (overflow or any exception), gate_k calls crashed_k.py before the next
    gate records and resets; select_best keeps crashed candidates out of the groups and uses them only when no
    finished run left a valid change (x3_state.rank);
(3) the runs' output limit 8,192 -> 6,144 tokens (thinking 4,096, temperature 0.2 kept; analyzer unchanged);
(4) kept from E029: the harness's first message in the run instructions, the layout file cue (in TRIGGER), the
    ending (targeted test, then check-patch), the pytest last-failed filter, the start gates (run_2 before 330 s,
    run_3 before 390 s, 45 tool calls left), the limits (10 min, 180 calls, 210 turns, 60 s).

E029 = E028 with three changes to run_1..run_3 only (user 2026-11-29, after the E028 checks; plain E019, the gates,
the finalizer, x3_state, select_best and the limits unchanged):
(1) the runs' output limit 16,384 -> 8,192 tokens (configs/sampling_run.yaml; thinking 4,096, temperature 0.2 kept;
    the code analyzer keeps E019's sampling.yaml);
(2) the harness's first message as E019 receives it (swegemma agent_runner.build_agent_prompt with E019's scorer
    budget 5.0 min / 60 calls / 70 turns, the read and output limits, the 60 s timeout, instructions 0-5) is
    appended to the run instructions (src/prompts/first_message.md), the issue text in its Problem Statement slot;
    the layout stays in /workspace/.git/x3_layout.txt with the START cue;
(3) the ending: targeted tests first, then check-patch until OK, then a short summary; check-patch is said to check
    only the patch format and cleanliness and not to replace the targeted test.

E028 = E027 with two runner fixes (user 2026-11-29, after ozdogant/e027-pool): (1) in the runs the code analyzer is
attached with skip_summarization false, so its answer comes back as a tool result and the run goes on (with true,
the answer ends the run; E019 is rescued by the harness's continuation nudge, which never comes inside the chain);
(2) the gates write the harness's workspace tree to /workspace/.git/x3_layout.txt and the START line tells the run
to read it first (x3_state.start_line).

E027 = three independent rollouts of the E019 agent per task, then a deterministic select_best (user spec of
2026-11-29). agent.yaml is a SequentialAgent: gate_1, run_1, gate_2, run_2, gate_3, run_3, finalizer.

The runs are E019 (experiments/E019-verify-tests/bundle, read here): the same tools, code analyzer, check-patch skill
and sampling (temperature 0.2, top_p 0.95, 16,384 output / 4,096 thinking tokens). What the harness forces:
- no submit_patch in a run (the harness ends the task once a patch is submitted and an agent replies with text), so
  E019's submit lines become "check, then reply with a summary"; only the finalizer (or a gate finishing early)
  submits;
- include_contents none (independent runs, each within the 32k context), so a run does not see the harness's first
  message: the issue text ({problem_description}) heads its instructions;
- check_patch.py also logs its verdict for select_best (output unchanged).
The gates and the finalizer are small greedy helpers with the x3-runner skill (and get_status / submit_patch).
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
E019 = ROOT / "experiments" / "E019-verify-tests" / "bundle"
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
RUNS = ["run_1", "run_2", "run_3"]
EVAL_CONFIG = ("evaluation:\n  timeout_seconds: 60\n  max_tool_calls: 180\n  max_time_minutes: 10\n  max_turns: 210\n")
GREEDY = ("temperature: 0.0\ntop_p: 1.0\nmax_output_tokens: 6144\nthinking_config:\n  thinking_budget: 2048\n"
          "  include_thoughts: true\n")
FIRST_MESSAGE = SRC / "prompts" / "first_message.md"  # the harness's first message, as E019 gets it (see docstring)
RUN_MAX_OUTPUT = 6144  # E030 (3): E029's 8,192 -> 6,144 in the runs only (E019 16,384)
RECOVERY_LINE = ("If an edit fails with `old_string not found`, re-read those exact lines from the file before retrying, "
                 "and copy a shorter `old_string` (2\u20134 lines) verbatim.")  # E031 (2), the user's text
# E019's system.md -> the run instructions: exact replacements, each found once
RUN_EDITS = [
    ("### 4. Pre-Submit Check With the check-patch Skill, Then Submission",
     "### 4. Final Check With the check-patch Skill, Then Finish"),
    ("- Before every `submit_patch`, call `run_skill_script`", "- Before you finish, call `run_skill_script`"),
    ("- Never call `submit_patch` while check-patch ends with `FIX`; a broken patch scores zero.",
     "- Never finish while check-patch ends with `FIX`; a broken patch scores zero."),
    # E029 (3): the ending, targeted tests first (E028: check-patch, then a summary)
    ("- Once check-patch ends with `OK` and your targeted test passes (or, after you found and ran the right test "
     "file, its failures are unrelated to your change):\n"
     "  1. Call `submit_patch`.\n"
     "  2. Verify `patch_size > 0` and `files_changed > 0`. If `patch_size` is 0, your edits did not apply: re-read the "
     "file, edit again, and resubmit. Never claim a change you did not make.\n"
     "  3. Output a short summary of the fix to end the session.",
     "- End your turn in this order. There is no submit_patch tool here: the runner saves the change you leave in the "
     "repository.\n"
     "  1. First run the targeted test for your fix (step 3 above) and read its result. Go on only when it passes, or "
     "when you found and ran the right test file and its failures are unrelated to your change. If it fails because "
     "of your change, fix the code and run the test again.\n"
     "  2. Only after that, call check-patch, and call it again after each fix until its last line is OK. The "
     "check-patch skill only checks the patch format and cleanliness (syntax and import errors, edited test files, "
     "stray files, debug prints, an empty diff). It runs no test and is not a substitute for running the targeted "
     "test.\n"
     "  3. Check that the DIFF STAT of check-patch lists the files you edited. If it shows no changes, your edits did "
     "not apply: re-read the file, edit again, and call check-patch again. Never claim a change you did not make.\n"
     "  4. Then reply with a short summary of the fix to end your turn."),
    ("- Do NOT conclude without submitting a non-empty patch (`patch_size > 0`).",
     "- Do NOT conclude without a non-empty change in the repository (the DIFF STAT of check-patch shows it)."),
    # E031 (2): the user's edit-recovery line (2026-11-30), verbatim, right after the existing "not found" line
    ('- If `edit_file` says "not found": call `read_file` on the region again and copy fresh lines. Never resend the '
     'same `old_string`.\n',
     '- If `edit_file` says "not found": call `read_file` on the region again and copy fresh lines. Never resend the '
     'same `old_string`.\n' + "- " + RECOVERY_LINE + "\n"),
]
GATES = ["gate_1", "gate_2", "gate_3"]


def trigger(run: str) -> str:
    """E030 (1): the fixed request gate_k passes to run_k: E029's START line with the layout cue (x3_state.start_line
    when the layout file was written)."""
    return (f"START {run}: the repository at /workspace is the original code; fix the issue described in your "
            "instructions. First run this command to see the directory tree of /workspace (up to 3 levels): "
            "cat /workspace/.git/x3_layout.txt")


RUN_TOOLS = ["run_command", "read_file", "edit_file", "write_file", "get_status", "get_code_neighbors",
             "search_similar_code", "get_code_subgraph"]


def run_prompt() -> str:
    t = (E019 / "prompts" / "system.md").read_text()
    for old, new in RUN_EDITS:
        assert t.count(old) == 1, old[:60]
        t = t.replace(old, new)
    assert t.count("submit_patch") == 1 and "There is no submit_patch tool here" in t
    assert t.count(RECOVERY_LINE) == 1
    fm = FIRST_MESSAGE.read_text()
    assert fm.count("{problem_description}") == 1 and "submit_patch" not in fm
    return t + "\n" + fm


def run_sampling() -> str:
    """E019's sampling.yaml with the output limit lowered (E029 (1)); everything else byte-identical."""
    s = (E019 / "configs" / "sampling.yaml").read_text()
    assert s.count("max_output_tokens: 16384\n") == 1 and "thinking_budget: 4096" in s and "temperature: 0.2" in s
    return s.replace("max_output_tokens: 16384\n", f"max_output_tokens: {RUN_MAX_OUTPUT}\n")


def e019_tools() -> list:
    """E019's root tool list, read from its agent.yaml (asserted equal to RUN_TOOLS + submit_patch + the analyzer)."""
    y = (E019 / "agent.yaml").read_text()
    names = [l.strip()[2:] for l in y.splitlines() if l.startswith("  - ") and ":" not in l and "skills/" not in l]
    assert names == RUN_TOOLS[:5] + ["submit_patch"] + RUN_TOOLS[5:], names
    assert "config_path: sub_agents/code_analyzer.yaml" in y and "skip_summarization: true" in y
    assert "generate_content_config: !include configs/sampling.yaml" in y
    return RUN_TOOLS


def main() -> None:
    out = HERE / "bundle"
    if out.exists():
        shutil.rmtree(out)
    for d in ("prompts", "configs", "sub_agents", "skills/x3-runner/scripts", "skills/check-patch/scripts"):
        (out / d).mkdir(parents=True, exist_ok=True)
    tools = e019_tools()
    # agent tree
    (out / "agent.yaml").write_text(
        "agent_class: SequentialAgent\nname: e019x3_runner\ndescription: Three independent runs of the E019 agent on one "
        "issue, then a deterministic pick of the best change.\nsub_agents:\n"
        + "".join(f"  - config_path: sub_agents/{n}.yaml\n" for n in GATES + ["finalizer"]))
    for k, run in enumerate(RUNS, 1):
        (out / "sub_agents" / f"gate_{k}.yaml").write_text(
            f"name: gate_{k}\nmodel: {MODEL}\ndescription: Records the previous run, resets the workspace and runs "
            f"{run} as a tool (or finishes early).\ninstruction: !include ../prompts/gate_{k}.md\ninclude_contents: none\n"
            f"tools:\n  - get_status\n  - agent_tool:\n      config_path: {run}.yaml\n"  # E031 (1): no submit_patch
            "      skip_summarization: false\nskills:\n  - skills/x3-runner\n"
            "generate_content_config: !include ../configs/greedy.yaml\n")
        g = (SRC / "prompts" / "gate.md").read_text()
        for a, b in (("GATE_NAME", f"gate_{k}"), ("GATE_SCRIPT", f"gate_{k}.py"), ("RUN_NAME", run),
                     ("CRASH_SCRIPT", f"crashed_{k}.py"), ("TRIGGER", trigger(run))):
            assert a in g, a
            g = g.replace(a, b)
        (out / "prompts" / f"gate_{k}.md").write_text(g)
        (out / "sub_agents" / f"{run}.yaml").write_text(
            f"name: {run}\nmodel: {MODEL}\ndescription: One independent rollout of the E019 agent.\n"
            "instruction: !include ../prompts/run.md\ninclude_contents: none\ntools:\n"
            + "".join(f"  - {t}\n" for t in tools)
            + "  - agent_tool:\n      config_path: code_analyzer.yaml\n      skip_summarization: false\n"
            "skills:\n  - skills/check-patch\ngenerate_content_config: !include ../configs/sampling_run.yaml\n")
        (out / "skills" / "x3-runner" / "scripts" / f"gate_{k}.py").write_text(
            f'#!/usr/bin/env python3\n"""gate_{k} (E030, x3-runner): record the previous run, reset the workspace and '
            f'start {run} (the gate then calls it as a tool), or finish early\n(too late, too few tool calls, or the '
            'off-by-default 2-of-2 lock). Args: calls_remaining, elapsed_s (from get_status)."""\n'
            "import os\nimport sys\n\nsys.path.insert(0, os.path.join(os.getcwd(), \"scripts\"))\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport x3_state as S  # noqa: E402\n\n\n"
            f"def main() -> int:\n    calls, el = S.parse_args(sys.argv[1:])\n    print(S.clip(S.gate({k}, calls, el)))\n"
            "    return 0\n\n\nif __name__ == \"__main__\":\n    sys.exit(main())\n")
        (out / "skills" / "x3-runner" / "scripts" / f"crashed_{k}.py").write_text(
            f'#!/usr/bin/env python3\n"""crashed_{k} (E030, x3-runner): {run} came back to gate_{k} as a tool error '
            '(context overflow or any exception): mark it crashed\nbefore the next gate records it and resets the '
            'workspace. Args: error_type (from the error result)."""\n'
            "import os\nimport sys\n\nsys.path.insert(0, os.path.join(os.getcwd(), \"scripts\"))\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport x3_state as S  # noqa: E402\n\n\n"
            "def main() -> int:\n    a, et = sys.argv[1:], ''\n    for i, x in enumerate(a):\n"
            "        key, _, v = x.lstrip('-').partition('=')\n"
            "        if key.replace('-', '_').lower() in ('error_type', 'error', 'type'):\n"
            "            et = v or (a[i + 1] if i + 1 < len(a) else '')\n            break\n"
            f"    print(S.clip(S.mark_crashed({k}, et)))\n"
            "    return 0\n\n\nif __name__ == \"__main__\":\n    sys.exit(main())\n")
    (out / "sub_agents" / "finalizer.yaml").write_text(
        f"name: finalizer\nmodel: {MODEL}\ndescription: Picks and applies the best recorded change, then submits.\n"
        "instruction: !include ../prompts/finalizer.md\ninclude_contents: none\ntools:\n  - submit_patch\n"
        "skills:\n  - skills/x3-runner\ngenerate_content_config: !include ../configs/greedy.yaml\n")
    shutil.copy(SRC / "prompts" / "finalizer.md", out / "prompts" / "finalizer.md")
    (out / "prompts" / "run.md").write_text(run_prompt())
    # E019 pieces, unchanged
    shutil.copy(E019 / "prompts" / "analyzer.md", out / "prompts" / "analyzer.md")
    shutil.copy(E019 / "configs" / "sampling.yaml", out / "configs" / "sampling.yaml")
    (out / "configs" / "sampling_run.yaml").write_text(run_sampling())
    shutil.copy(E019 / "skills" / "check-patch" / "SKILL.md", out / "skills" / "check-patch" / "SKILL.md")
    ca = (E019 / "sub_agents" / "code_analyzer.yaml").read_text()
    assert "!include ../prompts/analyzer.md" in ca and "!include ../configs/sampling.yaml" in ca
    (out / "sub_agents" / "code_analyzer.yaml").write_text(ca)
    (out / "configs" / "greedy.yaml").write_text(GREEDY)
    (out / "eval_config.yaml").write_text(EVAL_CONFIG)
    # skills
    shutil.copy(SRC / "check_patch.py", out / "skills" / "check-patch" / "scripts" / "check_patch.py")
    for sk in ("check-patch", "x3-runner"):
        shutil.copy(SRC / "x3_state.py", out / "skills" / sk / "scripts" / "x3_state.py")
    shutil.copy(SRC / "select_best.py", out / "skills" / "x3-runner" / "scripts" / "select_best.py")
    (out / "skills" / "x3-runner" / "SKILL.md").write_text(
        "---\nname: x3-runner\ndescription: Helper steps of the three-run pipeline. gate_1, gate_2 and gate_3 record "
        "the previous run, reset the workspace and start the next run (or finish early); crashed_1, crashed_2 and "
        "crashed_3 mark a run that came back as an error; select_best picks and applies the best recorded change.\n"
        "---\n\nCall run_skill_script with skill_name x3-runner and the file_path your instructions name. The gate "
        "scripts take args calls_remaining and elapsed_s from get_status; the crashed scripts take args error_type; "
        "select_best takes no args.\n\nOutput START: call your run tool once with the request text your instructions "
        "give. A gate script output FINISHED_EARLY, FINAL_LOCKED, FLAGGED, NOT_FLAGGED or ALREADY_RAN: reply DONE "
        "(only the finalizer submits). select_best output APPLIED or FINAL_LOCKED: call submit_patch, then reply "
        "DONE.\n")  # E031 (1)
    print("wrote", out)


if __name__ == "__main__":
    main()
