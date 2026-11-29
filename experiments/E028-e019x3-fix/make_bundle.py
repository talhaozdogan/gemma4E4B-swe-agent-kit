#!/usr/bin/env python3
"""Generate the E028 bundle: `python experiments/E028-e019x3-fix/make_bundle.py` writes bundle/ (base E4B, no adapters).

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
HEADER = "{problem_description}\n\n---\n\nThe text above is the issue to resolve in the repository at /workspace.\n\n"
# E019's system.md -> the run instructions: exact replacements, each found once
RUN_EDITS = [
    ("### 4. Pre-Submit Check With the check-patch Skill, Then Submission",
     "### 4. Final Check With the check-patch Skill, Then Finish"),
    ("- Before every `submit_patch`, call `run_skill_script`", "- Before you finish, call `run_skill_script`"),
    ("- Never call `submit_patch` while check-patch ends with `FIX`; a broken patch scores zero.",
     "- Never finish while check-patch ends with `FIX`; a broken patch scores zero."),
    ("  1. Call `submit_patch`.\n"
     "  2. Verify `patch_size > 0` and `files_changed > 0`. If `patch_size` is 0, your edits did not apply: re-read the "
     "file, edit again, and resubmit. Never claim a change you did not make.\n"
     "  3. Output a short summary of the fix to end the session.",
     "  1. Check that the DIFF STAT of check-patch lists the files you edited. If it shows no changes, your edits did "
     "not apply: re-read the file, edit again, and call check-patch again. Never claim a change you did not make.\n"
     "  2. Output a short summary of the fix to end your turn. There is no submit_patch tool here: the runner saves "
     "the change you leave in the repository."),
    ("- Do NOT conclude without submitting a non-empty patch (`patch_size > 0`).",
     "- Do NOT conclude without a non-empty change in the repository (the DIFF STAT of check-patch shows it)."),
]
RUN_TOOLS = ["run_command", "read_file", "edit_file", "write_file", "get_status", "get_code_neighbors",
             "search_similar_code", "get_code_subgraph"]


def run_prompt() -> str:
    t = (E019 / "prompts" / "system.md").read_text()
    for old, new in RUN_EDITS:
        assert t.count(old) == 1, old[:60]
        t = t.replace(old, new)
    assert t.count("submit_patch") == 1 and "There is no submit_patch tool here" in t
    return HEADER + t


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
        + "".join(f"  - config_path: sub_agents/{n}.yaml\n" for n in
                  ["gate_1", "run_1", "gate_2", "run_2", "gate_3", "run_3", "finalizer"]))
    for k, run in enumerate(RUNS, 1):
        (out / "sub_agents" / f"gate_{k}.yaml").write_text(
            f"name: gate_{k}\nmodel: {MODEL}\ndescription: Records the previous run, resets the workspace and starts "
            f"{run} (or finishes early).\ninstruction: !include ../prompts/gate_{k}.md\ninclude_contents: none\n"
            "tools:\n  - get_status\n  - submit_patch\nskills:\n  - skills/x3-runner\n"
            "generate_content_config: !include ../configs/greedy.yaml\n")
        (out / "prompts" / f"gate_{k}.md").write_text(
            (SRC / "prompts" / "gate.md").read_text().replace("GATE_NAME", f"gate_{k}").replace("GATE_SCRIPT", f"gate_{k}.py"))
        (out / "sub_agents" / f"{run}.yaml").write_text(
            f"name: {run}\nmodel: {MODEL}\ndescription: One independent rollout of the E019 agent.\n"
            "instruction: !include ../prompts/run.md\ninclude_contents: none\ntools:\n"
            + "".join(f"  - {t}\n" for t in tools)
            + "  - agent_tool:\n      config_path: code_analyzer.yaml\n      skip_summarization: false\n"
            "skills:\n  - skills/check-patch\ngenerate_content_config: !include ../configs/sampling.yaml\n")
        (out / "skills" / "x3-runner" / "scripts" / f"gate_{k}.py").write_text(
            f'#!/usr/bin/env python3\n"""gate_{k} (E028, x3-runner): record the previous run, reset the workspace and '
            f'start {run}, or finish early\n(too late, too few tool calls, or the off-by-default 2-of-2 lock). Args: '
            'calls_remaining, elapsed_s (from get_status)."""\n'
            "import os\nimport sys\n\nsys.path.insert(0, os.path.join(os.getcwd(), \"scripts\"))\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport x3_state as S  # noqa: E402\n\n\n"
            f"def main() -> int:\n    calls, el = S.parse_args(sys.argv[1:])\n    print(S.clip(S.gate({k}, calls, el)))\n"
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
        "the previous run, reset the workspace and start the next run (or finish early); select_best picks and applies "
        "the best recorded change.\n---\n\nCall run_skill_script with skill_name x3-runner and the file_path your "
        "instructions name. The gate scripts take args calls_remaining and elapsed_s from get_status; select_best "
        "takes no args.\n\nOutput START: reply with the START line. Output SUBMIT, APPLIED or FINAL_LOCKED: call "
        "submit_patch, then reply DONE.\n")
    print("wrote", out)


if __name__ == "__main__":
    main()
