#!/usr/bin/env python3
"""Generate the E023 'alternative' bundle from src/ (one source for the shared state module, the 9 stage entry
scripts and the option scripts). `python experiments/E023-alternative/make_bundle.py` writes:

  bundle/            the spec as written (Steps 1-4: base E4B, no adapters; test-oracle dropped after Step 3a, user 2026-11-28)
  bundle-nosubmit/   Step 1 probe only: the finalizer has no submit_patch and is told to stop after select_best, so
                     the harness's continuation nudges restart the SequentialAgent (tests the FINAL lock)
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
STAGES = ["locator_a", "locator_b", "patcher_1", "patcher_2", "patcher_3", "patcher_4", "patcher_5", "patcher_6",
          "finalizer"]
CONFIG = {"locator_a": "greedy", "locator_b": "explore", "patcher_1": "greedy", "patcher_2": "moderate",
          "patcher_3": "repair", "patcher_4": "explore", "patcher_5": "explore_high", "patcher_6": "explore_high",
          "finalizer": "finalizer"}
SAMPLING = {"greedy": (0.0, 1.0, 6144, 2048), "repair": (0.3, 0.95, 6144, 2048), "moderate": (0.4, 0.95, 6144, 2048),
            "explore": (0.7, 0.95, 6144, 2048), "explore_high": (0.8, 0.95, 6144, 2048),
            "finalizer": (0.0, 1.0, 2048, 512)}
FOCUS = {
    "patcher_1": "Target A, first attempt: make the most direct fix the issue asks for.",
    "patcher_2": "Target B, an alternative location (if the packet says Target B was not written, it is Target A): "
                 "make the fix there.",
    "patcher_3": "Target A, repair: the packet shows candidate 1 on Target A and what happened. Fix its errors or test "
                 "failures, or take a different approach if candidate 1 was the wrong idea.",
    "patcher_4": "Target B, repair or explore: the packet shows candidate 2 on Target B and what happened. Fix what "
                 "went wrong, or try a different approach.",
    "patcher_5": "Target A, a fresh independent attempt: earlier candidates are not shown; solve it your own way.",
    "patcher_6": "Target B, a fresh independent attempt: earlier candidates are not shown; solve it your own way.",
}
# patchers edit through patch-harness scripts/edit.py, not the built-in edit_file (user, 2026-11-27, after Step 1 run 4)
TOOLS = {"locator_a": [], "locator_b": [], "finalizer": ["submit_patch"]} | {f"patcher_{i}": [] for i in range(1, 7)}
SKILLS = {"locator_a": ["patch-harness", "code-nav"], "locator_b": ["patch-harness", "code-nav"],
          "finalizer": ["patch-harness"]} | {f"patcher_{i}": ["patch-harness", "code-nav"] for i in range(1, 7)}
DESC = {"locator_a": "Finds the code to change and writes the Target A packet.",
        "locator_b": "Writes Target B, an alternative location to Target A.",
        "finalizer": "Selects and applies the winning candidate, then submits."} | \
       {s: f"Records one candidate fix ({FOCUS[s].split(':')[0]})." for s in FOCUS}
NOSUBMIT_FINALIZER = """{problem_description}

---

You are the finalizer, the last stage of a staged repair pipeline (probe build: you cannot submit). Use these steps:

1. Call run_skill_script with skill_name patch-harness and file_path scripts/enter_finalizer.py, with no args.
2. Call run_skill_script with skill_name patch-harness and file_path scripts/select_best.py, with no args.
3. Whatever it prints, reply with the text DONE. Do not call more tools.
"""


def skill_md(name, desc, body):
    return f"---\nname: {name}\ndescription: \"{desc}\"\n---\n\n{body}\n"  # quoted: descriptions contain colons


def build(out: Path, nosubmit: bool) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "configs").mkdir(parents=True)
    (out / "sub_agents").mkdir()
    (out / "prompts").mkdir()
    (out / "agent.yaml").write_text(
        "agent_class: SequentialAgent\nname: alternative_pipeline\n"
        "description: Staged repair pipeline (locators, six patchers, finalizer) for one issue.\nsub_agents:\n"
        + "".join(f"  - config_path: sub_agents/{s}.yaml\n" for s in STAGES))
    (out / "eval_config.yaml").write_text("evaluation:\n  timeout_seconds: 45\n  max_tool_calls: 90\n"
                                          "  max_time_minutes: 5\n  max_turns: 100\n")
    for name, (t, p, mx, th) in SAMPLING.items():
        (out / "configs" / f"{name}.yaml").write_text(
            f"temperature: {t}\ntop_p: {p}\nmax_output_tokens: {mx}\nthinking_config:\n  thinking_budget: {th}\n"
            "  include_thoughts: true\n")
    common = (SRC / "prompts" / "patcher_common.md").read_text()
    for s in STAGES:
        if s.startswith("patcher"):
            prompt = common + (f"Your stage: {s}. Your enter script: scripts/enter_{s}.py. Your focus: {FOCUS[s]}\n")
        elif s == "finalizer" and nosubmit:
            prompt = NOSUBMIT_FINALIZER
        else:
            prompt = (SRC / "prompts" / f"{s}.md").read_text()
        (out / "prompts" / f"{s}.md").write_text(prompt)
        tools = [x for x in TOOLS[s] if not (nosubmit and x == "submit_patch")]
        y = [f"name: {s}", f"model: {MODEL}", f"description: {DESC[s]}", f"instruction: !include ../prompts/{s}.md",
             "include_contents: none"]
        if tools:
            y += ["tools:"] + [f"  - {x}" for x in tools]
        y += ["skills:"] + [f"  - skills/{x}" for x in SKILLS[s]]
        y += [f"generate_content_config: !include ../configs/{CONFIG[s]}.yaml"]
        (out / "sub_agents" / f"{s}.yaml").write_text("\n".join(y) + "\n")
    # skills
    nav = out / "skills" / "code-nav" / "scripts"
    nav.mkdir(parents=True)
    shutil.copy(SRC / "nav.py", nav / "nav.py")
    shutil.copy(SRC / "alt_state.py", nav / "alt_state.py")
    shutil.copy(ROOT / "agent/skills/localize/scripts/localize.py", nav / "localize.py")  # the ranker search uses
    (out / "skills" / "code-nav" / "SKILL.md").write_text(skill_md(
        "code-nav", "Find, read and package the code to change: AST symbol search, line-numbered reading, test "
        "mapping and the target packet for later stages.",
        "Call run_skill_script with skill_name code-nav, file_path scripts/nav.py and args mode plus one more key:\n"
        "- mode search, query: identifiers, error messages and file names from the issue -> Top-5 path::Name.\n"
        "- mode read_symbol, symbol: path::Name (or path:start:end) -> the code with L123: line prefixes.\n"
        "- mode find_tests, file: a source path -> existing test files that cover it.\n"
        "- mode write_packet, sites: one to three path::Name separated by commas (locator stages only)."))
    ph = out / "skills" / "patch-harness" / "scripts"
    ph.mkdir(parents=True)
    shutil.copy(SRC / "alt_state.py", ph / "alt_state.py")
    for f in ("eval_candidate.py", "select_best.py", "nav.py", "edit.py"):  # nav.py here too: Step 1 patchers called
        shutil.copy(SRC / f, ph / f)                     # it under skill_name patch-harness 35 times (SCRIPT_NOT_FOUND)
    shutil.copy(ROOT / "agent/skills/localize/scripts/localize.py", ph / "localize.py")
    stub = ("#!/usr/bin/env python3\nimport os\nimport sys\n\nsys.path.insert(0, os.path.join(os.getcwd(), \"scripts\"))\n"
            "sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))\nimport alt_state  # noqa: E402\n\n")
    for s in STAGES:
        (ph / f"enter_{s}.py").write_text(stub + f'alt_state.enter("{s}")\n')
    for letter in "abcdef":
        (ph / f"choose_{letter}.py").write_text(stub + f'alt_state.choose("{letter.upper()}")\n')
    (out / "skills" / "patch-harness" / "SKILL.md").write_text(skill_md(
        "patch-harness", "Stage entry, code edits, candidate recording and final selection for the staged pipeline. "
        "Only edit.py and nav.py take args.",
        "Call run_skill_script with skill_name patch-harness and one of these file_path values (no args unless "
        "listed):\n"
        "- scripts/enter_<stage>.py: the first call of every stage (prints its packet).\n"
        "- scripts/edit.py: patchers, one code edit, args filepath (path from the repository root), old_string (copied "
        "from the code without the L123: prefixes) and new_string -> EDIT MADE, or EDIT NOT MADE and why.\n"
        "- scripts/eval_candidate.py: patchers, once after all edits (prints RECORDED or FIX).\n"
        "- scripts/select_best.py: the finalizer (prints APPLIED or TIE with options).\n"
        "- scripts/choose_a.py to scripts/choose_f.py: the finalizer, to pick a tied option.\n"
        "- scripts/nav.py: the same code reader as code-nav (args mode read_symbol and symbol path::Name)."))


if __name__ == "__main__":
    build(HERE / "bundle", nosubmit=False)
    build(HERE / "bundle-nosubmit", nosubmit=True)
    print("wrote", HERE / "bundle", "and", HERE / "bundle-nosubmit")
