#!/usr/bin/env python3
"""Generate the E024 bundle from src/ (one source for the shared state module and the 8 stage entry scripts).
`python experiments/E024-alt-pairs/make_bundle.py` writes bundle/ (base E4B, no adapters).

E024 = E023-alternative with the user's spec of 2026-11-29: locator_b removed (locator_a unchanged writes Target A),
six patchers on Target A in three pairs from two prompt templates (try: patcher_1/3/5; repair: patcher_2/4/6, which
repair the pair's first candidate when its tests failed and otherwise make a fresh try), patcher_2/4/6 at temperature
0.55, a consensus lock after 3 identical all-passing candidates, and select_best ranked by (all tests passed,
normalized-diff group size, smallest diff, earliest) with no model tie choice (choose_<x>.py removed).
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
STAGES = ["locator_a", "patcher_1", "patcher_2", "patcher_3", "patcher_4", "patcher_5", "patcher_6", "finalizer"]
# E023's per-stage sampling kept (patcher_1 0.0, patcher_3 0.3, patcher_5 0.8); patcher_2/4/6 at 0.55 (user 2026-11-29:
# one stage per slot, the same temperature for its repair and its fresh try)
CONFIG = {"locator_a": "greedy", "patcher_1": "greedy", "patcher_2": "second", "patcher_3": "repair",
          "patcher_4": "second", "patcher_5": "explore_high", "patcher_6": "second", "finalizer": "finalizer"}
SAMPLING = {"greedy": (0.0, 1.0, 6144, 2048), "repair": (0.3, 0.95, 6144, 2048), "second": (0.55, 0.95, 6144, 2048),
            "explore_high": (0.8, 0.95, 6144, 2048), "finalizer": (0.0, 1.0, 2048, 512)}
TEMPLATE = {"patcher_1": "try", "patcher_2": "repair", "patcher_3": "try", "patcher_4": "repair", "patcher_5": "try",
            "patcher_6": "repair"}
FOCUS = {
    "patcher_1": "pair 1, first try: your packet is the full code of the site to change.",
    "patcher_2": "pair 1, second: repair candidate 1 if its tests failed, otherwise a fresh try from the file's imports, "
                 "class outline and test list.",
    "patcher_3": "pair 2, first try: your packet is only the file to change.",
    "patcher_4": "pair 2, second: repair candidate 3 if its tests failed, otherwise a fresh try from the file to change.",
    "patcher_5": "pair 3, first try: your packet is the file to change and its test files.",
    "patcher_6": "pair 3, second: repair candidate 5 (or the failing candidate closest to passing) if its tests failed, "
                 "otherwise a fresh try from the file to change and its test files.",
}
# patchers edit through patch-harness scripts/edit.py, not the built-in edit_file (user, 2026-11-27, after Step 1 run 4)
TOOLS = {"locator_a": [], "finalizer": ["submit_patch"]} | {f"patcher_{i}": [] for i in range(1, 7)}
SKILLS = {"locator_a": ["patch-harness", "code-nav"], "finalizer": ["patch-harness"]} | \
         {f"patcher_{i}": ["patch-harness", "code-nav"] for i in range(1, 7)}
DESC = {"locator_a": "Finds the code to change and writes the Target A packet.",
        "finalizer": "Selects and applies the winning candidate, then submits."} | \
       {s: f"Records one candidate fix ({FOCUS[s].split(':')[0]})." for s in FOCUS}


def skill_md(name, desc, body):
    return f"---\nname: {name}\ndescription: \"{desc}\"\n---\n\n{body}\n"  # quoted: descriptions contain colons


def build(out: Path) -> None:
    if out.exists():
        shutil.rmtree(out)
    (out / "configs").mkdir(parents=True)
    (out / "sub_agents").mkdir()
    (out / "prompts").mkdir()
    (out / "agent.yaml").write_text(
        "agent_class: SequentialAgent\nname: alternative_pipeline\n"
        "description: Staged repair pipeline (locator, six patchers in three pairs, finalizer) for one issue.\nsub_agents:\n"
        + "".join(f"  - config_path: sub_agents/{s}.yaml\n" for s in STAGES))
    (out / "eval_config.yaml").write_text("evaluation:\n  timeout_seconds: 45\n  max_tool_calls: 90\n"
                                          "  max_time_minutes: 5\n  max_turns: 100\n")
    for name, (t, p, mx, th) in SAMPLING.items():
        (out / "configs" / f"{name}.yaml").write_text(
            f"temperature: {t}\ntop_p: {p}\nmax_output_tokens: {mx}\nthinking_config:\n  thinking_budget: {th}\n"
            "  include_thoughts: true\n")
    templates = {n: (SRC / "prompts" / f"{n}.md").read_text() for n in ("try", "repair")}
    for s in STAGES:
        if s.startswith("patcher"):
            prompt = templates[TEMPLATE[s]] + (f"Your stage: {s}. Your enter script: scripts/enter_{s}.py. Your focus: "
                                               f"{FOCUS[s]}\n")
        else:
            prompt = (SRC / "prompts" / f"{s}.md").read_text()
        (out / "prompts" / f"{s}.md").write_text(prompt)
        tools = TOOLS[s]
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
    (out / "skills" / "patch-harness" / "SKILL.md").write_text(skill_md(
        "patch-harness", "Stage entry, code edits, candidate recording and final selection for the staged pipeline. "
        "Only edit.py and nav.py take args.",
        "Call run_skill_script with skill_name patch-harness and one of these file_path values (no args unless "
        "listed):\n"
        "- scripts/enter_<stage>.py: the first call of every stage (prints its packet).\n"
        "- scripts/edit.py: patchers, one code edit, args filepath (path from the repository root), old_string (copied "
        "from the code without the L123: prefixes) and new_string -> EDIT MADE, or EDIT NOT MADE and why.\n"
        "- scripts/eval_candidate.py: patchers, once after all edits (prints RECORDED or FIX).\n"
        "- scripts/select_best.py: the finalizer (prints APPLIED).\n"
        "- scripts/nav.py: the same code reader as code-nav (args mode read_symbol and symbol path::Name)."))


if __name__ == "__main__":
    build(HERE / "bundle")
    print("wrote", HERE / "bundle")
