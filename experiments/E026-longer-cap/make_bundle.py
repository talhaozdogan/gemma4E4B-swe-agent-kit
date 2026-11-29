#!/usr/bin/env python3
"""Generate the E026 bundle from src/ (one source for the shared state module and the 8 stage entry scripts).
`python experiments/E026-longer-cap/make_bundle.py` writes bundle/ (base E4B, no adapters).

E026 = E025-fresh-views with the per-task time limit 5 -> 5.75 min (user 2026-11-29: aim at ~10 h for 120 tasks):
eval_config max_time_minutes 5.75 and alt_state's stage gates and TAIL x1.15. Everything else as E025:

E025 = E024-alt-pairs with the user's spec of 2026-11-29 (second): no repair stages; six independent fresh tries on
Target A from the try template; patcher_1/3/5 see the full Target A packet, patcher_2/4/6 the unanchored view (file
path, imports, class outline, existing test file paths); temperatures 0.25 / 0.35 / 0.40 / 0.50 / 0.55 / 0.55; the
early lock fires on 3 valid candidates with the same normalized diff (no test requirement); select_best ranks
consensus-first (group size, then all passed / share passed, then smallest diff, earliest). locator_a unchanged.
"""
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SRC = HERE / "src"
MODEL = "gemma-4-e4b-it-qat-w4a16-ct"
STAGES = ["locator_a", "patcher_1", "patcher_2", "patcher_3", "patcher_4", "patcher_5", "patcher_6", "finalizer"]
# per-stage temperatures (user 2026-11-29): patcher_1..6 = 0.25, 0.35, 0.40, 0.50, 0.55, 0.55 (top_p 0.95 as E023's
# sampled stages); locator_a and the finalizer as E023 (greedy)
CONFIG = {"locator_a": "greedy", "patcher_1": "t025", "patcher_2": "t035", "patcher_3": "t040", "patcher_4": "t050",
          "patcher_5": "t055", "patcher_6": "t055", "finalizer": "finalizer"}
SAMPLING = {"greedy": (0.0, 1.0, 6144, 2048), "t025": (0.25, 0.95, 6144, 2048), "t035": (0.35, 0.95, 6144, 2048),
            "t040": (0.4, 0.95, 6144, 2048), "t050": (0.5, 0.95, 6144, 2048), "t055": (0.55, 0.95, 6144, 2048),
            "finalizer": (0.0, 1.0, 2048, 512)}
TEMPLATE = {f"patcher_{i}": "try" for i in range(1, 7)}
FULL = "a fresh try: your packet is the full code of the site to change."
UNANCHORED = ("a fresh try: your packet is the file to change with its imports, class outline and test files; find the "
              "code to change yourself.")
FOCUS = {f"patcher_{i}": (FULL if i % 2 else UNANCHORED) for i in range(1, 7)}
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
        "description: Staged repair pipeline (locator, six independent patchers, finalizer) for one issue.\nsub_agents:\n"
        + "".join(f"  - config_path: sub_agents/{s}.yaml\n" for s in STAGES))
    (out / "eval_config.yaml").write_text("evaluation:\n  timeout_seconds: 45\n  max_tool_calls: 90\n"
                                          "  max_time_minutes: 5.75\n  max_turns: 100\n")
    for name, (t, p, mx, th) in SAMPLING.items():
        (out / "configs" / f"{name}.yaml").write_text(
            f"temperature: {t}\ntop_p: {p}\nmax_output_tokens: {mx}\nthinking_config:\n  thinking_budget: {th}\n"
            "  include_thoughts: true\n")
    templates = {n: (SRC / "prompts" / f"{n}.md").read_text() for n in set(TEMPLATE.values())}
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
