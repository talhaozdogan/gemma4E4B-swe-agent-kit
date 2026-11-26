#!/usr/bin/env python3
"""Model-free test of the E023 skills, run the way ADK runs them (scripts materialized in a temp dir, cwd there,
$PWD = the task repo, runpy). `.venv/bin/python -I experiments/E023-alternative/test_skills.py` -> ALL OK."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"
FAILED = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  <- {detail[:400]}"))
    if not cond:
        FAILED.append(name)


def run(repo, skill, script, **args):
    """One run_skill_script call, as ADK's wrapper does it."""
    td = tempfile.mkdtemp()
    shutil.copytree(BUNDLE / "skills" / skill / "scripts", Path(td) / "scripts")
    argv = [f"scripts/{script}"] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
    code = (f"import os, runpy, sys\nos.chdir({td!r})\nsys.argv = {argv!r}\n"
            f"runpy.run_path({argv[0]!r}, run_name='__main__')\n")
    env = dict(os.environ, PWD=str(repo))
    # ADK's code executor writes the call as .adk_exec_<hash>.py in the repo while it runs (seen in Step 1): the
    # skill's script sources plus sys.argv with the query, inside def _materialize_and_run()
    files = {f"scripts/{f.name}": f.read_text() for f in (BUNDLE / "skills" / skill / "scripts").glob("*.py")}
    wrapper = repo / ".adk_exec_0123abcd.py"
    wrapper.write_text(f"_files = {files!r}\ndef _materialize_and_run():\n    sys_argv = {argv!r}\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env, capture_output=True, text=True, timeout=60)
    wrapper.unlink()
    shutil.rmtree(td, ignore_errors=True)
    return (r.stdout + r.stderr).strip()


def make_repo():
    repo = Path(tempfile.mkdtemp()) / "proj"
    (repo / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "calc" / "__init__.py").write_text("")
    (repo / "calc" / "ops.py").write_text(
        "import math\n\nLIMIT = 10\n\n\ndef safe_div(a, b):\n    \"\"\"Divide a by b; return None when b is zero.\"\"\"\n"
        "    return a / b\n\n\ndef scale(values, factor):\n    return [v * factor for v in values]\n\n\n"
        "class Meter:\n    unit = 'm'\n\n    def __init__(self, n):\n        self.n = n\n\n    def to_km(self):\n"
        "        return self.n / 1000\n")
    (repo / "calc" / "fmt.py").write_text("from calc.ops import safe_div\n\n\ndef ratio_text(a, b):\n"
                                          "    r = safe_div(a, b)\n    return 'n/a' if r is None else f'{r:.2f}'\n")
    (repo / "tests" / "test_ops.py").write_text(
        "from calc.ops import safe_div, scale\n\n\ndef test_div():\n    assert safe_div(4, 2) == 2\n\n\n"
        "def test_scale():\n    assert scale([1, 2], 3) == [3, 6]\n")
    subprocess.run(["git", "init", "-q"], cwd=repo)
    subprocess.run(["git", "add", "-A"], cwd=repo)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "init"], cwd=repo)
    return repo


def edit(repo, rel, old, new):
    p = repo / rel
    s = p.read_text()
    assert old in s, (rel, old)
    p.write_text(s.replace(old, new, 1))


def state(repo):
    import hashlib
    d = Path(tempfile.gettempdir()) / ("alt_" + hashlib.sha1(os.path.realpath(repo).encode()).hexdigest()[:12])
    return d, json.loads((d / "stage_state.json").read_text())


def main():
    repo = make_repo()
    issue = "safe_div raises ZeroDivisionError when b is 0; it should return None (calc/ops.py)."
    out = run(repo, "patch-harness", "enter_locator_a.py")
    check("enter_locator_a records the baseline", "BASELINE recorded" in out, out)
    out = run(repo, "code-nav", "nav.py", mode="search", query=issue)
    check("search ranks safe_div first", out.splitlines()[1].split()[1] == "calc/ops.py::safe_div", out)
    out = run(repo, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py::safe_div")
    check("read_symbol prints L-numbered lines", "L8:     return a / b" in out, out)
    out = run(repo, "code-nav", "nav.py", mode="find_tests", file="calc/ops.py")
    check("find_tests finds tests/test_ops.py", "tests/test_ops.py" in out, out)
    out = run(repo, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::safe_div")
    check("write_packet Target A", out.startswith("PACKET WRITTEN (Target A)"), out)
    out = run(repo, "code-nav", "nav.py", mode="search", query="anything")
    check("stage_done short-circuits locator_a", out.startswith("STAGE_COMPLETE"), out)
    d, st = state(repo)
    check("packet has the target and its tests", "TARGET calc/ops.py::safe_div" in (d / "target_a.md").read_text()
          and st["targets"]["a"]["tests"] == ["tests/test_ops.py"], (d / "target_a.md").read_text()[-300:])

    out = run(repo, "patch-harness", "enter_locator_b.py")
    check("enter_locator_b shows Target A", "Target A sites: calc/ops.py::safe_div" in out, out)
    out = run(repo, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::safe_div")
    check("Target B may not repeat Target A", out.startswith("REJECTED"), out)
    out = run(repo, "code-nav", "nav.py", mode="write_packet", sites="calc/fmt.py::ratio_text,calc/ops.py::scale")
    check("write_packet Target B (2 sites)", out.startswith("PACKET WRITTEN (Target B)"), out)

    out = run(repo, "patch-harness", "enter_patcher_1.py")
    check("patcher_1 gets Target A", "Target A" in out and "TARGET calc/ops.py::safe_div" in out, out)
    edit(repo, "calc/ops.py", "    return a / b\n", "    if b == 0:\n        return None\n    return a / b\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("eval_candidate records cand_1 with tests run", out.startswith("RECORDED cand_1") and "tests 2/2" in out, out)
    check("workspace reset after recording", subprocess.run(["git", "diff"], cwd=repo, capture_output=True,
                                                            text=True).stdout == "", "dirty")

    out = run(repo, "patch-harness", "enter_patcher_2.py")
    check("patcher_2 gets Target B", "Target B" in out and "ratio_text" in out, out)
    edit(repo, "calc/fmt.py", "    r = safe_div(a, b)\n", "    r = safe_div(a, b\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("syntax error -> FIX, edits undone", out.startswith("FIX:") and "SyntaxError" in out and
          subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout == "", out)
    edit(repo, "calc/fmt.py", "    r = safe_div(a, b)\n", "    r = safe_div(a, b) if b else None\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("cand_2 recorded after the fix", out.startswith("RECORDED cand_2"), out)

    out = run(repo, "patch-harness", "enter_patcher_3.py")
    check("patcher_3 sees candidate 1 feedback", "Candidate 1" in out and "if b == 0" in out, out)
    edit(repo, "calc/ops.py", "    return a / b\n", "    if b == 0:\n        return None\n    return a / b\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("cand_3 recorded (same fix as cand_1)", out.startswith("RECORDED cand_3"), out)

    d, st = state(repo)  # an edit without its enter script: discarded
    st["armed_stage"] = None
    st["stage_done"] = False
    st["active_stage"] = "patcher_4"
    (d / "stage_state.json").write_text(json.dumps(st))
    edit(repo, "calc/ops.py", "LIMIT = 10", "LIMIT = 11")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("unarmed edit -> ERROR and reset", out.startswith("ERROR: Call enter_patcher_4.py first") and
          subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout == "", out)

    b = json.loads((d / "baseline_state.json").read_text())  # time gates: pretend 216 s have passed
    b["task_start_ts"] = time.time() - 216
    (d / "baseline_state.json").write_text(json.dumps(b))
    out = run(repo, "patch-harness", "enter_patcher_5.py")
    check("patcher_5 time-gated at 216 s (gate 215)", out.startswith("TIME_GATE_SKIP"), out)
    out = run(repo, "patch-harness", "enter_patcher_6.py")
    check("patcher_6 still runs at 216 s (gate 230)", "Target B" in out, out)
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("eval with no edits -> FIX empty diff", out.startswith("FIX: empty diff"), out)

    out = run(repo, "patch-harness", "enter_finalizer.py")
    check("finalizer lists 3 candidates", "Candidates recorded: 3" in out, out)
    out = run(repo, "patch-harness", "select_best.py")
    check("select_best applies the 2-member cluster (cand_1 = cand_3)", out.startswith("APPLIED cand_1"), out)
    diff = subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout
    check("workspace holds the winner", "if b == 0:" in diff, diff)
    out = run(repo, "patch-harness", "enter_locator_a.py")  # a harness nudge restarts the pipeline
    check("restart: enter_locator_a -> FINAL_LOCKED", out.startswith("FINAL_LOCKED"), out)
    out = run(repo, "patch-harness", "enter_patcher_1.py")
    check("restart: patcher_1 -> FINAL_LOCKED, no reset", out.startswith("FINAL_LOCKED") and "if b == 0:" in
          subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout, out)
    out = run(repo, "patch-harness", "enter_finalizer.py")
    check("restart: finalizer told to submit", "call submit_patch" in out, out)
    _, st = state(repo)
    check("events logged", any(e["kind"] == "recorded" for e in st["events"]) and st["skill_calls"] > 20,
          str(st["skill_calls"]))

    repo2 = make_repo()  # a tie: two different fixes with the same score -> options, default applied, choose
    run(repo2, "patch-harness", "enter_locator_a.py")
    run(repo2, "code-nav", "nav.py", mode="search", query=issue)
    run(repo2, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::safe_div")
    for k, new in ((1, "    if b == 0:\n        return None\n    return a / b\n"),
                   (2, "    return None if not b else a / b\n")):
        run(repo2, "patch-harness", f"enter_patcher_{k}.py")
        edit(repo2, "calc/ops.py", "    return a / b\n", new)
        run(repo2, "patch-harness", "eval_candidate.py")
    run(repo2, "patch-harness", "enter_finalizer.py")
    out = run(repo2, "patch-harness", "select_best.py")
    check("tie -> TIE with options", out.startswith("TIE: 2 options"), out)
    d2, st2 = state(repo2)
    other = next(l for l, k in st2["options"].items() if k != json.loads((d2 / "FINAL").read_text())["winner"])
    out = run(repo2, "patch-harness", f"choose_{other.lower()}.py")
    check("choose switches the applied option", out.startswith(f"APPLIED cand_{st2['options'][other]}"), out)
    # Step 1 replays (2026-11-26): the call shapes E4B actually sent
    repo3 = make_repo()
    run(repo3, "patch-harness", "enter_locator_a.py")
    out = run(repo3, "code-nav", "nav.py", query=issue)
    check("search with no mode key", "calc/ops.py::safe_div" in out and ".adk_exec" not in out, out)
    out = run(repo3, "code-nav", "nav.py", symbol="calc/ops.py::safe_div")
    check("read_symbol with no mode key", "L8:     return a / b" in out, out)
    out = run(repo3, "code-nav", "nav.py", symbol="calc/ops.py:safe_div")
    check("read_symbol path:Name (one colon)", "L8:     return a / b" in out, out)
    out = run(repo3, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py:Meter.to_km")
    check("read_symbol path:Class.method", "return self.n / 1000" in out, out)
    out = run(repo3, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py:8")
    check("read_symbol path:LINE -> enclosing function", "lines 6-8" in out and "safe_div" in out, out)
    out = run(repo3, "code-nav", "nav.py", mode="read_file", symbol="calc/fmt.py::ratio_text")
    check("unknown mode read_file -> read_symbol", "def ratio_text" in out, out)
    out = run(repo3, "code-nav", "nav.py", mode="read_symbol", symbol="safe_div")
    check("bare name -> search results, not a dead end", "calc/ops.py::safe_div" in out, out)
    out = run(repo3, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py")
    check("bare path -> its symbol list", "safe_div" in out and "Meter.to_km" in out, out)
    out = run(repo3, "code-nav", "nav.py", sites="calc/ops.py::safe_div")
    check("write_packet with no mode key (sites only)", out.startswith("PACKET WRITTEN (Target A)"), out)
    run(repo3, "patch-harness", "enter_locator_b.py")
    run(repo3, "code-nav", "nav.py", sites="calc/fmt.py::ratio_text")
    out = run(repo3, "patch-harness", "enter_patcher_1.py")
    check("patcher gets the packet written without mode keys", "TARGET calc/ops.py::safe_div" in out, out)
    out = run(repo3, "patch-harness", "nav.py", symbol="calc/fmt.py::ratio_text")
    check("nav.py under skill_name patch-harness", "def ratio_text" in out, out)
    out = run(repo3, "code-nav", "nav.py", sites="calc/fmt.py::ratio_text")
    check("sites outside a locator -> read, no packet", "def ratio_text" in out and "PACKET" not in out, out)
    d3, _ = state(repo3)
    for p in (repo.parent, repo2.parent, repo3.parent, d, d2, d3):
        shutil.rmtree(p, ignore_errors=True)
    print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
