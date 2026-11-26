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


def run(repo, skill, script, _argv=None, **args):
    """One run_skill_script call, as ADK's wrapper does it (a dict -> --key value; a list -> passed as it is)."""
    td = tempfile.mkdtemp()
    shutil.copytree(BUNDLE / "skills" / skill / "scripts", Path(td) / "scripts")
    argv = [f"scripts/{script}"] + (list(_argv) if _argv is not None else
                                    [x for k, v in args.items() for x in (f"--{k}", str(v))])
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
    check("workspace holds the best candidate after recording", "if b == 0:" in subprocess.run(
        ["git", "diff"], cwd=repo, capture_output=True, text=True).stdout, "not applied")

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
    dd = subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout
    check("unarmed edit -> ERROR, edit dropped, best candidate kept", out.startswith("ERROR: Call enter_patcher_4.py first")
          and "LIMIT = 11" not in dd and "if b == 0:" in dd, out + dd)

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

    # Step 1 run 2 fixes (2026-11-26)
    repo4 = make_repo()
    (repo4 / "tests" / "test_fmt.py").write_text("from calc.fmt import ratio_text\n\n\ndef test_ratio():\n"
                                                 "    assert ratio_text(4, 2) == '2.00'\n")
    subprocess.run(["git", "add", "-A"], cwd=repo4)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "fmt test"], cwd=repo4)
    run(repo4, "patch-harness", "enter_locator_a.py")
    run(repo4, "code-nav", "nav.py", mode="search", query=issue)
    run(repo4, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::safe_div")
    run(repo4, "patch-harness", "enter_locator_b.py")
    run(repo4, "code-nav", "nav.py", mode="write_packet", sites="calc/fmt.py::ratio_text")
    d4, st4 = state(repo4)
    ta, tb = st4["targets"]["a"]["tests"], st4["targets"]["b"]["tests"]
    out = run(repo4, "patch-harness", "enter_patcher_1.py")
    check("patcher sees the shared test list", "Tests run for every candidate" in out and "tests/test_fmt.py" in out, out)
    edit(repo4, "calc/ops.py", "    return a / b\n", "    if b == 0:\n        return None\n    return a / b\n")
    run(repo4, "patch-harness", "eval_candidate.py")
    c1 = json.loads((d4 / "pool" / "cand_1.json").read_text())
    check("Target A candidate runs Target B's tests too", "tests/test_fmt.py" in (c1["test_cmd"] or "") and
          "tests/test_ops.py" in (c1["test_cmd"] or "") and c1["existing_pytest_total"] == 3, json.dumps(c1)[:300] +
          f" A={ta} B={tb}")
    run(repo4, "patch-harness", "enter_patcher_2.py")
    edit(repo4, "calc/fmt.py", "    r = safe_div(a, b)\n", "    r = safe_div(a, b) if b else None\n")
    run(repo4, "patch-harness", "eval_candidate.py")
    c2 = json.loads((d4 / "pool" / "cand_2.json").read_text())
    check("both candidates ran the same tests", c1["test_set"] == c2["test_set"] and c1["test_cmd"] == c2["test_cmd"],
          f"{c1['test_cmd']} | {c2['test_cmd']}")
    sys.dont_write_bytecode = True  # no __pycache__/*.pyc in the bundle (the scorer rejects .pyc)
    sys.path.insert(0, str(BUNDLE / "skills" / "patch-harness" / "scripts"))
    import eval_candidate as EC
    r = EC.run_tests(str(repo4), ["tests/test_ops.py -k nomatch_xyz", "tests/test_fmt.py"], 20)
    check("-k applies to its own file only; no match -> whole file", r["passed"] == 3 and r["total"] == 3, json.dumps(r)[:300])
    r = EC.run_tests(str(repo4), ["tests/test_ops.py -k test_div", "tests/test_fmt.py"], 20)
    check("-k keeps its filter on its own file", r["total"] == 2, json.dumps(r)[:300])

    # the dspy-8053 case: a patcher runs past the tail and the finalizer never runs
    run(repo4, "patch-harness", "enter_patcher_3.py")
    edit(repo4, "calc/ops.py", "LIMIT = 10", "LIMIT = 12")  # a half-done edit
    b4 = json.loads((d4 / "baseline_state.json").read_text())
    b4["task_start_ts"] = time.time() - 256  # past TAIL (255 s at scale 1)
    (d4 / "baseline_state.json").write_text(json.dumps(b4))
    out = run(repo4, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py::safe_div")
    dd = subprocess.run(["git", "diff"], cwd=repo4, capture_output=True, text=True).stdout
    best = S_best = json.loads((d4 / "pool" / "cand_1.json").read_text())
    check("past the tail: TIME_UP and the best candidate is in the workspace", out.startswith("TIME_UP") and
          "LIMIT = 12" not in dd and ("if b == 0:" in dd or "if b else None" in dd), out + dd)
    out = run(repo4, "patch-harness", "eval_candidate.py")
    check("eval after TIME_UP -> STAGE_COMPLETE, nothing recorded", out.startswith("STAGE_COMPLETE") and
          not (d4 / "pool" / "cand_3.json").exists(), out)
    out = run(repo4, "patch-harness", "enter_patcher_4.py")
    check("next patcher is gated and the best stays applied", out.startswith("TIME_GATE_SKIP") and ("if b == 0:" in
          subprocess.run(["git", "diff"], cwd=repo4, capture_output=True, text=True).stdout or "if b else None" in
          subprocess.run(["git", "diff"], cwd=repo4, capture_output=True, text=True).stdout), out)
    # an armed patcher that reaches eval_candidate only after the tail: recorded untested
    d4st = json.loads((d4 / "stage_state.json").read_text())
    d4st.update(active_stage="patcher_5", armed_stage="patcher_5", stage_done=False)
    (d4 / "stage_state.json").write_text(json.dumps(d4st))
    subprocess.run(["git", "checkout", "--", "."], cwd=repo4)
    edit(repo4, "calc/ops.py", "    return a / b\n", "    return a / b if b else None\n")
    out = run(repo4, "patch-harness", "eval_candidate.py")
    c5 = json.loads((d4 / "pool" / "cand_5.json").read_text()) if (d4 / "pool" / "cand_5.json").exists() else {}
    check("late eval records the candidate untested", out.startswith("RECORDED cand_5") and c5.get("tests_skipped_late")
          and c5.get("existing_pytest_total") == 0, out)
    dd = subprocess.run(["git", "diff"], cwd=repo4, capture_output=True, text=True).stdout
    check("a tested candidate still outranks the untested one", "a / b if b else None" not in dd, dd)
    # Step 1 run 3 fixes (2026-11-27): the repeated code-nav calls
    repo5 = make_repo()
    (repo5 / "calc" / "compat.py").write_text(
        "import sys\n\nif sys.version_info >= (3, 10):\n    def match_seq(node):\n        return node\n\n"
        "    class Visitor:\n        def visit(self, node):\n            return match_seq(node)\nelse:\n"
        "    def match_seq(node):\n        return None\n")
    subprocess.run(["git", "add", "-A"], cwd=repo5)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "compat"], cwd=repo5)
    run(repo5, "patch-harness", "enter_locator_a.py")
    out = run(repo5, "code-nav", "nav.py", mode="read_symbol", symbol="calc/compat.py::match_seq")
    check("defs inside a top-level if are symbols (add-trailing-comma match.py)", "lines 4-5" in out, out)
    out = run(repo5, "code-nav", "nav.py", mode="read_symbol", symbol="calc/compat.py::Visitor.visit")
    check("methods of a class inside an if", "return match_seq(node)" in out, out)
    out = run(repo5, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py")
    check("bare path -> ready-to-copy path::Name sites", "calc/ops.py::safe_div [6:8]" in out and
          "calc/ops.py::Meter.to_km" in out, out)
    out = run(repo5, "code-nav", "nav.py", _argv=['--"mode"', '"read_symbol"', '--"symbol"', '"calc/ops.py::safe_div"'])
    check("keys wrapped in quotes (einsumt-2 patcher_1)", "L8:     return a / b" in out, out)
    out = run(repo5, "code-nav", "nav.py", _argv=["mode: read_symbol", "symbol: calc/ops.py::scale"])
    check("a list of 'key: value' strings", "def scale" in out, out)
    out = run(repo5, "code-nav", "nav.py", _argv=["read_symbol", "calc/fmt.py::ratio_text"])
    check("a list of a bare mode and a site", "def ratio_text" in out, out)
    out = run(repo5, "code-nav", "nav.py", mode="read_symbol", symbol="calc.ops.safe_div")
    check("dotted module.Name -> path::Name", "L8:     return a / b" in out, out)
    run(repo5, "code-nav", "nav.py", mode="search", query=issue)
    out = run(repo5, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py")
    check("write_packet with a bare file path picks the best-ranked symbol (sqlglot-4563 locator_b)",
          out.startswith("PACKET WRITTEN (Target A): calc/ops.py::safe_div (picked"), out)
    run(repo5, "patch-harness", "enter_locator_b.py")
    run(repo5, "code-nav", "nav.py", mode="search", query="safe_div result is wrong after scale multiplies the values")
    out = run(repo5, "code-nav", "nav.py", mode="write_packet", sites="calc.ops")
    _, st5 = state(repo5)
    check("locator_b: a dotted module path, the pick skips Target A's site",
          out.startswith("PACKET WRITTEN (Target B)") and st5["targets"]["b"]["sites"][0].startswith("calc/ops.py::")
          and st5["targets"]["b"]["sites"][0] != "calc/ops.py::safe_div", out)
    repo6 = make_repo()
    run(repo6, "patch-harness", "enter_locator_a.py")
    out = run(repo6, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::nope")
    check("unknown name in write_packet -> NOT FOUND with the file's sites", out.startswith("NOT FOUND") and
          "calc/ops.py::safe_div" in out and "PACKET" not in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py")
    check("bare path with no search query -> sites to copy, no packet", out.startswith("NOT FOUND") and
          "calc/ops.py::scale" in out, out)
    d5, _ = state(repo5)
    d6, _ = state(repo6)
    for p in (repo.parent, repo2.parent, repo3.parent, repo4.parent, repo5.parent, repo6.parent, d, d2, d3, d4, d5, d6):
        shutil.rmtree(p, ignore_errors=True)
    print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
