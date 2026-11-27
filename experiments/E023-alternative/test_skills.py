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


def run(repo, skill, script, bundle=None, **args):
    """One run_skill_script call, as ADK's wrapper does it."""
    bundle = bundle or BUNDLE
    td = tempfile.mkdtemp()
    shutil.copytree(bundle / "skills" / skill / "scripts", Path(td) / "scripts")
    argv = [f"scripts/{script}"] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
    code = (f"import os, runpy, sys\nos.chdir({td!r})\nsys.argv = {argv!r}\n"
            f"runpy.run_path({argv[0]!r}, run_name='__main__')\n")
    env = dict(os.environ, PWD=str(repo))
    # ADK's code executor writes the call as .adk_exec_<hash>.py in the repo while it runs (seen in Step 1): the
    # skill's script sources plus sys.argv with the query, inside def _materialize_and_run()
    files = {f"scripts/{f.name}": f.read_text() for f in (bundle / "skills" / skill / "scripts").glob("*.py")}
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
    # Step 1 run 3 fix (2026-11-27): write_packet with a bare file path (sqlglot-4563 locator_b, 3 times)
    repo5 = make_repo()
    run(repo5, "patch-harness", "enter_locator_a.py")
    out = run(repo5, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py")
    _, st5 = state(repo5)
    check("write_packet with a bare file path -> NOT FOUND with the file's path::Name sites, no packet",
          out.startswith("NOT FOUND") and "calc/ops.py::safe_div [6:8]" in out and "calc/ops.py::Meter.to_km" in out
          and "PACKET" not in out and not st5["targets"].get("a"), out)
    d5, _ = state(repo5)

    # Step 1 run 3 bug (2026-11-27): code the symbol index missed (defs in top-level if/try blocks, nested classes)
    repo6 = make_repo()
    (repo6 / "calc" / "compat.py").write_text(
        "import sys\n\nif sys.version_info >= (3, 10):\n    def match_seq(node):\n        return node\n\n"
        "    class Visitor:\n        def visit(self, node):\n            return match_seq(node)\nelse:\n"
        "    def match_seq(node):\n        return None\n\ntry:\n    import fastlib\nexcept ImportError:\n"
        "    def fast_sum(xs):\n        return sum(xs)\n\n\nclass Dialect:\n    class Generator:\n"
        "        def least_sql(self, e):\n            return 'LEAST' + str(e)\n")
    subprocess.run(["git", "add", "-A"], cwd=repo6)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "compat"], cwd=repo6)
    run(repo6, "patch-harness", "enter_locator_a.py")
    out = run(repo6, "code-nav", "nav.py", mode="read_symbol", symbol="calc/compat.py::match_seq")
    check("def inside a top-level if (first definition wins)", "lines 4-5" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="read_symbol", symbol="calc/compat.py::Visitor.visit")
    check("method of a class inside a top-level if", "lines 8-9" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="read_symbol", symbol="calc/compat.py::fast_sum")
    check("def inside a try/except", "return sum(xs)" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="read_symbol", symbol="calc/compat.py::Dialect.Generator.least_sql")
    check("method of a class nested in a class", "lines 23-24" in out and "Dialect.Generator.least_sql" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="search", query="least_sql LEAST generator")
    check("search names a nested-class method as path::Name", "calc/compat.py::Dialect.Generator.least_sql" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py::Meter.to_km")
    check("top-level class methods unchanged", "lines 21-22" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="write_packet", sites="calc/compat.py")
    check("bare path lists the nested symbols", "calc/compat.py::match_seq [4:5]" in out and
          "calc/compat.py::Dialect.Generator.least_sql [23:24]" in out, out)
    out = run(repo6, "code-nav", "nav.py", mode="write_packet", sites="calc/compat.py::Dialect.Generator.least_sql")
    check("packet for a nested-class method", out.startswith("PACKET WRITTEN (Target A)"), out)
    d6, _ = state(repo6)

    # Step 1 run 4 (2026-11-27, user): patchers edit through patch-harness edit.py (built-in edit_file dropped)
    repo7 = make_repo()
    ops = lambda: (repo7 / "calc" / "ops.py").read_text()
    E = lambda **kw: run(repo7, "patch-harness", "edit.py", **kw)
    run(repo7, "patch-harness", "enter_locator_a.py")
    out = E(filepath="calc/ops.py", old_string="LIMIT = 10", new_string="LIMIT = 11")
    check("edit.py refused outside a patcher stage", out.startswith("ERROR: edit.py is for the patcher stages only")
          and "LIMIT = 10" in ops(), out)
    run(repo7, "code-nav", "nav.py", mode="search", query=issue)
    run(repo7, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::safe_div")
    out = run(repo7, "patch-harness", "enter_patcher_1.py")
    check("patcher packet names edit.py", "the edit call written out in your instructions (file_path scripts/edit.py" in out, out)
    d7, st7 = state(repo7)
    calls0 = st7["skill_calls"]
    fix1 = dict(filepath="calc/ops.py", old_string="    return a / b\n", new_string="    if b == 0:\n        return None\n    return a / b\n")
    out = E(**fix1)
    check("exact unique match -> EDIT MADE", out.startswith("EDIT MADE: calc/ops.py lines 8-10") and "if b == 0:" in ops(), out)
    _, st7 = state(repo7)
    check("edits do not count toward skill_calls (as edit_file did not)", st7["skill_calls"] == calls0 and
          any(e["kind"] == "edit" and e.get("how") == "exact" for e in st7["events"]), str(st7["skill_calls"]))
    out = E(**fix1)  # steputils-3 patcher_6: new_string contains old_string, so a resend applied it twice
    check("identical edit after EDIT MADE -> not run again, no doubled code", out.startswith(
        "EDIT NOT MADE: this exact edit was already made") and ops().count("if b == 0:") == 1, out)
    out = E(filepath="calc/ops.py", old_string="self.n", new_string="self.m")
    check("2+ places -> EDIT NOT MADE with each place", out.startswith("EDIT NOT MADE: old_string occurs 2 times") and
          "at lines 21, 24" in out and "L21:" in out and "self.m" not in ops(), out)
    out = E(filepath="calc/ops.py", old_string="L13: def scale(values, factor):\nL14:     return [v * factor for v in values]",
            new_string="L13: def scale(values, factor):\nL14:     return [v * factor for v in list(values)]")
    check("L123: prefixes copied -> made without them", out.startswith("EDIT MADE") and "without the L123: prefixes" in out
          and "for v in list(values)]" in ops() and "L14:" not in ops(), out)
    out = E(filepath="calc/ops.py", old_string="def to_km(self):\nreturn self.n / 1000",
            new_string="def to_km(self):\n    return self.n / 1000.0")
    check("wrong indentation -> one match ignoring spacing, new_string shifted to the file's indent",
          out.startswith("EDIT MADE") and "ignoring spacing" in out and
          "    def to_km(self):\n        return self.n / 1000.0\n" in ops(), out + ops()[-120:])
    nf = dict(filepath="calc/ops.py", old_string="    return a // b", new_string="    return a / b if b else None")
    out = E(**nf)
    check("not found -> EDIT NOT MADE with the closest lines", out.startswith("EDIT NOT MADE: old_string is not in "
          "calc/ops.py") and "L10:     return a / b" in out, out)
    out = E(**nf)
    check("identical failed edit, file unchanged -> 'already failed', closest lines again",
          out.startswith("EDIT NOT MADE: this exact edit already failed") and "L10:     return a / b" in out, out)
    later = dict(filepath="calc/ops.py", old_string="LIMIT = 12", new_string="LIMIT = 13")
    out = E(**later)
    E(filepath="calc/ops.py", old_string="LIMIT = 10", new_string="LIMIT = 12")
    out = E(**later)
    check("a failed edit runs again once its file changed", out.startswith("EDIT MADE") and "LIMIT = 13" in ops(), out)
    out = E(filepath="calc/nope.py", old_string="x", new_string="y")
    check("missing file -> EDIT NOT MADE, no file", out.startswith("EDIT NOT MADE: there is no file calc/nope.py"), out)
    out = E(filepath="calc/ops.py", old_string="LIMIT = 13")
    check("missing args -> which ones", "missing: new_string" in out, out)
    out = E(filepath=str(repo7 / "calc" / "fmt.py"), old_string="    r = safe_div(a, b)\n", new_string="-- placeholder\n")
    check("absolute path and a value starting with '-'", out.startswith("EDIT MADE: calc/fmt.py") and
          "-- placeholder" in (repo7 / "calc" / "fmt.py").read_text(), out)
    out = E(filepath="calc/ops.py", old_string="import math\n", new_string="")
    check("empty new_string deletes", "removed at line 1" in out and "import math" not in ops(), out)
    out = run(repo7, "patch-harness", "eval_candidate.py")
    check("eval FIX undoes the edits (fmt.py broken)", out.startswith("FIX:") and "calc/fmt.py" in out and
          "LIMIT = 10" in ops(), out)
    out = E(**fix1)
    check("the reset clears the memory: the same edit can be made again", out.startswith("EDIT MADE") and
          ops().count("if b == 0:") == 1, out)
    out = run(repo7, "patch-harness", "eval_candidate.py")
    check("eval_candidate records the edit.py edit", out.startswith("RECORDED cand_1") and "tests 2/2" in out, out)
    out = E(filepath="calc/ops.py", old_string="LIMIT = 10", new_string="LIMIT = 11")
    check("edit after RECORDED -> STAGE_COMPLETE", out.startswith("STAGE_COMPLETE"), out)
    run(repo7, "patch-harness", "enter_finalizer.py")
    out = E(filepath="calc/ops.py", old_string="LIMIT = 10", new_string="LIMIT = 11")
    check("finalizer cannot edit", out.startswith("ERROR: edit.py is for the patcher stages only") and "LIMIT = 10" in ops(), out)
    run(repo7, "patch-harness", "select_best.py")
    out = E(filepath="calc/ops.py", old_string="LIMIT = 10", new_string="LIMIT = 11")
    check("edit after the FINAL lock -> FINAL_LOCKED", out.startswith("FINAL_LOCKED") and "LIMIT = 10" in ops(), out)

    # Step 1 run 4 (2026-11-27, user): read_symbol answers every lookup with code or exact choices
    repo8 = make_repo()
    (repo8 / "calc" / "long.py").write_text(
        "def combine(items, chunk=2):\n    total = 0\n    for jslice in range(0, len(items), chunk):\n"
        "        part = items[jslice:jslice + chunk]\n        if len(part) > 1:\n            total += sum(part)\n"
        "    return total\n")
    (repo8 / "calc" / "more.py").write_text("def scale(values):\n    return values\n")
    subprocess.run(["git", "add", "-A"], cwd=repo8)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "long"], cwd=repo8)
    R = lambda **kw: run(repo8, "code-nav", "nav.py", **kw)
    run(repo8, "patch-harness", "enter_locator_a.py")
    R(mode="search", query=issue)
    out = R(mode="write_packet", sites="def safe_div in calc/ops.py")
    check("write_packet takes 'def Name in path' and stores path::Name", out.startswith(
        "PACKET WRITTEN (Target A): calc/ops.py::safe_div"), out)
    run(repo8, "patch-harness", "enter_locator_b.py")
    out = R(mode="write_packet", sites="calc.fmt.ratio_text")
    check("write_packet takes a dotted module name", out.startswith("PACKET WRITTEN (Target B): calc/fmt.py::ratio_text"), out)
    run(repo8, "patch-harness", "enter_patcher_1.py")
    out = R(mode="read_symbol", symbol="calc/long.py:jslice")
    check("row 1: a local name -> its places with the enclosing function", out.startswith(
        "'jslice' is not a function or class in calc/long.py; it appears on lines 3, 4") and
        "inside calc/long.py::combine [1:7]" in out and "L4:         part = items[jslice:jslice + chunk]" in out, out)
    out = R(mode="read_symbol", symbol="calc/long.py:if len(part) > 1")
    check("row 1: code text -> its place", "appears on line 5" in out and "L5:" in out, out)
    out = R(mode="read_symbol", symbol="calc/long.py:dim")
    check("row 1: absent word -> plain NOT FOUND and the outline", out.startswith(
        "NOT FOUND: 'dim' does not appear in calc/long.py") and "calc/long.py::combine [1:7]" in out, out)
    out = R(mode="read_symbol", symbol="calc/ops.py:def")
    check("a lone keyword after the path -> the outline", out.startswith("calc/ops.py is a file (22 lines)"), out)
    out = R(mode="read_symbol", symbol="calc/ops.py")
    check("row 2: file only -> outline with copyable sites and a range example", "calc/ops.py::safe_div [6:8]" in out and
          "calc/ops.py::Meter.to_km [21:22]" in out and "For example: symbol calc/ops.py::safe_div, or calc/ops.py:6:8" in out, out)
    out = R(mode="read_symbol", symbol="ratio_text")
    check("row 3: bare name, one match -> its code", out.startswith("ratio_text is calc/fmt.py::ratio_text") and
          "def ratio_text" in out, out)
    out = R(mode="read_symbol", symbol="to_km")
    check("row 3: bare method name -> Class.method", out.startswith("to_km is calc/ops.py::Meter.to_km"), out)
    out = R(mode="read_symbol", symbol="Meter.to_km")
    check("row 3: Class.method without a file", out.startswith("Meter.to_km is calc/ops.py::Meter.to_km"), out)
    out = R(mode="read_symbol", symbol="scale")
    check("row 3: several matches -> the choices", out.startswith("SEVERAL: scale names 2") and
          "calc/more.py::scale" in out and "calc/ops.py::scale" in out, out)
    out = R(mode="read_symbol", symbol="LIMIT")
    check("row 3: a word, no function -> where it appears", out.startswith("LIMIT is not a function or class name") and
          "L3: LIMIT = 10" in out, out)
    out = R(mode="read_symbol", symbol="zzz_nothing")
    check("row 3: nothing at all -> NOT FOUND", out.startswith("NOT FOUND: zzz_nothing"), out)
    for sym in ("path::calc/ops.py::safe_div", "path:calc/ops.py:safe_div", "PATH: calc/ops.py::safe_div"):
        out = R(mode="read_symbol", symbol=sym)
        check(f"row 4: literal path prefix ({sym})", "calc/ops.py lines 6-8" in out, out)
    out = R(mode="read_symbol", symbol="path::ratio_text")
    check("row 4: path:: before a bare name", out.startswith("ratio_text is calc/fmt.py::ratio_text"), out)
    out = R()
    check("row 5: no args -> what to send, not 'No match'", out.startswith("NO USABLE ARGS") and
          "calc/ops.py::safe_div" in out and "No match" not in out, out)
    out = R(mode="read_symbol", symbol="calc.ops.safe_div")
    check("row 6: dotted module.name", "calc/ops.py lines 6-8" in out, out)
    out = R(mode="read_symbol", symbol="calc.ops.Meter.to_km")
    check("row 6: dotted module.Class.method", "calc/ops.py lines 21-22" in out, out)
    out = R(mode="read_symbol", symbol="calc.ops")
    check("row 6: dotted module alone -> outline", out.startswith("calc/ops.py is a file"), out)
    out = R(mode="read_symbol", symbol="safe_div in calc/ops.py")
    check("row 7: 'Name in path.py'", "calc/ops.py lines 6-8" in out, out)
    out = R(mode="read_symbol", symbol="def to_km in calc/ops.py")
    check("row 7: 'def Name in path.py'", "calc/ops.py lines 21-22" in out, out)
    out = R(mode="read_symbol", symbol="100:110")
    check("row 8: a line range without a file -> ask for it, Target A's file as the example",
          out.startswith("NOT FOUND: the line range 100:110 needs its file") and "calc/ops.py:100:110" in out, out)
    out = R(start="100:110")
    check("row 8: the range sent as start", out.startswith("NOT FOUND: the line range 100:110 needs its file"), out)
    out = R(symbol="calc/ops.py", start="6", end="8")
    check("row 8: start and end with a file -> those lines", "calc/ops.py lines 6-8" in out, out)
    out = R(mode="read_symbol", symbol="calc/ops.py:def safe_div")
    check("row 9: def keyword after the path", "calc/ops.py lines 6-8" in out, out)
    out = R(mode="read_symbol", symbol="def ratio_text")
    check("row 9: def keyword, no file", out.startswith("ratio_text is calc/fmt.py::ratio_text"), out)
    d8, _ = state(repo8)
    repo9 = make_repo()  # write_packet: bare names stay reading-only; the rewritten forms are accepted
    run(repo9, "patch-harness", "enter_locator_a.py")
    out = run(repo9, "code-nav", "nav.py", mode="write_packet", sites="safe_div")
    _, st9 = state(repo9)
    check("write_packet with a bare name -> still NOT FOUND, no packet", out.startswith("NOT FOUND") and
          not st9["targets"].get("a"), out)
    out = run(repo9, "code-nav", "nav.py", mode="write_packet", sites="path::calc/ops.py::def safe_div")
    check("write_packet with path:: and def -> path::Name", out.startswith("PACKET WRITTEN (Target A): calc/ops.py::safe_div"), out)
    d9, _ = state(repo9)
    for p in (repo.parent, repo2.parent, repo3.parent, repo4.parent, repo5.parent, repo6.parent, repo7.parent, repo8.parent,
              repo9.parent, d, d2, d3, d4, d5, d6, d7, d8, d9):
        shutil.rmtree(p, ignore_errors=True)
    test_probe()
    print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


def test_probe():
    """Step 3a (bundle-testprobe): locator_a writes issue_test.py with write_file, save_test.py moves it out of the
    project, and (probe_gold.json present) probe_check.py runs it on the original code and with the official fix."""
    tp = HERE / "bundle-testprobe"
    sys.path.insert(0, str(HERE / "src"))
    import probe_check
    # 1. order and refusals: packet first, then a missing file, then a syntax error (second try: gives up)
    r1 = make_repo()
    run(r1, "patch-harness", "enter_locator_a.py", bundle=tp)
    out = run(r1, "code-nav", "nav.py", bundle=tp, mode="write_packet", sites="calc/ops.py::safe_div")
    _, st = state(r1)
    check("probe: write_packet asks for the test next and keeps locator_a open",
          "next: write the test file issue_test.py" in out and not st["stage_done"], out)
    out = run(r1, "patch-harness", "save_test.py", bundle=tp)
    check("probe: save_test without the file -> TEST NOT SAVED, try again", out.startswith("TEST NOT SAVED: there is no file")
          and "call save_test.py again" in out, out)
    (r1 / "issue_test.py").write_text("def test_x(:\n    pass\n")
    out = run(r1, "patch-harness", "save_test.py", bundle=tp)
    d1, st = state(r1)
    check("probe: syntax error on the 2nd try -> gives up, locator_a ends", out.startswith("TEST NOT SAVED: issue_test.py line 1")
          and "No more tries — output DONE" in out and st["stage_done"] and st.get("test_gave_up"), out)
    # 2. a saved test: moved out of the project (from tests/), an overwritten source file restored; the probe check
    gold = ("diff --git a/calc/ops.py b/calc/ops.py\n--- a/calc/ops.py\n+++ b/calc/ops.py\n@@ -5,4 +5,6 @@ LIMIT = 10\n \n"
            " def safe_div(a, b):\n     \"\"\"Divide a by b; return None when b is zero.\"\"\"\n+    if b == 0:\n+        return None\n"
            "     return a / b\n")
    r2 = make_repo()
    tp2 = Path(tempfile.mkdtemp()) / "bundle-testprobe"
    shutil.copytree(tp, tp2)
    fp = probe_check.fingerprint(str(r2), ["calc/ops.py"])
    (tp2 / "skills/patch-harness/scripts/probe_gold.json").write_text(json.dumps([
        {"id": "decoy-1", "files": ["calc/ops.py"], "fp": "0" * 40, "patch": "x"},
        {"id": "calc-1", "files": ["calc/ops.py"], "fp": fp, "patch": gold}]))
    run(r2, "patch-harness", "enter_locator_a.py", bundle=tp2)
    run(r2, "code-nav", "nav.py", bundle=tp2, mode="write_packet", sites="calc/ops.py::safe_div")
    orig = (r2 / "calc/ops.py").read_text()
    (r2 / "calc/ops.py").write_text("# overwritten by write_file\n")
    (r2 / "tests" / "issue_test.py").write_text(
        "from calc.ops import safe_div\n\n\ndef test_zero():\n    assert safe_div(1, 0) is None\n\n\n"
        "def test_picky():\n    assert safe_div(1, 0) == 'none'\n\n\ndef test_guard():\n    assert safe_div(4, 2) == 2\n")
    out = run(r2, "patch-harness", "save_test.py", bundle=tp2)
    d2, st = state(r2)
    check("probe: TEST SAVED from tests/issue_test.py -> output DONE, locator_a ends",
          out.startswith("TEST SAVED: 3 test function(s) (test_zero, test_picky, test_guard) — output DONE") and st["stage_done"], out)
    check("probe: the test left the project, the overwritten file is restored, nothing untracked is left",
          (d2 / "issue_tests.py").exists() and not (r2 / "tests" / "issue_test.py").exists()
          and (r2 / "calc/ops.py").read_text() == orig and
          subprocess.run(["git", "status", "--porcelain"], cwd=r2, capture_output=True, text=True).stdout.strip() == "", out)
    tc = json.loads((d2 / "test_check.json").read_text()) if (d2 / "test_check.json").exists() else {}
    o = {k.split("::")[-1]: v["outcome"] for k, v in (tc.get("original") or {}).get("tests", {}).items()}
    f = {k.split("::")[-1]: v["outcome"] for k, v in (tc.get("official_fix") or {}).get("tests", {}).items()}
    check("probe check: matched the task by fingerprint and applied the official fix",
          tc.get("id") == "calc-1" and tc.get("official_fix_applied"), json.dumps(tc)[:400])
    check("probe check: original code fails zero and picky, passes guard",
          o == {"test_zero": "failed", "test_picky": "failed", "test_guard": "passed"}, json.dumps(o))
    check("probe check: with the official fix zero and guard pass, picky still fails",
          f == {"test_zero": "passed", "test_picky": "failed", "test_guard": "passed"}, json.dumps(f))
    check("probe check: the original code is back afterwards", (r2 / "calc/ops.py").read_text() == orig)
    check("probe check: nothing about the check is printed to the model", "official" not in out and "passed" not in out, out)
    out = run(r2, "patch-harness", "save_test.py", bundle=tp2)
    check("probe: after STAGE done, save_test -> STAGE_COMPLETE", out.startswith("STAGE_COMPLETE"), out)
    # 3. the pipeline bundle is unchanged: write_packet still ends locator_a
    r3 = make_repo()
    run(r3, "patch-harness", "enter_locator_a.py")
    out = run(r3, "code-nav", "nav.py", mode="write_packet", sites="calc/ops.py::safe_div")
    d3, st = state(r3)
    check("pipeline bundle: write_packet still says output DONE and ends locator_a", out.endswith("— output DONE") and st["stage_done"], out)
    for p in (r1.parent, r2.parent, r3.parent, tp2.parent, d1, d2, d3):
        shutil.rmtree(p, ignore_errors=True)


if __name__ == "__main__":
    sys.exit(main())
