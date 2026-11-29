#!/usr/bin/env python3
"""Model-free test of the E024 skills, run the way ADK runs them (scripts materialized in a temp dir, cwd there,
$PWD = the task repo, runpy). `.venv/bin/python -I experiments/E024-alt-pairs/test_skills.py` -> ALL OK."""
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


def git_diff(repo):
    return subprocess.run(["git", "diff"], cwd=repo, capture_output=True, text=True).stdout


def setback(d, seconds):
    b = json.loads((d / "baseline_state.json").read_text())
    b["task_start_ts"] = time.time() - seconds
    (d / "baseline_state.json").write_text(json.dumps(b))


def locate(repo, issue, sites="calc/ops.py::safe_div"):
    run(repo, "patch-harness", "enter_locator_a.py")
    run(repo, "code-nav", "nav.py", mode="search", query=issue)
    return run(repo, "code-nav", "nav.py", mode="write_packet", sites=sites)


FIX_IF = ("    return a / b\n", "    if b == 0:\n        return None\n    return a / b\n")


def main():
    names = {p.name for p in (BUNDLE / "skills" / "patch-harness" / "scripts").iterdir()}
    check("no locator_b stage, no choose scripts", not any(n.startswith(("choose_", "enter_locator_b")) for n in names)
          and not (BUNDLE / "sub_agents" / "locator_b.yaml").exists(), str(sorted(names)))
    e23 = HERE.parent / "E023-alternative" / "bundle"
    same = [f for f in ("prompts/locator_a.md", "sub_agents/locator_a.yaml", "configs/greedy.yaml",
                        "skills/code-nav/SKILL.md") if (e23 / f).read_bytes() == (BUNDLE / f).read_bytes()]
    check("locator_a untouched (prompt, config and code-nav skill text as in E023)", len(same) == 4, str(same))

    # flow 1 (user spec 2026-11-29): the pair views, fresh tries, the consensus lock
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

    out = run(repo, "patch-harness", "enter_patcher_1.py")
    check("patcher_1: the full packet (target code and tests)", "(pair 1)" in out and "TARGET calc/ops.py::safe_div" in out
          and "Tests run for every candidate: tests/test_ops.py" in out and "REPAIR" not in out and "FRESH" not in out, out)
    edit(repo, "calc/ops.py", *FIX_IF)
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("eval_candidate records cand_1 with tests run", out.startswith("RECORDED cand_1") and "tests 2/2" in out
          and "CONSENSUS" not in out, out)
    check("workspace holds the best candidate after recording", "if b == 0:" in git_diff(repo), "not applied")

    out = run(repo, "patch-harness", "enter_patcher_2.py")
    check("patcher_2, cand_1 passed: FRESH TRY with the file path, imports and tests, no TARGET block",
          "FRESH TRY: candidate 1 passed its tests" in out and "TARGET " not in out and "### calc/ops.py (lines 1-35)" in out
          and "pytest -q tests/test_ops.py" in out and "Target A file: calc/ops.py" in out, out)
    edit(repo, "calc/fmt.py", "    r = safe_div(a, b)\n", "    r = safe_div(a, b\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("syntax error -> FIX, edits undone", out.startswith("FIX:") and "SyntaxError" in out and git_diff(repo) == "", out)
    edit(repo, "calc/ops.py", "    return a / b\n", "    return None if not b else a / b\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("cand_2 recorded after the fix (a different change)", out.startswith("RECORDED cand_2") and "tests 2/2" in out, out)
    c2 = json.loads((d / "pool" / "cand_2.json").read_text())
    check("cand_2 logs its pair, mode and view", (c2["pair"], c2["mode"], c2["view"], c2["repair_of"]) ==
          (1, "fresh", "outline", None) and c2["norm_diff"], json.dumps(c2)[:400])

    out = run(repo, "patch-harness", "enter_patcher_3.py")
    check("patcher_3: only the Target A file path (no code, no tests)", "(pair 2)" in out and
          "Target A file: calc/ops.py" in out and "TARGET " not in out and "lines 1-35" not in out and "test_ops" not in out
          and "return a / b" not in out and "REPAIR" not in out and "FRESH" not in out, out)
    edit(repo, "calc/ops.py", *FIX_IF)
    out = run(repo, "patch-harness", "eval_candidate.py")
    check("cand_3 = cand_1: 2 agree, no consensus yet", out.startswith("RECORDED cand_3") and "CONSENSUS" not in out
          and not (d / "FINAL").exists(), out)
    out = run(repo, "patch-harness", "enter_patcher_4.py")
    check("patcher_4, cand_3 passed: FRESH TRY from the file path only", "FRESH TRY: candidate 3 passed its tests" in out
          and "Target A file: calc/ops.py" in out and "TARGET " not in out and "test_ops" not in out, out)
    edit(repo, "calc/ops.py", "    return a / b\n", "    if b == 0:\n        return  None\n\n    return a / b\n")
    out = run(repo, "patch-harness", "eval_candidate.py")
    fin = json.loads((d / "FINAL").read_text()) if (d / "FINAL").exists() else {}
    check("3 all-passing candidates, same normalized diff (spacing differs) -> CONSENSUS lock on cand_1 (smallest, earliest)",
          out.startswith("RECORDED cand_4") and "CONSENSUS: 3 candidates" in out and fin.get("how") == "consensus"
          and fin.get("winner") == 1 and fin.get("group_size") == 3, out + json.dumps(fin))
    check("workspace holds the consensus winner", "+        return None\n" in git_diff(repo) and
          "return  None" not in git_diff(repo), git_diff(repo))
    out = run(repo, "patch-harness", "enter_patcher_5.py")
    check("after the lock: patcher_5 -> FINAL_LOCKED", out.startswith("FINAL_LOCKED"), out)
    out = run(repo, "patch-harness", "enter_patcher_6.py")
    check("after the lock: patcher_6 -> FINAL_LOCKED", out.startswith("FINAL_LOCKED"), out)
    out = run(repo, "patch-harness", "enter_finalizer.py")
    check("after the lock: the finalizer is told to submit", out.startswith("FINAL_LOCKED") and "call submit_patch" in out, out)
    out = run(repo, "patch-harness", "select_best.py")
    check("select_best after the lock keeps it", out.startswith("FINAL_LOCKED") and "call submit_patch" in out
          and json.loads((d / "FINAL").read_text())["winner"] == 1, out)

    # flow 2: repairs, patcher_6 without cand_5, time gates, the ranking
    repo2 = make_repo()
    locate(repo2, issue)
    d2, _ = state(repo2)
    run(repo2, "patch-harness", "enter_patcher_1.py")
    edit(repo2, "calc/ops.py", "    return a / b\n", "    return a // b + 1\n")
    out = run(repo2, "patch-harness", "eval_candidate.py")
    check("cand_1 fails a test (1/2)", out.startswith("RECORDED cand_1") and "tests 1/2" in out, out)
    out = run(repo2, "patch-harness", "enter_patcher_2.py")
    check("patcher_2, cand_1 failed: REPAIR with cand_1's diff and failures, and the full packet",
          "REPAIR: candidate 1 failed" in out and "a // b + 1" in out and "TARGET calc/ops.py::safe_div" in out
          and "FRESH" not in out, out)
    edit(repo2, "calc/ops.py", "    return a / b\n", "    if b == 0:\n        return None\n    else:\n        return a / b\n")
    out = run(repo2, "patch-harness", "eval_candidate.py")
    check("cand_2 (the repair) passes", out.startswith("RECORDED cand_2") and "tests 2/2" in out, out)
    c = json.loads((d2 / "pool" / "cand_2.json").read_text())
    check("cand_2 logs mode repair of cand_1, full view", (c["mode"], c["repair_of"], c["view"]) == ("repair", 1, "full"),
          json.dumps(c)[:300])
    run(repo2, "patch-harness", "enter_patcher_3.py")
    edit(repo2, "calc/ops.py", "LIMIT = 10", "LIMIT = 1 / 0")
    out = run(repo2, "patch-harness", "eval_candidate.py")
    check("cand_3 breaks the import (0 passed)", out.startswith("RECORDED cand_3") and "tests 0/" in out, out)
    out = run(repo2, "patch-harness", "enter_patcher_4.py")
    check("patcher_4, cand_3 failed: REPAIR with cand_3's diff, file path only", "REPAIR: candidate 3 failed" in out
          and "LIMIT = 1 / 0" in out and "Target A file: calc/ops.py" in out and "TARGET " not in out, out)
    edit(repo2, "calc/ops.py", "    return a / b\n", "    return a / b if b else None\n")
    out = run(repo2, "patch-harness", "eval_candidate.py")
    check("cand_4 passes (a smaller diff than cand_2)", out.startswith("RECORDED cand_4") and "tests 2/2" in out, out)
    _, st2 = state(repo2)  # an edit without its enter script: discarded
    st2.update(armed_stage=None, stage_done=False, active_stage="patcher_5")
    (d2 / "stage_state.json").write_text(json.dumps(st2))
    edit(repo2, "calc/ops.py", "LIMIT = 10", "LIMIT = 11")
    out = run(repo2, "patch-harness", "eval_candidate.py")
    dd = git_diff(repo2)
    check("unarmed edit -> ERROR, edit dropped, best candidate kept", out.startswith("ERROR: Call enter_patcher_5.py first")
          and "LIMIT = 11" not in dd and "a / b if b else None" in dd, out + dd)
    setback(d2, 216)
    out = run(repo2, "patch-harness", "enter_patcher_5.py")
    check("patcher_5 time-gated at 216 s (gate 215): cand_5 never recorded", out.startswith("TIME_GATE_SKIP"), out)
    out = run(repo2, "patch-harness", "enter_patcher_6.py")
    check("patcher_6 still runs at 216 s (gate 230); no cand_5 -> REPAIR of the failing candidate closest to passing "
          "(cand_1 1/2, not cand_3 0/1), with the file and test paths", "REPAIR: candidate 1 failed" in out and
          "Existing test files: tests/test_ops.py" in out and "Target A file: calc/ops.py" in out and "TARGET " not in out, out)
    out = run(repo2, "patch-harness", "eval_candidate.py")
    check("eval with no edits -> FIX empty diff", out.startswith("FIX: empty diff"), out)
    out = run(repo2, "patch-harness", "enter_finalizer.py")
    check("finalizer lists 4 candidates", "Candidates recorded: 4" in out, out)
    out = run(repo2, "patch-harness", "select_best.py")
    fin = json.loads((d2 / "FINAL").read_text())
    check("select_best: all tests passed, then the smallest diff -> cand_4; no TIE options", out.startswith("APPLIED cand_4")
          and "TIE" not in out and fin.get("how") == "ranked" and fin.get("winner") == 4, out)
    check("workspace holds the winner", "a / b if b else None" in git_diff(repo2), git_diff(repo2))
    out = run(repo2, "patch-harness", "enter_locator_a.py")  # a harness nudge restarts the pipeline
    check("restart: enter_locator_a -> FINAL_LOCKED", out.startswith("FINAL_LOCKED"), out)
    out = run(repo2, "patch-harness", "enter_patcher_1.py")
    check("restart: patcher_1 -> FINAL_LOCKED, no reset", out.startswith("FINAL_LOCKED") and
          "a / b if b else None" in git_diff(repo2), out)
    out = run(repo2, "patch-harness", "enter_finalizer.py")
    check("restart: finalizer told to submit", "call submit_patch" in out, out)
    _, st2 = state(repo2)
    check("events logged with per-stage times, mode and view",
          any(e["kind"] == "time_gate_skip" and e.get("stage") == "patcher_5" for e in st2["events"]) and
          any(e["kind"] == "enter" and e.get("stage") == "patcher_6" and e.get("mode") == "repair" and e.get("repair_of") == 1
              and e.get("view") == "path_tests" for e in st2["events"]) and st2["skill_calls"] > 15,
          json.dumps(st2["events"][-12:])[:600])

    # the ranking, repair choice, normalized diff and outline rules on their own
    sys.dont_write_bytecode = True  # no __pycache__/*.pyc in the bundle (the scorer rejects .pyc)
    sys.path.insert(0, str(BUNDLE / "skills" / "patch-harness" / "scripts"))
    import alt_state as A
    def mk(k, p, t, lines=2, nd="x", syn=True, clean=True, to=False):
        return {"k": k, "existing_pytest_passed": p, "existing_pytest_total": t, "diff_lines": lines, "norm_diff": nd,
                "syntax_ok": syn, "clean_files_ok": clean, "tests_timed_out": to}
    check("all passed / failed: 0 tests run is neither; a timeout or a syntax error is not a pass",
          A.all_passed(mk(1, 3, 3)) and not A.all_passed(mk(1, 0, 0)) and not A.failed(mk(1, 0, 0)) and
          A.failed(mk(1, 2, 3)) and A.failed(mk(1, 0, 0, syn=False)) and not A.all_passed(mk(1, 3, 3, to=True)), "")
    r = A.ranking([mk(1, 30, 33, lines=1, nd="a"), mk(2, 5, 5, lines=9, nd="b")])
    check("ranking: all tests passed beats more tests passed (no 'ran furthest')", r[0][0]["k"] == 2, str(r))
    r = A.ranking([mk(1, 5, 5, lines=1, nd="a"), mk(2, 5, 5, lines=4, nd="b"), mk(3, 5, 5, lines=6, nd="b")])
    check("ranking: the larger same-change group beats a smaller diff", r[0][0]["k"] == 2 and r[0][1] == 2, str(r))
    r = A.ranking([mk(3, 5, 5, lines=2, nd="a"), mk(1, 5, 5, lines=2, nd="b"), mk(2, 5, 5, lines=1, nd="c")])
    check("ranking: then the smallest diff, then the earliest", [x["k"] for x, _ in r] == [2, 1, 3], str(r))
    r = A.ranking([mk(1, 5, 5, syn=False), mk(2, 0, 1, nd="b"), mk(3, 2, 2, clean=False, nd="c")])
    check("ranking: valid candidates only (syntax ok, no test files)", [x["k"] for x, _ in r] == [2], str(r))
    base = [mk(1, 1, 2, nd="a"), mk(3, 0, 1, nd="c")]
    check("patcher_6 repairs cand_5 when it failed (even if another is closer to passing)",
          A.repair_target("patcher_6", base + [mk(5, 0, 3, nd="e")]) == 5, "")
    check("patcher_6: cand_5 passed -> fresh try", A.repair_target("patcher_6", base + [mk(5, 3, 3, nd="e")]) is None, "")
    check("patcher_6: no cand_5 -> the failing candidate with the highest share passed",
          A.repair_target("patcher_6", base) == 1, "")
    check("patcher_2/4 repair only their own pair's candidate (missing or 0 tests -> fresh try)",
          A.repair_target("patcher_2", [mk(3, 0, 1)]) is None and A.repair_target("patcher_4", [mk(3, 0, 1)]) == 3 and
          A.repair_target("patcher_4", [mk(3, 0, 0)]) is None and A.repair_target("patcher_3", base) is None, "")
    d1 = "--- a/calc/ops.py\n+++ b/calc/ops.py\n@@ -8,1 +8,3 @@\n+    if b == 0:\n+        return None\n     return a / b\n"
    d1b = "--- a/calc/ops.py\n+++ b/calc/ops.py\n@@ -9,1 +9,4 @@\n+    if b  ==  0:\n+        return None\n+\n     return a / b\n"
    check("normalized diff: the same change with other spacing and line numbers -> same; other code -> different",
          A.norm_diff(d1) == A.norm_diff(d1b) and A.norm_diff(d1) != A.norm_diff(d1.replace("return None", "return 0")), "")
    pk = ("### calc/ops.py (lines 1-35)\nimport math\n\n### class skeleton calc/ops.py::Meter\nclass Meter:\n    unit = 'm'\n\n"
          "### TARGET calc/ops.py::Meter.to_km (lines 21-22)\nL21:     def to_km(self):\nL22:         return self.n / 1000\n\n"
          "### Tests that eval_candidate.py will run\npytest -q tests/test_ops.py")
    o = A.packet_outline(pk)
    check("outline view: imports, class outline and tests kept, the TARGET block dropped", "### calc/ops.py (lines 1-35)" in o
          and "### class skeleton calc/ops.py::Meter" in o and "pytest -q tests/test_ops.py" in o and "TARGET" not in o
          and "L22:" not in o, o)
    repoc = make_repo()  # the consensus rule on a written pool
    run(repoc, "patch-harness", "enter_locator_a.py")
    dc, _ = state(repoc)
    (dc / "pool").mkdir(exist_ok=True)
    pwd0 = os.environ.get("PWD")
    os.environ["PWD"] = str(repoc)
    def put(k, p, t):
        (dc / "pool" / f"cand_{k}.diff").write_text(d1)
        (dc / "pool" / f"cand_{k}.json").write_text(json.dumps(mk(k, p, t, nd=A.norm_diff(d1))))
    for k in (1, 2, 3):
        put(k, 1, 2)
    check("3 identical failing candidates: no consensus", A.consensus() is None, "")
    for k in (4, 5):
        put(k, 2, 2)
    check("2 identical passing candidates: no consensus", A.consensus() is None, "")
    put(6, 2, 2)
    cw = A.consensus()
    check("3 identical passing candidates: consensus on the earliest passing one", cw is not None and cw[0]["k"] == 4
          and cw[1] == 3, str(cw and (cw[0]["k"], cw[1])))
    os.environ["PWD"] = pwd0 or ""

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
    out = run(repo3, "patch-harness", "enter_patcher_1.py")
    check("patcher gets the packet written without mode keys", "TARGET calc/ops.py::safe_div" in out, out)
    out = run(repo3, "patch-harness", "nav.py", symbol="calc/fmt.py::ratio_text")
    check("nav.py under skill_name patch-harness", "def ratio_text" in out, out)
    out = run(repo3, "code-nav", "nav.py", sites="calc/fmt.py::ratio_text")
    check("sites outside a locator -> read, no packet", "def ratio_text" in out and "PACKET" not in out, out)
    out = run(repo3, "code-nav", "nav.py", mode="write_packet", sites="calc/fmt.py::ratio_text")
    check("write_packet from a patcher -> refused", out.startswith("ERROR: write_packet is for locator_a only"), out)
    d3, _ = state(repo3)

    # Step 1 run 2 fixes (2026-11-26), with a two-file Target A
    repo4 = make_repo()
    (repo4 / "tests" / "test_fmt.py").write_text("from calc.fmt import ratio_text\n\n\ndef test_ratio():\n"
                                                 "    assert ratio_text(4, 2) == '2.00'\n")
    subprocess.run(["git", "add", "-A"], cwd=repo4)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "fmt test"], cwd=repo4)
    locate(repo4, issue, sites="calc/ops.py::safe_div,calc/fmt.py::ratio_text")
    d4, st4 = state(repo4)
    ta = st4["targets"]["a"]["tests"]
    out = run(repo4, "patch-harness", "enter_patcher_1.py")
    check("patcher sees the shared test list (both files' tests)", "Tests run for every candidate" in out and
          "tests/test_fmt.py" in out and "tests/test_ops.py" in out, out)
    edit(repo4, "calc/ops.py", *FIX_IF)
    run(repo4, "patch-harness", "eval_candidate.py")
    c1 = json.loads((d4 / "pool" / "cand_1.json").read_text())
    check("candidate runs both files' tests", "tests/test_fmt.py" in (c1["test_cmd"] or "") and
          "tests/test_ops.py" in (c1["test_cmd"] or "") and c1["existing_pytest_total"] == 3, json.dumps(c1)[:300] +
          f" A={ta}")
    run(repo4, "patch-harness", "enter_patcher_2.py")
    edit(repo4, "calc/fmt.py", "    r = safe_div(a, b)\n", "    r = safe_div(a, b) if b else None\n")
    run(repo4, "patch-harness", "eval_candidate.py")
    c2 = json.loads((d4 / "pool" / "cand_2.json").read_text())
    check("both candidates ran the same tests", c1["test_set"] == c2["test_set"] and c1["test_cmd"] == c2["test_cmd"],
          f"{c1['test_cmd']} | {c2['test_cmd']}")
    import eval_candidate as EC
    r = EC.run_tests(str(repo4), ["tests/test_ops.py -k nomatch_xyz", "tests/test_fmt.py"], 20)
    check("-k applies to its own file only; no match -> whole file", r["passed"] == 3 and r["total"] == 3, json.dumps(r)[:300])
    r = EC.run_tests(str(repo4), ["tests/test_ops.py -k test_div", "tests/test_fmt.py"], 20)
    check("-k keeps its filter on its own file", r["total"] == 2, json.dumps(r)[:300])

    # the dspy-8053 case: a patcher runs past the tail and the finalizer never runs
    out = run(repo4, "patch-harness", "enter_patcher_3.py")
    check("two-file Target A: the file-path view names both files", "Target A files: calc/ops.py, calc/fmt.py" in out, out)
    edit(repo4, "calc/ops.py", "LIMIT = 10", "LIMIT = 12")  # a half-done edit
    setback(d4, 256)  # past TAIL (255 s at scale 1)
    out = run(repo4, "code-nav", "nav.py", mode="read_symbol", symbol="calc/ops.py::safe_div")
    dd = git_diff(repo4)
    check("past the tail: TIME_UP and the best candidate is in the workspace", out.startswith("TIME_UP") and
          "LIMIT = 12" not in dd and ("if b == 0:" in dd or "if b else None" in dd), out + dd)
    out = run(repo4, "patch-harness", "eval_candidate.py")
    check("eval after TIME_UP -> STAGE_COMPLETE, nothing recorded", out.startswith("STAGE_COMPLETE") and
          not (d4 / "pool" / "cand_3.json").exists(), out)
    out = run(repo4, "patch-harness", "enter_patcher_4.py")
    check("next patcher is gated and the best stays applied", out.startswith("TIME_GATE_SKIP") and ("if b == 0:" in
          git_diff(repo4) or "if b else None" in git_diff(repo4)), out)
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
    dd = git_diff(repo4)
    check("a tested candidate still outranks the untested one", "a / b if b else None" not in dd, dd)
    # Step 1 run 3 fix (2026-11-27): write_packet with a bare file path (sqlglot-4563, 3 times)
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
    repo10 = make_repo()
    run(repo10, "patch-harness", "enter_locator_a.py")
    out = run(repo10, "code-nav", "nav.py", mode="write_packet", sites="calc.fmt.ratio_text")
    check("write_packet takes a dotted module name", out.startswith("PACKET WRITTEN (Target A): calc/fmt.py::ratio_text"), out)
    d10, _ = state(repo10)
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
              repo9.parent, repo10.parent, repoc.parent, d, d2, d3, d4, d5, d6, d7, d8, d9, d10, dc):
        shutil.rmtree(p, ignore_errors=True)
    print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


if __name__ == "__main__":
    sys.exit(main())
