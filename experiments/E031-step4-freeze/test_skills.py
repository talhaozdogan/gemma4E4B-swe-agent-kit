#!/usr/bin/env python3
"""E031 (user 2026-11-30, Step 4 freeze): E030's tests with the gate outputs renamed (SUBMIT -> FINISHED_EARLY, the
gates have no submit_patch), E030's bundle as the reference, and e031_checks (the two changes and nothing else, no gate
output names submit_patch, the finalizer still submits). `.venv/bin/python -I experiments/E031-step4-freeze/test_skills.py`.

Model-free test of the E030 runner scripts (E029's plus the crash flag, the crashed rule in select_best and the
ALREADY_RAN guard) and of the E030 bundle (runs nested in the gates, output 6,144), run the way ADK runs them (scripts
materialized in a temp dir, cwd there, $PWD = the task repo, runpy, the harness's .adk_exec_ wrapper in the repo while
a script runs). Real pytest writes the last-failed cache. E029's tests are kept; test G's repeated-gate case follows
E030's rule. `.venv/bin/python -I experiments/E030-x3-nested/test_skills.py` -> ALL OK."""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
BUNDLE = HERE / "bundle"
E019 = HERE.parents[1] / "experiments" / "E019-verify-tests" / "bundle"
FAILED = []


def check(name, cond, detail=""):
    print(("ok   " if cond else "FAIL ") + name + ("" if cond else f"  <- {str(detail)[:500]}"))
    if not cond:
        FAILED.append(name)


def run(repo, skill, script, bundle=BUNDLE, env_extra=None, **args):
    """One run_skill_script call, as ADK's wrapper does it (args dict -> --key value)."""
    td = tempfile.mkdtemp()
    shutil.copytree(bundle / "skills" / skill / "scripts", Path(td) / "scripts")
    argv = [f"scripts/{script}"] + [x for k, v in args.items() for x in (f"--{k}", str(v))]
    code = (f"import os, runpy, sys\nos.chdir({td!r})\nsys.argv = {argv!r}\n"
            f"runpy.run_path({argv[0]!r}, run_name='__main__')\n")
    env = dict(os.environ, PWD=str(repo), **(env_extra or {}))
    wrapper = repo / ".adk_exec_0123abcd.py"
    wrapper.write_text(f"_files = {{}}\ndef _materialize_and_run():\n    sys_argv = {argv!r}\n")
    r = subprocess.run([sys.executable, "-c", code], cwd=repo, env=env, capture_output=True, text=True, timeout=120)
    wrapper.unlink()
    shutil.rmtree(td, ignore_errors=True)
    return (r.stdout + r.stderr).strip()


def make_repo(gitignore=True):
    """A task repo as the harness leaves it: everything committed as 'baseline' and tagged _swegemma_baseline."""
    repo = Path(tempfile.mkdtemp()) / "proj"
    (repo / "calc").mkdir(parents=True)
    (repo / "tests").mkdir()
    (repo / "calc" / "__init__.py").write_text("")
    (repo / "calc" / "ops.py").write_text(
        "LIMIT = 10\n\n\ndef safe_div(a, b):\n    \"\"\"Divide a by b; return None when b is zero.\"\"\"\n"
        "    return a / b\n\n\ndef scale(values, factor):\n    return [v * factor for v in values]\n")
    (repo / "tests" / "test_ops.py").write_text(
        "from calc.ops import safe_div, scale\n\n\ndef test_div():\n    assert safe_div(4, 2) == 2\n\n\n"
        "def test_zero():\n    assert safe_div(1, 0) is None\n\n\ndef test_scale():\n    assert scale([1, 2], 3) == [3, 6]\n")
    (repo / "README.md").write_text("calc\n")
    if gitignore:
        (repo / ".gitignore").write_text(".pytest_cache/\n__pycache__/\n")
    g = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True)
    g("init", "-q")
    g("add", "-A")
    g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "baseline", "--allow-empty")
    g("tag", "-f", "_swegemma_baseline")
    return repo


def sdir(repo):
    return Path(tempfile.gettempdir()) / ("x3_" + hashlib.sha1(os.path.realpath(repo).encode()).hexdigest()[:12])


def cand(repo, k):
    return json.loads((sdir(repo) / f"cand_{k}.json").read_text())


def final(repo):
    return json.loads((sdir(repo) / "FINAL").read_text())


def stj(repo):
    return json.loads((sdir(repo) / "state.json").read_text())


def edit(repo, rel, old, new):
    p = repo / rel
    s = p.read_text()
    assert old in s, (rel, old)
    p.write_text(s.replace(old, new, 1))


def diff(repo):
    subprocess.run(["git", "add", "-N", "."], cwd=repo, capture_output=True)
    d = subprocess.run(["git", "diff", "_swegemma_baseline"], cwd=repo, capture_output=True, text=True).stdout
    subprocess.run(["git", "reset", "-q"], cwd=repo, capture_output=True)
    return d


def pytest(repo, *targets):
    return subprocess.run([sys.executable, "-m", "pytest", "-q", *targets], cwd=repo, capture_output=True, text=True,
                          env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))


def setback(repo, seconds):
    p = sdir(repo) / "baseline.json"
    b = json.loads(p.read_text())
    b["task_start_ts"] -= seconds
    p.write_text(json.dumps(b))


FIX_A = ("    return a / b\n", "    if b == 0:\n        return None\n    return a / b\n")
FIX_A_SPACED = ("    return a / b\n", "    if  b  ==  0:\n          return    None\n    return a / b\n")  # spacing only
FIX_B = ("    return a / b\n", "    return a / b if b else None\n")


GATE_OUTPUTS = []  # E031: every gate script output seen in these tests


def gate(repo, k, **kw):
    out = run(repo, "x3-runner", f"gate_{k}.py", **({"calls_remaining": 150, "elapsed_s": 5} | kw))
    GATE_OUTPUTS.append(out)
    return out


def main():
    # ------------------------------------------------------------ A: the full flow, filter + tiebreak
    repo = make_repo(gitignore=False)
    out = gate(repo, 1, calls_remaining=180, elapsed_s=4)
    check("gate_1 -> START run_1 with the state dir name", "START run_1" in out and sdir(repo).name in out, out)
    # E028: the harness's workspace layout, written into .git for the run
    lay = repo / ".git" / "x3_layout.txt"
    check("E028: START line tells the run to read the layout file (one line)",
          "cat /workspace/.git/x3_layout.txt" in out and len([l for l in out.splitlines() if l.startswith("START")]) == 1, out)
    txt = lay.read_text() if lay.exists() else ""
    check("E028: layout file has the harness's block: header, 3-level tree, tests/ pruned below the top",
          txt.startswith("## Workspace Layout\nThe repository is located at `/workspace`. Here is the directory tree (up to 3 levels):\n```\n")
          and "./calc/ops.py" in txt and "./tests\n" in txt and "./tests/test_ops.py" not in txt and ".git" not in txt.split("```")[1], txt)
    try:
        from swegemma.harness.agent_runner import build_workspace_tree_command as harness_tree
        ref = subprocess.run(harness_tree(workspace_dir=str(repo)), shell=True, capture_output=True, text=True).stdout.strip()
        check("E028: tree identical to the harness's own command (swegemma agent_runner)", txt.split("```\n")[1].rstrip("\n`").strip() == ref, (txt, ref))
    except ImportError as e:
        check("E028: swegemma importable for the tree comparison (run with .venv/bin/python)", False, e)
    check("E028: layout file is never part of the diff", "x3_layout" not in diff(repo))
    b = json.loads((sdir(repo) / "baseline.json").read_text())
    check("baseline: head, lead from get_status, no untracked files at the start", b["head"] and b["lead_s"] == 4
          and b["untracked"] == [], b)
    # run_1: fix A, a scratch file, a venv, a pytest run whose last result fails (test_zero fails before the fix? no:
    # after the fix test_zero passes; make it fail by running pytest before the fix and never again)
    r = pytest(repo, "tests/test_ops.py")
    check("real pytest wrote a last-failed cache (test_zero fails on the original code)",
          "1 failed" in r.stdout and (repo / ".pytest_cache" / "v" / "cache" / "lastfailed").exists(), r.stdout[-300:])
    edit(repo, "calc/ops.py", *FIX_A)
    (repo / "repro_tmp.py").write_text("print('scratch')\n")
    (repo / "venv" / "lib").mkdir(parents=True)
    (repo / "venv" / "pyvenv.cfg").write_text("home = /usr\n")
    (repo / "venv" / "lib" / "a.py").write_text("x = 1\n")
    o_new = run(repo, "check-patch", "check_patch.py")
    o_old = run(repo, "check-patch", "check_patch.py", bundle=E019)
    check("check_patch output identical to E019's", o_new == o_old, (o_new, o_old))
    ch = [json.loads(l) for l in (sdir(repo) / "checks_run_1.jsonl").read_text().splitlines()]
    check("check_patch logged its verdict under run_1", len(ch) == 1 and ch[0]["verdict"] in ("OK", "FIX"), ch)
    v1 = ch[-1]["verdict"]
    out = gate(repo, 2, calls_remaining=120)
    c1 = cand(repo, 1)
    check("gate_2 recorded cand_1: pytest failure seen, checker verdict fresh",
          c1["failed_tests"] and any("test_zero" in x for x in c1["last_failed"]) and c1["checker_last"] == v1
          and c1["checker_fresh"] and c1["nonempty"] and not c1["touched_tests"], c1)
    check("cand_1 holds the new scratch file but not the venv or the cache", "repro_tmp.py" in c1["files"] and
          not any(f.startswith(("venv/", ".pytest_cache")) for f in c1["files"]), c1["files"])
    check("reset: original code, scratch file and .pytest_cache gone, venv kept",
          "return a / b\n" in (repo / "calc/ops.py").read_text() and "if b == 0" not in (repo / "calc/ops.py").read_text()
          and not (repo / "repro_tmp.py").exists() and not (repo / ".pytest_cache").exists()
          and (repo / "venv" / "lib" / "a.py").exists(), diff(repo))
    check("gate_2 -> START run_2", "START run_2" in out, out)
    check("E028: layout file still there after the reset, START points to it, not in cand_1",
          (repo / ".git" / "x3_layout.txt").exists() and "x3_layout.txt" in out and
          "x3_layout" not in (sdir(repo) / "cand_1.diff").read_text(), out)
    # run_2: fix A with other spacing, a passing pytest run, checker OK
    edit(repo, "calc/ops.py", *FIX_A_SPACED)
    r = pytest(repo, "tests/test_ops.py")
    check("run_2's pytest passes (empty last-failed)", "3 passed" in r.stdout, r.stdout[-200:])
    run(repo, "check-patch", "check_patch.py")
    out = gate(repo, 3, calls_remaining=90)
    c2 = cand(repo, 2)
    check("cand_2: no failed tests, clean; not grouped with cand_1 (cand_1 also added repro_tmp.py)",
          not c2["failed_tests"] and c2["clean"] and c2["norm"] != c1["norm"], (c2, c1["norm"]))
    check("gate_3 -> START run_3 (early lock off by default)", "START run_3" in out, out)
    # run_3: fix B, checker OK, then one more edit after the check (stale verdict -> not clean)
    edit(repo, "calc/ops.py", *FIX_B)
    run(repo, "check-patch", "check_patch.py")
    edit(repo, "calc/ops.py", "LIMIT = 10\n", "LIMIT = 10  # limit\n")
    out = run(repo, "x3-runner", "select_best.py")
    c3 = cand(repo, 3)
    f = final(repo)
    check("cand_3: verdict stale after a later edit -> not clean", not c3["checker_fresh"] and not c3["clean"], c3)
    check("select_best: filter drops cand_1, cand_2 (clean) wins over cand_3",
          f["winner"] == 2 and "dropped cand_1" in f["note"] and out.startswith("APPLIED cand_2"), (f, out))
    d = diff(repo)
    check("workspace holds exactly cand_2's change, no cache", "if  b  ==  0:" in d and "LIMIT = 10  # limit" not in d
          and ".pytest_cache" not in d and "repro_tmp" not in d, d)
    out = run(repo, "x3-runner", "select_best.py")
    check("select_best again -> FINAL_LOCKED, workspace re-applied", out.startswith("FINAL_LOCKED") and
          "if  b  ==  0:" in diff(repo), out)
    edit(repo, "calc/ops.py", "LIMIT = 10\n", "LIMIT = 11\n")  # a run that started after FINAL
    out = gate(repo, 1)
    check("rerun of the sequence -> gate_1 FINAL_LOCKED and the winner re-applied", out.startswith("FINAL_LOCKED")
          and "LIMIT = 11" not in diff(repo) and "if  b  ==  0:" in diff(repo), out)
    ev = stj(repo)["events"]
    check("timings logged per run (start, recorded with duration)",
          [e["run"] for e in ev if e["kind"] == "start"] == ["run_1", "run_2", "run_3"] and
          all(e.get("dur_s") is not None for e in ev if e["kind"] == "recorded"), ev)

    # ------------------------------------------------------------ B: consensus beats a clean single
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    gate(repo, 2)
    edit(repo, "calc/ops.py", *FIX_A_SPACED)
    gate(repo, 3)
    edit(repo, "calc/ops.py", *FIX_B)
    run(repo, "check-patch", "check_patch.py")
    out = run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("two runs with the same change (no checker) beat a clean single", f["winner"] == 1 and f["group_size"] == 2
          and cand(repo, 3)["clean"], (f, out))

    # ------------------------------------------------------------ C: every valid candidate failed -> all kept
    repo = make_repo()
    for k in (1, 2, 3):
        gate(repo, k)
        edit(repo, "calc/ops.py", "LIMIT = 10\n", f"LIMIT = {10 + k}\n")
        pytest(repo, "tests/test_ops.py")  # test_zero still fails
    out = run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("all three failed their tests -> all kept, earliest wins", f["winner"] == 1 and "all kept" in f["note"], f)

    # ------------------------------------------------------------ D: test-file edits and empty diffs are not valid
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    edit(repo, "tests/test_ops.py", "== 2", "== 2.0")
    gate(repo, 2)
    gate(repo, 3)  # run_2 changed nothing
    edit(repo, "calc/ops.py", *FIX_B)
    out = run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("touched tests -> invalid; empty -> invalid; cand_3 wins", cand(repo, 1)["touched_tests"] and
          not cand(repo, 2)["nonempty"] and f["winner"] == 3, (f, out))
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "tests/test_ops.py", "== 2", "== 2.0")
    gate(repo, 2)
    gate(repo, 3)
    out = run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("no valid candidate -> the earliest non-empty one is applied (the harness strips test files)",
          f["winner"] == 1 and f["note"] == "no valid candidate", f)

    # ------------------------------------------------------------ E: start gates by time, scaled
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    setback(repo, 331)
    out = gate(repo, 2)
    f = final(repo)
    check("run_2 not started after 330 s -> FINISHED_EARLY with cand_1 applied", out.startswith("FINISHED_EARLY") and
          f["winner"] == 1 and "run_2 not started" in f["how"] and "if b == 0" in diff(repo), (out, f))
    out = gate(repo, 3)
    check("the next gate after an early finish -> FINAL_LOCKED", out.startswith("FINAL_LOCKED"), out)
    repo = make_repo()
    gate(repo, 1)
    setback(repo, 331)
    out = run(repo, "x3-runner", "gate_2.py", env_extra={"ALT_TIME_SCALE": "1.6"}, calls_remaining=150, elapsed_s=331)
    check("with time scale 1.6 run_2 still starts at 331 s (gate 528 s)", "START run_2" in out, out)
    gate(repo, 3)
    repo2 = repo
    setback(repo2, 60)  # ~391 s + run_2 time: past run_3's 390 s gate at scale 1
    out = gate(repo2, 3)
    check("gate_3 called again after START -> START again (no new record)", "START run_3" in out or "FINISHED_EARLY" in out, out)

    # ------------------------------------------------------------ F: start gate by tool calls left
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_B)
    out = gate(repo, 2, calls_remaining=44)
    check("44 tool calls left -> run_2 not started, FINISHED_EARLY", out.startswith("FINISHED_EARLY") and "44 tool calls left" in out
          and final(repo)["winner"] == 1, out)
    repo = make_repo()
    gate(repo, 1)
    out = gate(repo, 2, calls_remaining=45)
    check("45 tool calls left -> run_2 starts", "START run_2" in out, out)

    # ------------------------------------------------------------ G: missing args, repeated gate, late baseline
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    out = run(repo, "x3-runner", "gate_2.py")
    check("gate_2 without args -> ERROR asking for get_status numbers (cand_1 already recorded)",
          out.startswith("ERROR") and cand(repo, 1)["nonempty"], out)
    out = run(repo, "x3-runner", "gate_2.py")
    check("gate_2 without args a second time -> starts on time alone", "START run_2" in out, out)
    out = gate(repo, 2)
    check("E030: gate_2 called again before run_2 did anything -> START again, original code, cand_1 untouched",
          "START run_2" in out and diff(repo) == "" and "if b == 0" in (sdir(repo) / "cand_1.diff").read_text(), out)
    edit(repo, "calc/ops.py", *FIX_B)  # the nested run_2 worked, then the gate calls its script again
    out = gate(repo, 2)
    check("E030: gate_2 called again after run_2 left a change -> ALREADY_RAN, change kept, cand_1 untouched",
          out.startswith("ALREADY_RAN") and "if b else None" in diff(repo) and "if b == 0" in
          (sdir(repo) / "cand_1.diff").read_text(), out)
    gate(repo, 3)
    check("E030: the next gate records that change as cand_2", "if b else None" in (sdir(repo) / "cand_2.diff").read_text())
    repo = make_repo()
    edit(repo, "calc/ops.py", *FIX_A)  # gate_1 never ran its script; run_1 worked anyway
    out = gate(repo, 2)
    c1 = cand(repo, 1)
    check("late baseline: gate_2 records run_1's work as cand_1 and starts run_2", "START run_2" in out and
          c1["nonempty"] and "calc/ops.py" in c1["files"] and json.loads((sdir(repo) / "baseline.json").read_text())["late"], (out, c1))
    out = gate(repo, 2, calls_remaining=5000)
    check("a nonsense call count (5000) counts as missing", "ERROR" in out or "START run_2" in out, out)

    # ------------------------------------------------------------ H: commits, caches in subfolders, non-code changes
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qam", "run commits"], cwd=repo)
    (repo / "calc" / ".pytest_cache" / "v" / "cache").mkdir(parents=True)
    (repo / "calc" / ".pytest_cache" / "v" / "cache" / "lastfailed").write_text(json.dumps({"calc/x.py::t": True}))
    gate(repo, 2)
    c1 = cand(repo, 1)
    head = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip()
    check("a commit made by a run is still in its candidate; reset returns HEAD to the baseline",
          "if b == 0" in (sdir(repo) / "cand_1.diff").read_text() and head == json.loads(
              (sdir(repo) / "baseline.json").read_text())["head"], (c1, head))
    check("a .pytest_cache in a subfolder is read and removed", c1["failed_tests"] and
          not (repo / "calc" / ".pytest_cache").exists(), c1)
    edit(repo, "README.md", "calc\n", "calc tools\n")
    gate(repo, 3)
    (repo / "NOTES.txt").write_text("other\n")
    run(repo, "x3-runner", "select_best.py")
    c2, c3 = cand(repo, 2), cand(repo, 3)
    check("non-code changes get their own key (never grouped as 'no code')", c2["norm"].startswith("all:") and
          c3["norm"].startswith("all:") and c2["norm"] != c3["norm"], (c2["norm"], c3["norm"]))

    # ------------------------------------------------------------ I: the off-by-default 2-of-2 lock
    lock = Path(tempfile.mkdtemp()) / "bundle"
    shutil.copytree(BUNDLE, lock)
    for sk in ("x3-runner", "check-patch"):
        p = lock / "skills" / sk / "scripts" / "x3_state.py"
        p.write_text(p.read_text().replace("EARLY_LOCK_2OF2 = False", "EARLY_LOCK_2OF2 = True"))
    repo = make_repo()
    run(repo, "x3-runner", "gate_1.py", bundle=lock, calls_remaining=180, elapsed_s=3)
    edit(repo, "calc/ops.py", *FIX_A)
    run(repo, "x3-runner", "gate_2.py", bundle=lock, calls_remaining=150, elapsed_s=60)
    edit(repo, "calc/ops.py", *FIX_A_SPACED)
    out = run(repo, "x3-runner", "gate_3.py", bundle=lock, calls_remaining=120, elapsed_s=120)
    GATE_OUTPUTS.append(out)
    check("flag on: run_1 and run_2 agree -> gate_3 FINISHED_EARLY (early lock), run_3 never starts",
          out.startswith("FINISHED_EARLY") and "early lock" in final(repo)["how"], out)
    check("flag is off in the real bundle", "EARLY_LOCK_2OF2 = False" in
          (BUNDLE / "skills" / "x3-runner" / "scripts" / "x3_state.py").read_text())

    # ------------------------------------------------------------ E028: no tree -> no read instruction
    repo = Path(tempfile.mkdtemp()) / "hidden"
    repo.mkdir()
    (repo / ".only_hidden").write_text("x\n")
    g = lambda *a: subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True)
    g("init", "-q"); g("add", "-A"); g("-c", "user.email=t@t", "-c", "user.name=t", "commit", "-qm", "baseline")
    g("tag", "-f", "_swegemma_baseline")
    out = gate(repo, 1)
    check("E028: a repo with no tree (harness shows none) -> plain START line, no file",
          "START run_1" in out and "x3_layout" not in out and not (repo / ".git" / "x3_layout.txt").exists(), out)

    # ------------------------------------------------------------ bundle shape
    for sk in ("x3-runner", "check-patch"):
        check(f"{sk}: x3_state.py identical to src", (BUNDLE / "skills" / sk / "scripts" / "x3_state.py").read_bytes()
              == (HERE / "src" / "x3_state.py").read_bytes())
    ev = (BUNDLE / "eval_config.yaml").read_text()
    check("eval_config: 60 s / 180 calls / 10 min / 210 turns", all(s in ev for s in (
        "timeout_seconds: 60", "max_tool_calls: 180", "max_time_minutes: 10", "max_turns: 210")), ev)
    for k in (1, 2, 3):
        y = (BUNDLE / "sub_agents" / f"run_{k}.yaml").read_text()
        check(f"run_{k}: E019 tools minus submit_patch, check-patch, E019 sampling, no shared history",
              "submit_patch" not in y and "include_contents: none" in y and "skills/check-patch" in y
              and "configs/sampling_run.yaml" in y and "code_analyzer.yaml" in y, y)
        check(f"E028 run_{k}: analyzer attached with skip_summarization false (its answer no longer ends the run)",
              "skip_summarization: false" in y and "skip_summarization: true" not in y, y)
    check("E028: E019's own bundle untouched (skip_summarization true there)",
          "skip_summarization: true" in (E019 / "agent.yaml").read_text())
    e029_checks()
    e030_behaviour()
    e030_checks()
    e031_checks()
    print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


def e029_checks():
    """E029's run checks, kept in E030: (2) the harness's first message in the run instructions, (3) the ending:
    targeted tests first, then check-patch, then a summary; (1) the run output limit is now E030's 6,144."""
    import re
    E028B = HERE.parents[0] / "E029-x3-parity" / "bundle"  # E030: the reference bundle is E029's
    e019s = (E019 / "configs" / "sampling.yaml").read_text()
    sr = (BUNDLE / "configs" / "sampling_run.yaml").read_text()
    check("E030 (3): sampling_run = E019's sampling with max_output_tokens 6144 only (thinking 4096, temperature 0.2)",
          sr == e019s.replace("max_output_tokens: 16384", "max_output_tokens: 6144") and "thinking_budget: 4096" in sr
          and "temperature: 0.2" in sr, sr)
    check("E029 (1): E019's sampling.yaml copied unchanged (16384) and used by the code analyzer",
          (BUNDLE / "configs" / "sampling.yaml").read_text() == e019s and "max_output_tokens: 16384" in e019s
          and "!include ../configs/sampling.yaml" in (BUNDLE / "sub_agents" / "code_analyzer.yaml").read_text())
    for k in (1, 2, 3):
        y = (BUNDLE / "sub_agents" / f"run_{k}.yaml").read_text()
        check(f"E029 (1): run_{k} uses sampling_run.yaml", "!include ../configs/sampling_run.yaml" in y
              and "configs/sampling.yaml" not in y, y)
    run = (BUNDLE / "prompts" / "run.md").read_text()
    fm = (HERE / "src" / "prompts" / "first_message.md").read_text()
    check("E029 (2): run.md = E019's system.md (edited) + the first message, issue once in its Problem Statement slot",
          run.endswith("\n" + fm) and run.count("{problem_description}") == 1
          and "Problem Statement:\n{problem_description}\n" in run and not run.startswith("{problem_description}"))
    check("E029: no brace in run.md except {problem_description}",
          re.sub(r"\{problem_description\}", "", run).count("{") == 0 and re.sub(r"\{problem_description\}", "", run).count("}") == 0)
    try:
        from types import SimpleNamespace as N
        from swegemma.harness.agent_runner import build_agent_prompt
        task = N(repo="REPO_NAME", problem_statement="{problem_description}", hints_text="")
        cfg = N(budget=N(time_minutes=5.0, tool_calls=60, turns=70, cost_usd=None),
                harness=N(command_timeout_seconds=60, max_stdout_chars=5000, max_file_lines=150, max_file_chars=10000),
                enable_sandbox_testing=True, graph_dir=None, embeddings_dir=None)
        ref = build_agent_prompt(task, cfg, workspace_tree="", declared_tools=[
            "run_command", "read_file", "edit_file", "write_file", "get_status", "submit_patch",
            "get_code_neighbors", "search_similar_code", "get_code_subgraph"]) + "\n"
        ad = {"You are evaluating a software engineering task for repository REPO_NAME.":
              "You are evaluating a software engineering task for the repository at /workspace.",
              "4. Call submit_patch only after your implementation is complete and verified.":
              "4. End your turn only after your implementation is complete and verified with targeted tests.",
              "5. As your final action, you must return a text-only response reporting your completion to terminate the session.":
              "5. As your final action, you must return a text-only response reporting your completion to end your turn."}
        rl, fl = ref.splitlines(), fm.splitlines()
        diffs = [(a, b) for a, b in zip(rl, fl) if a != b]
        check("E029 (2): first message = the harness's own text (E019's budget and limits) except 3 adapted lines",
              len(rl) == len(fl) and diffs == list(ad.items()), diffs)
    except ImportError as e:
        check("E029 (2): swegemma importable for the first-message comparison (run with .venv/bin/python)", False, e)
    for need in ("- Time allowance: 5.0 minutes", "- Tool calls allowance: 60 calls", "- Max loop iterations: 70 turns",
                 "- Single command timeout: 60 seconds", "- Command output limit: 5000 characters",
                 "- File view limit: 150 lines per read_file call", "- File character limit: 10000 characters per read_file call",
                 "3. Verify your implementation using targeted tests or inline assertions before submitting."):
        check(f"E029 (2): run.md has {need!r}", run.count(need) == 1)
    end = run[run.find("- End your turn in this order."):run.find("## Anti-Patterns")]
    check("E029 (3): ending = targeted test first, then check-patch until OK, then a short summary",
          end.find("1. First run the targeted test") < end.find("2. Only after that, call check-patch")
          < end.find("4. Then reply with a short summary") and "is not a substitute for running the targeted test" in end
          and "only checks the patch format and cleanliness" in end, end)
    new_text = end + "\n".join(v for v in ad.values()) if "ad" in dir() else end
    check("E029: no backticks in the new lines", "`" not in end and all("`" not in l for l in (
        "You are evaluating a software engineering task for the repository at /workspace.",
        "4. End your turn only after your implementation is complete and verified with targeted tests.",
        "5. As your final action, you must return a text-only response reporting your completion to end your turn.")))
    check("E029: submit_patch named only in 'There is no submit_patch tool here'",
          run.count("submit_patch") == 1 and "There is no submit_patch tool here" in run)
    same = ["eval_config.yaml", "configs/greedy.yaml", "configs/sampling.yaml", "sub_agents/finalizer.yaml",
            "sub_agents/code_analyzer.yaml", "sub_agents/run_1.yaml", "sub_agents/run_2.yaml", "sub_agents/run_3.yaml",
            "prompts/finalizer.md", "prompts/analyzer.md", "skills/check-patch/SKILL.md",
            "skills/check-patch/scripts/check_patch.py"]
    bad = [f for f in same if (BUNDLE / f).read_bytes() != (E028B / f).read_bytes()]
    check("E030: limits, run configs, finalizer, analyzer, check_patch byte-identical to E029 (run.md: e031_checks)",
          not bad, bad)
    files = sorted(str(p.relative_to(BUNDLE)) for p in BUNDLE.rglob("*") if p.is_file())
    files28 = sorted(str(p.relative_to(E028B)) for p in E028B.rglob("*") if p.is_file())
    check("E030: bundle files = E029's + x3-runner crashed_1..3.py",
          files == sorted(files28 + [f"skills/x3-runner/scripts/crashed_{k}.py" for k in (1, 2, 3)]), set(files) ^ set(files28))


def crashed(repo, k, error_type="ContextWindowExceededError", **kw):
    return run(repo, "x3-runner", f"crashed_{k}.py", **({"error_type": error_type} | kw) if error_type is not None else kw)


def e030_behaviour():
    """E030 (user 2026-11-30): the crash flag (crashed_k.py) before the next gate's record and reset, crashed
    candidates out of the groups and used only when no finished run left a valid change, the ALREADY_RAN guard."""
    # 1. a crashed run's change is kept out of the group
    for flag in (True, False):
        repo = make_repo()
        gate(repo, 1)
        edit(repo, "calc/ops.py", *FIX_A)
        pytest(repo, "tests/test_ops.py")  # passes after the fix: a .pytest_cache with no failures
        if flag:
            out = crashed(repo, 1)
            check("E030: crashed_1.py -> FLAGGED", out.startswith("FLAGGED: run_1 crashed (ContextWindowExceededError)"), out)
        gate(repo, 2)
        c1 = cand(repo, 1)
        check(f"E030: cand_1 crashed={flag}, finished={not flag}; workspace and .pytest_cache reset for run_2",
              c1["crashed"] is flag and c1["finished"] is (not flag) and diff(repo) == "" and not (repo / ".pytest_cache").exists()
              and (not flag or (not c1["clean"] and c1["error_type"] == "ContextWindowExceededError")), c1)
        edit(repo, "calc/ops.py", *FIX_B)
        run(repo, "check-patch", "check_patch.py")
        gate(repo, 3)
        edit(repo, "calc/ops.py", *FIX_A)
        out = run(repo, "x3-runner", "select_best.py")
        f = final(repo)
        if flag:
            check("E030: crashed cand_1 + cand_3 (same change) do not form a group: clean cand_2 wins",
                  f["winner"] == 2 and f["group_size"] == 1 and "crashed cand_1 not used" in f["note"] and f["crashed"] == [1]
                  and [r["k"] for r in f["ranking"]] == [2, 3] and "if b else None" in diff(repo), (f, out))
        else:
            check("E030 control: without the flag cand_1 + cand_3 win as a group of 2 (E029's rule)",
                  f["winner"] == 1 and f["group_size"] == 2 and "crashed" not in f["note"] and f["crashed"] == [], f)
    # 2. only crashed runs left a valid change -> last-resort fallback
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    crashed(repo, 1)
    gate(repo, 2)            # run_2 changes nothing
    gate(repo, 3)
    edit(repo, "tests/test_ops.py", "== 2", "== 2.0")  # run_3 edits a test only (not valid)
    run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("E030: no finished run left a valid change -> the crashed cand_1 is used as the last resort",
          f["winner"] == 1 and f["note"] == "no finished valid candidate: crashed cand_1 only" and "if b == 0" in diff(repo), f)
    # 3. two crashed runs: the one without failed tests first, never grouped
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", "LIMIT = 10\n", "LIMIT = 11\n")
    pytest(repo, "tests/test_ops.py")  # test_zero fails
    crashed(repo, 1)
    gate(repo, 2)
    edit(repo, "calc/ops.py", *FIX_B)
    crashed(repo, 2, "LlmCallsLimitExceededError")
    gate(repo, 3)            # run_3 changes nothing
    run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("E030: two crashed, no finished valid -> the one without failed tests (cand_2), each alone",
          f["winner"] == 2 and all(r["group"] == 1 and r["crashed"] for r in f["ranking"]) and cand(repo, 1)["failed_tests"], f)
    # 4. what does not flag
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    outs = [crashed(repo, 1, v) for v in ("none", "ok", "", "The run fixed the issue")] + [crashed(repo, 1, None)]
    check("E030: error_type none / ok / empty / a sentence / missing -> NOT_FLAGGED, nothing recorded",
          all(o.startswith("NOT_FLAGGED") for o in outs) and not stj(repo)["runs"]["run_1"].get("crashed"), outs)
    out = run(repo, "x3-runner", "crashed_1.py", **{"error_type=BadRequestError": ""})
    check("E030: --error_type=BadRequestError form also flags", out.startswith("FLAGGED") and
          stj(repo)["runs"]["run_1"]["error_type"] == "BadRequestError", out)
    out = crashed(repo, 2)
    check("E030: crashed_2.py before run_2 started -> NOT_FLAGGED", out.startswith("NOT_FLAGGED") and "run_2 was not started" in out, out)
    # 5. flag after the record (a late call): the candidate itself is marked
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    gate(repo, 2)
    out = crashed(repo, 1)
    c1 = cand(repo, 1)
    check("E030: crashed_1.py after cand_1 was recorded -> the candidate is marked", out.startswith("FLAGGED") and c1["crashed"]
          and not c1["finished"] and not c1["clean"], c1)
    # 6. run_3 crashes: the finalizer's record carries the flag
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_A)
    gate(repo, 2)
    edit(repo, "calc/ops.py", *FIX_A_SPACED)
    gate(repo, 3)
    edit(repo, "calc/ops.py", *FIX_B)
    run(repo, "check-patch", "check_patch.py")
    crashed(repo, 3)
    run(repo, "x3-runner", "select_best.py")
    f = final(repo)
    check("E030: run_3 crashed -> cand_3 recorded crashed by select_best, cand_1 + cand_2 win as 2",
          cand(repo, 3)["crashed"] and f["winner"] == 1 and f["group_size"] == 2 and "crashed cand_3 not used" in f["note"], f)
    # 7. ALREADY_RAN after a crash with no change
    repo = make_repo()
    gate(repo, 1)
    crashed(repo, 1)
    out = gate(repo, 1)
    check("E030: gate_1 called again after run_1 crashed (no change) -> ALREADY_RAN, run_1 not started again",
          out.startswith("ALREADY_RAN"), out)
    # 8. without crashed candidates rank() and describe() are E029's exactly
    import importlib.util
    import random

    def load(path, name):
        spec = importlib.util.spec_from_file_location(name, path)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        return m
    old = load(HERE.parent / "E029-x3-parity" / "src" / "x3_state.py", "x3_state_e029")
    new = load(HERE / "src" / "x3_state.py", "x3_state_e030")
    rnd = random.Random(0)
    same_rank = same_desc = 0
    N = 3000
    for _ in range(N):
        cands = [{"k": k, "nonempty": rnd.random() < .85, "touched_tests": rnd.random() < .1,
                  "failed_tests": rnd.random() < .3, "norm": rnd.choice(["a", "b", "c", "all:d"]),
                  "clean": rnd.random() < .6} for k in range(1, rnd.randint(1, 3) + 1)]
        ro, no_ = old.rank([dict(c) for c in cands]), new.rank([dict(c) for c in cands])
        same_rank += [(c["k"], m) for c, m in ro[0]] == [(c["k"], m) for c, m in no_[0]] and ro[1] == no_[1]
        fin = {"winner": ro[0][0][0]["k"] if ro[0] else None, "how": "after run_3", "note": ro[1],
               "ranking": [{"k": c["k"], "group": m, "clean": c.get("clean"), "failed_tests": c.get("failed_tests")} for c, m in ro[0]]}
        fin_new = dict(fin, ranking=[dict(r, crashed=False) for r in fin["ranking"]])
        same_desc += old.describe(fin) == new.describe(fin_new)
    check(f"E030: without crashed candidates rank() equals E029's on {N} random pools (order, group sizes, note)", same_rank == N, same_rank)
    check(f"E030: without crashed candidates describe() equals E029's on {N} random pools", same_desc == N, same_desc)


def e030_checks():
    """E030 bundle shape: the runs nested in the gates, one fixed request per run, the crash scripts."""
    import re
    sys.path.insert(0, str(HERE))
    from make_bundle import trigger
    a = (BUNDLE / "agent.yaml").read_text()
    check("E030 (1): agent.yaml = gate_1, gate_2, gate_3, finalizer (no run at the root)",
          re.findall(r"config_path: sub_agents/(\w+)\.yaml", a) == ["gate_1", "gate_2", "gate_3", "finalizer"], a)
    for k in (1, 2, 3):
        y = (BUNDLE / "sub_agents" / f"gate_{k}.yaml").read_text()
        check(f"E031 (1): gate_{k} has get_status and run_{k} as a tool (skip_summarization false), no submit_patch, "
              "x3-runner, greedy, no shared history",
              "tools:\n  - get_status\n  - agent_tool:\n      config_path: run_%d.yaml\n      skip_summarization: false\n" % k in y
              and "submit_patch" not in y
              and "skills/x3-runner" in y and "configs/greedy.yaml" in y and "include_contents: none" in y
              and all(f"run_{j}" not in y for j in (1, 2, 3) if j != k), y)
        g = (BUNDLE / "prompts" / f"gate_{k}.md").read_text()
        lines = g.splitlines()
        check(f"E030 (4): gate_{k}.md holds the fixed request for run_{k} once, on its own line, after 'exactly this text'",
              lines.count(trigger(f"run_{k}")) == 1 and g.count(trigger(f"run_{k}")) == 1
              and "exactly this text and nothing else:\n" + trigger(f"run_{k}") + "\n" in g, g)
        check(f"E030 (2): gate_{k}.md names crashed_{k}.py and gate_{k}.py and no other run",
              f"scripts/crashed_{k}.py" in g and f"scripts/gate_{k}.py" in g and all(f"run_{j}" not in g for j in (1, 2, 3) if j != k), g)
        check(f"E030: gate_{k}.md has no brace and no backtick", not re.search(r"[{}`]", g))
        c = (BUNDLE / "skills" / "x3-runner" / "scripts" / f"crashed_{k}.py").read_text()
        check(f"E030 (2): crashed_{k}.py marks run_{k}", f"S.mark_crashed({k}, et)" in c)
    sk = (BUNDLE / "skills" / "x3-runner" / "SKILL.md").read_text()
    check("E030: x3-runner SKILL.md: name, no braces or backticks, names the crashed scripts",
          sk.startswith("---\nname: x3-runner\n") and not re.search(r"[{}`]", sk.split("---", 2)[2]) and "crashed_1" in sk, sk)
    repo = make_repo()
    starts = []
    for k in (1, 2, 3):
        out = gate(repo, k)
        starts.append(next(l for l in out.splitlines() if l.startswith("START")))
    check("E030 (4): each fixed request equals the START line its gate script prints when the layout file exists",
          starts == [trigger(f"run_{k}") for k in (1, 2, 3)], starts)
    check("E030 (4): the fixed requests name no earlier run and hold no tool output",
          all(re.fullmatch(r"START run_\d: the repository at /workspace is the original code; fix the issue described in your "
                           r"instructions\. First run this command to see the directory tree of /workspace \(up to 3 levels\): "
                           r"cat /workspace/\.git/x3_layout\.txt", trigger(f"run_{k}")) for k in (1, 2, 3)))
    sel = (BUNDLE / "skills" / "x3-runner" / "scripts" / "select_best.py").read_text()
    check("E030: select_best.py = E029's apart from its docstring", sel.split('"""', 2)[2] ==
          (HERE.parent / "E029-x3-parity" / "bundle" / "skills" / "x3-runner" / "scripts" / "select_best.py").read_text().split('"""', 2)[2])



def e031_checks():
    """E031 (user 2026-11-30): (1) no submit_patch in the gates, only the finalizer submits; (2) the edit-recovery line
    in run.md. Everything else byte-identical to E030."""
    import difflib
    import re
    E030B = HERE.parent / "E030-x3-nested" / "bundle"
    from make_bundle import RECOVERY_LINE
    user_text = ("If an edit fails with `old_string not found`, re-read those exact lines from the file before retrying, "
                 "and copy a shorter `old_string` (2\u20134 lines) verbatim.")
    check("E031 (2): the recovery line is the user's text verbatim", RECOVERY_LINE == user_text, RECOVERY_LINE)
    r30 = (E030B / "prompts" / "run.md").read_text().splitlines(keepends=True)
    r31 = (BUNDLE / "prompts" / "run.md").read_text().splitlines(keepends=True)
    added = [l for l in difflib.ndiff(r30, r31) if l[:2] in ("+ ", "- ")]
    i = r31.index("- " + user_text + "\n") if "- " + user_text + "\n" in r31 else -1
    check("E031 (2): run.md = E030's plus one line, the recovery bullet, right after the existing 'not found' line",
          added == ["+ - " + user_text + "\n"] and i > 0 and r31[i - 1].startswith('- If `edit_file` says "not found"'), (added, r31[i - 1] if i > 0 else None))
    run_md = "".join(r31)
    check("E031 (2): no brace in run.md except {problem_description}",
          re.sub(r"\{problem_description\}", "", run_md).count("{") == 0 and re.sub(r"\{problem_description\}", "", run_md).count("}") == 0)
    for k in (1, 2, 3):
        y30 = (E030B / "sub_agents" / f"gate_{k}.yaml").read_text()
        y31 = (BUNDLE / "sub_agents" / f"gate_{k}.yaml").read_text()
        check(f"E031 (1): gate_{k}.yaml = E030's minus the submit_patch tool", y31 == y30.replace("  - submit_patch\n", "")
              and "submit_patch" in y30 and "submit_patch" not in y31)
        g30 = (E030B / "prompts" / f"gate_{k}.md").read_text().splitlines()
        g31 = (BUNDLE / "prompts" / f"gate_{k}.md").read_text().splitlines()
        dl = [(a, b) for a, b in zip(g30, g31) if a != b]
        check(f"E031 (1): gate_{k}.md = E030's except step 5 (reply DONE, the finalizer submits); no submit_patch named",
              len(g30) == len(g31) and len(dl) == 1 and dl[0][1] == "5. If the output starts with FINISHED_EARLY or "
              "FINAL_LOCKED, reply with the text DONE and call no more tools. The finalizer submits the chosen change."
              and "submit_patch" not in "\n".join(g31), dl)
    f = (BUNDLE / "sub_agents" / "finalizer.yaml").read_text()
    check("E031 (1): the finalizer still has submit_patch and its instructions are E030's",
          "  - submit_patch\n" in f and f == (E030B / "sub_agents" / "finalizer.yaml").read_text()
          and (BUNDLE / "prompts" / "finalizer.md").read_bytes() == (E030B / "prompts" / "finalizer.md").read_bytes())
    owners = [p.relative_to(BUNDLE) for p in BUNDLE.rglob("*") if p.is_file()
              for y in [p.read_text(errors="replace")] if p.suffix == ".yaml" and "submit_patch" in y]
    check("E031 (1): only the finalizer declares submit_patch", [str(o) for o in owners] == ["sub_agents/finalizer.yaml"], owners)
    changed = {f"sub_agents/gate_{k}.yaml" for k in (1, 2, 3)} | {f"prompts/gate_{k}.md" for k in (1, 2, 3)} | {
        "prompts/run.md", "skills/x3-runner/SKILL.md", "skills/x3-runner/scripts/x3_state.py", "skills/check-patch/scripts/x3_state.py"}
    files = sorted(str(p.relative_to(BUNDLE)) for p in BUNDLE.rglob("*") if p.is_file())
    files30 = sorted(str(p.relative_to(E030B)) for p in E030B.rglob("*") if p.is_file())
    bad = [f for f in files if f not in changed and (BUNDLE / f).read_bytes() != (E030B / f).read_bytes()]
    check("E031: same file list as E030; every other file byte-identical (sampling 0.2/0.2/0.2, limits, select_best, "
          "check_patch, analyzer, finalizer, crash scripts)", files == files30 and not bad, (set(files) ^ set(files30), bad))
    s30 = (E030B / "skills" / "x3-runner" / "scripts" / "x3_state.py").read_text().splitlines()
    s31 = (BUNDLE / "skills" / "x3-runner" / "scripts" / "x3_state.py").read_text().splitlines()
    dl = [(a, b) for a, b in zip(s30, s31) if a != b]
    check("E031 (1): x3_state.py = E030's except the three gate return texts (rank, record, select, finalize unchanged)",
          len(s30) == len(s31) and len(dl) == 3 and all(a.strip().startswith("return") and b.strip().startswith("return")
          and "submit_patch" in a and "submit_patch" not in b for a, b in dl), dl)
    sr = (BUNDLE / "configs" / "sampling_run.yaml").read_text()
    check("E031: run temperature 0.2 (all three runs share sampling_run.yaml)", "temperature: 0.2\n" in sr
          and all("!include ../configs/sampling_run.yaml" in (BUNDLE / "sub_agents" / f"run_{k}.yaml").read_text() for k in (1, 2, 3)))
    bad_out = [o for o in GATE_OUTPUTS if "submit_patch" in o or o.startswith("SUBMIT")]
    check(f"E031 (1): none of the {len(GATE_OUTPUTS)} gate script outputs in these tests names submit_patch or starts with SUBMIT",
          len(GATE_OUTPUTS) > 20 and not bad_out, bad_out[:3])
    # the early-finish path end to end on the scripts: gate_2 finishes early, gate_3 is locked, select_best submits
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_B)
    o2 = gate(repo, 2, calls_remaining=40)
    o3 = gate(repo, 3, calls_remaining=38)
    edit(repo, "calc/ops.py", "LIMIT = 10\n", "LIMIT = 12\n")  # nothing may change the locked winner
    of = run(repo, "x3-runner", "select_best.py")
    check("E031 (1): early finish -> gate_2 FINISHED_EARLY (winner applied), gate_3 FINAL_LOCKED (reply DONE), "
          "select_best FINAL_LOCKED tells the finalizer to call submit_patch, winner cand_1 still applied",
          o2.startswith("FINISHED_EARLY") and "finalizer submits" in o2 and o3.startswith("FINAL_LOCKED")
          and "finalizer submits" in o3 and of.startswith("FINAL_LOCKED") and "Call submit_patch now" in of
          and final(repo)["winner"] == 1 and "if b else None" in diff(repo) and "LIMIT = 12" not in diff(repo), (o2, o3, of))


if __name__ == "__main__":
    sys.exit(main())
