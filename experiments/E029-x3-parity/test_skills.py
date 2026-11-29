#!/usr/bin/env python3
"""Model-free test of the E029 runner scripts (E028's, unchanged) and of E029's three run changes, run the way ADK runs them (scripts materialized in a temp dir, cwd
there, $PWD = the task repo, runpy, the harness's .adk_exec_ wrapper in the repo while a script runs). Real pytest
writes the last-failed cache. `.venv/bin/python -I experiments/E029-x3-parity/test_skills.py` -> ALL OK."""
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


def gate(repo, k, **kw):
    return run(repo, "x3-runner", f"gate_{k}.py", **({"calls_remaining": 150, "elapsed_s": 5} | kw))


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
    check("run_2 not started after 330 s -> SUBMIT with cand_1 applied", out.startswith("SUBMIT") and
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
    check("gate_3 called again after START -> START again (no new record)", "START run_3" in out or "SUBMIT" in out, out)

    # ------------------------------------------------------------ F: start gate by tool calls left
    repo = make_repo()
    gate(repo, 1)
    edit(repo, "calc/ops.py", *FIX_B)
    out = gate(repo, 2, calls_remaining=44)
    check("44 tool calls left -> run_2 not started, SUBMIT", out.startswith("SUBMIT") and "44 tool calls left" in out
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
    edit(repo, "calc/ops.py", *FIX_B)  # a stray edit before run_2 really starts, then the gate is called again
    out = gate(repo, 2)
    check("gate_2 called again before run_2 worked -> START, workspace reset, cand_1 untouched",
          "START run_2" in out and "if b else None" not in diff(repo) and "if b == 0" in
          (sdir(repo) / "cand_1.diff").read_text(), out)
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
    check("flag on: run_1 and run_2 agree -> gate_3 SUBMITs (early lock), run_3 never starts",
          out.startswith("SUBMIT") and "early lock" in final(repo)["how"], out)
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
    print("ALL OK" if not FAILED else f"{len(FAILED)} FAILED: {FAILED}")
    return 1 if FAILED else 0


def e029_checks():
    """E029: (1) output limit 8,192 in the runs only, (2) the harness's first message in the run instructions,
    (3) the ending: targeted tests first, then check-patch, then a summary. Everything else as E028."""
    import re
    E028B = HERE.parents[0] / "E028-e019x3-fix" / "bundle"
    e019s = (E019 / "configs" / "sampling.yaml").read_text()
    sr = (BUNDLE / "configs" / "sampling_run.yaml").read_text()
    check("E029 (1): sampling_run = E019's sampling with max_output_tokens 8192 only (thinking 4096, temperature 0.2)",
          sr == e019s.replace("max_output_tokens: 16384", "max_output_tokens: 8192") and "thinking_budget: 4096" in sr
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
    same = ["agent.yaml", "eval_config.yaml", "configs/greedy.yaml", "configs/sampling.yaml", "sub_agents/gate_1.yaml",
            "sub_agents/gate_2.yaml", "sub_agents/gate_3.yaml", "sub_agents/finalizer.yaml", "sub_agents/code_analyzer.yaml",
            "prompts/gate_1.md", "prompts/gate_2.md", "prompts/gate_3.md", "prompts/finalizer.md", "prompts/analyzer.md",
            "skills/x3-runner/SKILL.md", "skills/check-patch/SKILL.md"] + [
            f"skills/{sk}/scripts/{f}" for sk, fs in (("x3-runner", ("gate_1.py", "gate_2.py", "gate_3.py", "select_best.py", "x3_state.py")),
                                                       ("check-patch", ("check_patch.py", "x3_state.py"))) for f in fs]
    bad = [f for f in same if (BUNDLE / f).read_bytes() != (E028B / f).read_bytes()]
    check("E029: gates, finalizer, analyzer, x3_state, select_best, check_patch, limits byte-identical to E028", not bad, bad)
    files = sorted(str(p.relative_to(BUNDLE)) for p in BUNDLE.rglob("*") if p.is_file())
    files28 = sorted(str(p.relative_to(E028B)) for p in E028B.rglob("*") if p.is_file())
    check("E029: bundle files = E028's + configs/sampling_run.yaml", files == sorted(files28 + ["configs/sampling_run.yaml"]),
          set(files) ^ set(files28))


if __name__ == "__main__":
    sys.exit(main())
