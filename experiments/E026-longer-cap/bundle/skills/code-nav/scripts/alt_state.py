"""Shared state of the E026 pipeline (E025 with the per-task time limit 5 -> 5.75 min, user 2026-11-29): stage
registry, gates, views, safe reset, ranking, consensus lock and FINAL lock. Stdlib only.

One copy in every skill's scripts/ (a skill's scripts are materialized into a temp dir; ADK runs them from there, so
the task repo is $PWD). State lives in <tmp>/alt_<sha1(repo)[:12]>/ (one dir per workspace so concurrent
subprocess sandboxes never share it; one container per task on the scorer behaves the same).

Six independent fresh tries on Target A (written by locator_a), no repairs, two alternating views: patcher_1/3/5 get
the full Target A packet as written; patcher_2/4/6 get the unanchored view: the file path, the imports and class
outline blocks of the packet and the existing test file paths (no TARGET code, no -k filters, no test file text).
"""
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

STAGES = ["locator_a", "patcher_1", "patcher_2", "patcher_3", "patcher_4", "patcher_5", "patcher_6", "finalizer"]
GATES = {"locator_a": None, "patcher_1": 253, "patcher_2": 167, "patcher_3": 201, "patcher_4": 230,
         "patcher_5": 247, "patcher_6": 265, "finalizer": None}  # elapsed seconds: the stage runs only below its gate
# E026: E025's gates and TAIL x1.15 (220/145/175/200/215/230 and 255 s for a 5 min cap; eval_config now 5.75 min)
VIEW = {"patcher_1": "full", "patcher_2": "outline_tests", "patcher_3": "full", "patcher_4": "outline_tests",
        "patcher_5": "full", "patcher_6": "outline_tests"}
TEST_BUDGET = {"patcher_1": 20, "patcher_2": 20, "patcher_3": 20, "patcher_4": 20, "patcher_5": 15, "patcher_6": 15}
RESERVE_CALLS = 72
CONSENSUS = 3  # this many valid candidates with the same normalized diff lock the winner (tests not required)
TAIL = 293  # no candidate test runs past this many seconds: the finalizer's window (E025: 255)
# Wall-clock gates scale with the hardware the way the harness time limit does (agent_eval --time-scale): 1.0 on
# the scorer; a Colab single-L4 probe writes its scale into its copy of this file. Test budgets are CPU time: unscaled.
TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "1.0"))
OUT_CAP = 4500  # harness output limit is 5,000 characters
# Where the per-task state dirs live. Empty (the scorer bundle): the sandbox temp dir. The Colab probe writes a fixed
# folder into its copy, because the subprocess sandbox deletes its tmp dir when the task ends (Step 1 run 1 lost them).
STATE_ROOT = ""
PROTECTED = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")


def repo() -> str:
    for c in (os.environ.get("PWD"), "/workspace"):
        if c and os.path.isdir(os.path.join(c, ".git")):
            return c
    return os.environ.get("PWD") or "/workspace"


def sdir() -> Path:
    d = Path(STATE_ROOT or tempfile.gettempdir()) / ("alt_" + hashlib.sha1(os.path.realpath(repo()).encode()).hexdigest()[:12])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read(name, default=None):
    p = sdir() / name
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return default


def _write(name, obj) -> None:
    p = sdir() / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def load() -> dict:
    st = _read("stage_state.json") or {}
    st.setdefault("skill_calls", 0)
    st.setdefault("calls_by_stage", {})
    st.setdefault("events", [])
    st.setdefault("targets", {})
    return st


def save(st: dict) -> None:
    _write("stage_state.json", st)


def baseline():
    return _read("baseline_state.json")


def git(*args, timeout=30):
    return subprocess.run(["git", *args], cwd=repo(), capture_output=True, text=True, timeout=timeout)


def untracked() -> list:
    r = git("status", "--porcelain", "--untracked-files=all")
    return sorted(l[3:].strip() for l in r.stdout.splitlines() if l.startswith("?? "))


def ensure_baseline() -> dict:
    b = baseline()
    if b is None:
        b = {"head": git("rev-parse", "HEAD").stdout.strip(), "untracked": untracked(), "task_start_ts": time.time(),
             "repo": repo()}
        _write("baseline_state.json", b)
    return b


def elapsed() -> float:
    b = baseline()
    return time.time() - b["task_start_ts"] if b else 0.0


def final():
    return _read("FINAL")


def write_final(obj) -> None:
    _write("FINAL", obj)


def safe_reset() -> None:
    """git checkout -- . and delete only untracked files absent from the baseline allowlist; edit.py's memory of the
    edits tried since the last reset goes too."""
    git("checkout", "--", ".")
    try:
        (sdir() / "edit_memory.json").unlink()
    except OSError:
        pass
    keep = set((baseline() or {}).get("untracked", []))
    for rel in untracked():
        if rel not in keep:
            try:
                os.remove(os.path.join(repo(), rel))
            except OSError:
                pass


def event(st: dict, kind: str, **kw) -> None:
    st["events"].append({"t": round(elapsed(), 1), "kind": kind, **kw})


def count_call(st: dict, script: str) -> None:
    st["skill_calls"] += 1
    s = st.get("active_stage") or "none"
    st["calls_by_stage"][s] = st["calls_by_stage"].get(s, 0) + 1
    event(st, "call", script=script, stage=s)


def locked_msg(st: dict) -> str:
    if st.get("active_stage") == "finalizer":
        return "FINAL_LOCKED — the chosen patch is applied: call submit_patch now."
    return "FINAL_LOCKED — output DONE"


def guard(st: dict, script: str):
    """For every non-enter skill call: the FINAL lock, then the stage_done short-circuit. Returns a message or None."""
    if final() is not None and script != "select_best":
        return locked_msg(st)
    stage = st.get("active_stage") or ""
    if stage.startswith("patcher") and script != "eval_candidate" and past_deadline():
        if not st.get("stage_done"):  # Step 1 run 2 (dspy-8053): a patcher ran past the tail and the cap hit
            st.update(stage_done=True, armed_stage=None)  # before the finalizer, grading a reset (empty) workspace
            event(st, "deadline", stage=stage, applied=apply_best())
        return deadline_msg(stage)
    if st.get("stage_done"):
        return (f'STAGE_COMPLETE ({st.get("active_stage")}) — DO NOT CALL TOOLS, REPLY WITH TEXT "DONE" NOW. '
                "(A new stage must call its own enter script first.)")
    return None


def past_deadline() -> bool:
    """Patching ends at the test tail (TAIL, scaled): the rest of the 5.75 minutes is the finalizer's."""
    return elapsed() >= TAIL * TIME_SCALE


def deadline_msg(stage: str) -> str:
    return (f"TIME_UP ({stage}: patching ends at {TAIL * TIME_SCALE:.0f} s; the finalizer needs the rest) — the best "
            "candidate so far is applied. Output DONE")


def valid(c: dict) -> bool:
    """A candidate select_best may apply: no syntax errors, no test or configuration files in its diff."""
    return bool(c.get("syntax_ok") and c.get("clean_files_ok"))


def all_passed(c: dict) -> bool:
    """Every existing test ran and passed (0 tests run, a timeout or a syntax error is not a pass)."""
    return bool(valid(c) and not c.get("tests_timed_out") and c.get("existing_pytest_total", 0) > 0
                and c.get("existing_pytest_passed") == c.get("existing_pytest_total"))


def failed(c: dict) -> bool:
    """pytest failed: a test failed or errored, or the candidate is broken (syntax, test/config files). 0 tests run
    is neither a pass nor a failure."""
    return bool(not valid(c) or (c.get("existing_pytest_total", 0) > 0
                                 and c.get("existing_pytest_passed", 0) < c.get("existing_pytest_total", 0)))


def share_passed(c: dict) -> float:
    t = c.get("existing_pytest_total") or 0
    return (c.get("existing_pytest_passed") or 0) / t if t and c.get("syntax_ok") else 0.0


def norm_diff(diff: str) -> str:
    """Hash of the diff without line numbers, hunk headers, blank lines and spacing differences: the file names and
    the removed and added lines, each with its whitespace collapsed."""
    out = []
    for line in diff.splitlines():
        if line.startswith("+++ "):
            out.append("F " + line[4:].strip())
        elif line.startswith(("--- ", "diff ", "index ", "@@", "\\ ")):
            continue
        elif line[:1] in ("+", "-"):
            body = " ".join(line[1:].split())
            if body:
                out.append(line[0] + body)
    return hashlib.sha1("\n".join(out).encode()).hexdigest()[:16]


def ranking(cands: list) -> list:
    """select_best's order (one definition for select_best, apply_best and the consensus lock): valid candidates by
    (1) the size of their normalized-diff group, (2) existing tests: all passed, then the highest share passed,
    (3) the smallest diff, then the earliest candidate. Returns [(candidate, group size)], best first."""
    vs = [c for c in cands if valid(c)]
    size = Counter(c["norm_diff"] for c in vs)
    vs.sort(key=lambda c: (-size[c["norm_diff"]], 0 if all_passed(c) else 1, -share_passed(c), c["diff_lines"], c["k"]))
    return [(c, size[c["norm_diff"]]) for c in vs]


def best_candidate():
    r = ranking(pool())
    return r[0][0] if r else None


def consensus():
    """(winner, group size) when CONSENSUS valid candidates made the same normalized diff (with alternating views a
    3-way group always spans both views)."""
    cands = pool()
    groups = Counter(c["norm_diff"] for c in cands if valid(c))
    if not groups or max(groups.values()) < CONSENSUS:
        return None
    c, n = ranking(cands)[0]
    return (c, n) if n >= CONSENSUS else None


def apply_best():
    """Keep the best recorded candidate in the workspace (what select_best would apply), so a time cap at any point
    after the first candidate grades it instead of a reset tree. Returns its k, or None (workspace reset)."""
    c = best_candidate()
    if c is None:
        safe_reset()
        return None
    return c["k"] if apply_candidate(c["k"]) else None


def test_set(st: dict) -> list:
    """The tests every candidate runs: Target A's (the same list for every candidate)."""
    return list(((st.get("targets") or {}).get("a") or {}).get("tests") or [])[:4]


def clip(text: str, n: int = OUT_CAP) -> str:
    return text if len(text) <= n else text[: n - 80] + f"\n[... {len(text) - n + 80} characters cut: output limit]"


def target_packet():
    p = sdir() / "target_a.md"
    return p.read_text() if p.exists() else None


def target_files(st: dict) -> list:
    out = []
    for s in ((st.get("targets") or {}).get("a") or {}).get("sites") or []:
        f = s.split("::")[0]
        if f and f not in out:
            out.append(f)
    return out


BLOCK = re.compile(r"\n\n(?=### (?:TARGET |class skeleton |Tests that eval_candidate\.py will run|\S+ \(lines 1-35\)))")


def packet_outline(packet: str) -> str:
    """The packet's imports and class outline blocks only: no TARGET code and no test block (its -k filters name the
    target)."""
    return "\n\n".join(b for b in BLOCK.split(packet)
                       if not b.startswith(("### TARGET ", "### Tests that eval_candidate.py will run")))


def test_paths(st: dict) -> list:
    """The existing test files every candidate runs, as paths (no -k filters)."""
    out = []
    for t in test_set(st):
        p = t.split()[0]
        if p not in out:
            out.append(p)
    return out


def view_text(st: dict, view: str) -> list:
    packet, files = target_packet(), target_files(st)
    if not packet or not files:
        return ["--- Packet ---", "(no packet was written: use code-nav search and read_symbol to find the code)"]
    if view == "full":
        tests = test_set(st)
        return ["--- Packet ---", packet,
                "Tests run for every candidate: " + (", ".join(tests) if tests else "none found")]
    paths = test_paths(st)
    return ["--- Packet (no target code) ---",
            "Target A file" + ("s" if len(files) > 1 else "") + ": " + ", ".join(files) + ". Find the code to change "
            "yourself: read the file's outline (the reader call with symbol set to the file path), then the code.",
            packet_outline(packet), "Existing test files: " + (", ".join(paths) if paths else "none found")]


def pool() -> list:
    out = []
    for f in sorted((sdir() / "pool").glob("cand_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        try:
            c = json.loads(f.read_text())
            c["diff"] = (sdir() / "pool" / f"{f.stem}.diff").read_text()
            c.setdefault("norm_diff", norm_diff(c["diff"]))
            out.append(c)
        except (OSError, ValueError):
            pass
    return out


def apply_candidate(k: int) -> bool:
    safe_reset()
    diff = sdir() / "pool" / f"cand_{k}.diff"
    r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(diff)], cwd=repo(), capture_output=True, text=True)
    return r.returncode == 0


def enter(stage: str) -> None:
    """A stage's mandatory first call: register it, check FINAL and the gates, reset and arm (patchers), print its
    input packet."""
    st = load()
    if final() is not None:
        st["active_stage"] = stage
        count_call(st, f"enter_{stage}")
        event(st, "final_locked", stage=stage)
        save(st)
        print(locked_msg(st))
        return
    ensure_baseline()
    if st.get("active_stage") == stage and st.get("stage_done"):
        count_call(st, f"enter_{stage}")
        save(st)
        print(f'STAGE_COMPLETE ({stage}) — DO NOT CALL TOOLS, REPLY WITH TEXT "DONE" NOW.')
        return
    st.update(active_stage=stage, stage_done=False, fix_retries=0)
    count_call(st, f"enter_{stage}")
    el, gate = elapsed(), (GATES[stage] * TIME_SCALE if GATES[stage] is not None else None)
    if gate is not None and el >= gate:
        st["stage_done"] = True
        if stage.startswith("patcher"):
            st["armed_stage"] = None
            apply_best()  # drops edits a previous stage left unrecorded
        event(st, "time_gate_skip", stage=stage, elapsed=round(el, 1), gate=gate)
        save(st)
        print(f"TIME_GATE_SKIP ({stage} at {el:.0f} s, gate {gate:.0f} s) — output DONE")
        return
    if stage.startswith("patcher") and st["skill_calls"] >= RESERVE_CALLS:
        st["stage_done"] = True
        st["armed_stage"] = None
        apply_best()
        event(st, "reserve_skip", stage=stage, calls=st["skill_calls"])
        save(st)
        print(f"RESERVE_BUDGET ({st['skill_calls']} skill calls) — output DONE")
        return
    out = []
    if stage == "locator_a":
        event(st, "enter", stage=stage, elapsed=round(el, 1))
        out.append(f"BASELINE recorded (elapsed {el:.0f} s). You are locator_a: find the code to change and write "
                   "the Target A packet with code-nav (search, read_symbol, then write_packet).")
    elif stage.startswith("patcher"):
        safe_reset()
        st["armed_stage"] = stage
        view = VIEW[stage]
        st["stage_info"] = {"stage": stage, "mode": "try", "view": view}
        event(st, "enter", stage=stage, elapsed=round(el, 1), mode="try", view=view)
        out.append(f"You are {stage}. Workspace reset to the original code.")
        out += view_text(st, view)
        out.append("Make all edits with the edit call written out in your instructions (file_path scripts/edit.py; strip "
                   "the L123: prefixes), then call eval_candidate.py once.")
    elif stage == "finalizer":
        event(st, "enter", stage=stage, elapsed=round(el, 1))
        st["armed_stage"] = None
        apply_best()  # even if select_best is never called, the workspace holds the best candidate
        cands = pool()
        out.append(f"You are the finalizer. Candidates recorded: {len(cands)}. Next: call select_best.py.")
        for c in cands:
            out.append(f"cand_{c['k']} ({c['stage']}): syntax {'ok' if c['syntax_ok'] else 'BROKEN'}, tests "
                       f"{c['existing_pytest_passed']}/{c['existing_pytest_total']}, {c['diff_lines']} lines")
        for c in cands:
            out.append(f"--- cand_{c['k']} diff ---\n{c['diff'][:700]}")
    save(st)
    print(clip("\n".join(out)))
