"""Shared state of the 'alternative' pipeline (E023): stage registry, gates, safe reset, FINAL lock. Stdlib only.

One copy in every skill's scripts/ (a skill's scripts are materialized into a temp dir; ADK runs them from there, so
the task repo is $PWD). State lives in <tmp>/alt_<sha1(repo)[:12]>/ (the spec's /tmp/; one dir per workspace so
concurrent subprocess sandboxes never share it; one container per task on the scorer behaves the same).
"""
import hashlib
import json
import os
import re
import subprocess
import tempfile
import time
from pathlib import Path

STAGES = ["locator_a", "locator_b", "patcher_1", "patcher_2", "patcher_3", "patcher_4", "patcher_5", "patcher_6",
          "finalizer"]
GATES = {"locator_a": None, "locator_b": 70, "patcher_1": 220, "patcher_2": 145, "patcher_3": 175, "patcher_4": 200,
         "patcher_5": 215, "patcher_6": 230, "finalizer": None}  # elapsed seconds: the stage runs only below its gate
TARGET = {"patcher_1": "a", "patcher_2": "b", "patcher_3": "a", "patcher_4": "b", "patcher_5": "a", "patcher_6": "b"}
FEEDBACK = {"patcher_3": 1, "patcher_4": 2}  # repair stages: the candidate whose feedback they read
TEST_BUDGET = {"patcher_1": 20, "patcher_2": 20, "patcher_3": 20, "patcher_4": 20, "patcher_5": 15, "patcher_6": 15}
RESERVE_CALLS = 72
TAIL = 255  # no candidate test runs past this many seconds: the finalizer's window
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
    """git checkout -- . and delete only untracked files absent from the baseline allowlist."""
    git("checkout", "--", ".")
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
    if final() is not None and script not in ("select_best", "choose"):
        return locked_msg(st)
    if st.get("stage_done"):
        return (f'STAGE_COMPLETE ({st.get("active_stage")}) — DO NOT CALL TOOLS, REPLY WITH TEXT "DONE" NOW. '
                "(A new stage must call its own enter script first.)")
    return None


def clip(text: str, n: int = OUT_CAP) -> str:
    return text if len(text) <= n else text[: n - 80] + f"\n[... {len(text) - n + 80} characters cut: output limit]"


def target_packet(which: str):
    """(packet text, which target was used): Target B falls back to Target A when locator_b wrote none."""
    p = sdir() / f"target_{which}.md"
    if not p.exists() and which == "b":
        p, which = sdir() / "target_a.md", "a"
    return (p.read_text() if p.exists() else None), which


def pool() -> list:
    out = []
    for f in sorted((sdir() / "pool").glob("cand_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        try:
            c = json.loads(f.read_text())
            c["diff"] = (sdir() / "pool" / f"{f.stem}.diff").read_text()
            out.append(c)
        except (OSError, ValueError):
            pass
    return out


def apply_candidate(k: int) -> bool:
    safe_reset()
    diff = sdir() / "pool" / f"cand_{k}.diff"
    r = subprocess.run(["git", "apply", "--whitespace=nowarn", str(diff)], cwd=repo(), capture_output=True, text=True)
    return r.returncode == 0


def choose(letter: str) -> None:
    """choose_<x>.py: switch the applied patch to a tied option select_best printed."""
    st = load()
    count_call(st, f"choose_{letter.lower()}")
    f = final() or {}
    opts = f.get("choosable") or {}
    if letter not in opts:
        save(st)
        print(f"No choice pending for option {letter}: the patch is applied — call submit_patch.")
        return
    k = opts[letter]
    ok = apply_candidate(k)
    f.update(winner=k, how=f"chosen {letter}", applied=ok, choosable=None)
    write_final(f)
    event(st, "final", winner=k, how=f"chosen {letter}", applied=ok)
    save(st)
    print(f"APPLIED cand_{k} (option {letter}) — call submit_patch" + ("" if ok else " (WARNING: git apply failed)"))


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
        event(st, "time_gate_skip", stage=stage, elapsed=round(el, 1), gate=gate)
        save(st)
        print(f"TIME_GATE_SKIP ({stage} at {el:.0f} s, gate {gate:.0f} s) — output DONE")
        return
    if stage.startswith("patcher") and st["skill_calls"] >= RESERVE_CALLS:
        st["stage_done"] = True
        event(st, "reserve_skip", stage=stage, calls=st["skill_calls"])
        save(st)
        print(f"RESERVE_BUDGET ({st['skill_calls']} skill calls) — output DONE")
        return
    event(st, "enter", stage=stage, elapsed=round(el, 1))
    out = []
    if stage == "locator_a":
        out.append(f"BASELINE recorded (elapsed {el:.0f} s). You are locator_a: find the code to change and write "
                   "the Target A packet with code-nav (search, read_symbol, then write_packet).")
    elif stage == "locator_b":
        a = st["targets"].get("a") or {}
        out.append("You are locator_b: write Target B, a DIFFERENT location from Target A.")
        out.append("Target A sites: " + (", ".join(a.get("sites", [])) or "(none written)"))
        runners = (st.get("search_a") or {}).get("top", [])
        if runners:
            out.append("Search results from locator_a (score, site):")
            out += [f"  {r['score']:.2f}  {r['site']}  {r.get('sig', '')[:90]}" for r in runners]
    elif stage.startswith("patcher"):
        safe_reset()
        st["armed_stage"] = stage
        packet, used = target_packet(TARGET[stage])
        out.append(f"You are {stage}. Workspace reset to the original code. Target {used.upper()}"
                   + (" (Target B was not written: using Target A)" if used != TARGET[stage] else "") + ".")
        k = FEEDBACK.get(stage)
        if k:
            fb = sdir() / f"cand_{k}_feedback.txt"
            out.append(f"--- Candidate {k} (earlier attempt on this target) and what happened ---")
            out.append(fb.read_text()[:1600] if fb.exists() else
                       f"(no candidate {k} was recorded: make a fresh attempt)")
        out.append("--- Packet ---")
        out.append(packet or "(no packet was written: use code-nav search and read_symbol to find the code)")
        out.append("Make all edits with edit_file (strip the L123: prefixes), then call eval_candidate.py once.")
    elif stage == "finalizer":
        cands = pool()
        out.append(f"You are the finalizer. Candidates recorded: {len(cands)}. Next: call select_best.py.")
        for c in cands:
            out.append(f"cand_{c['k']} ({c['stage']}, target {c['target'].upper()}): syntax "
                       f"{'ok' if c['syntax_ok'] else 'BROKEN'}, tests {c['existing_pytest_passed']}/"
                       f"{c['existing_pytest_total']}, penalty {c['degenerate_penalty']}, {c['diff_lines']} lines")
        for c in cands:
            out.append(f"--- cand_{c['k']} diff ---\n{c['diff'][:700]}")
    save(st)
    print(clip("\n".join(out)))
