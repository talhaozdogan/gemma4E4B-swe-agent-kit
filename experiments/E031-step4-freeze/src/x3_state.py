"""Shared state of the E028 runner (E027 with two runner fixes, user 2026-11-29): three independent rollouts of E019
per task, then select_best (user spec of 2026-11-29). Stdlib only. One copy in each skill's scripts/: check-patch logs its verdicts here; the x3-runner gates
and select_best record, reset, choose and apply.

agent.yaml is a SequentialAgent: gate_1, run_1, gate_2, run_2, gate_3, run_3, finalizer.
- gate_k records the previous run as a candidate (its diff, pytest's last-failed list, the patch checker's verdicts,
  its timings), resets the workspace to the baseline commit (git reset --hard; untracked scratch files and every
  .pytest_cache removed; virtualenvs kept) and starts run_k, unless run_k would start too late or with too few tool
  calls left: then the best candidate so far is applied and the gate submits (the harness ends the task on a submit
  followed by a text reply, so the remaining runs never start).
- run_k is E019: same tools minus submit_patch, same check-patch, same sampling; the issue text is in its
  instructions (it does not see the earlier runs or the harness's first message).
- E028: before each START the gate writes the harness's workspace layout block (its own 3-level tree command) to
  <repo>/.git/x3_layout.txt (inside git's folder, so never part of a diff) and the START line tells run_k to read
  it first: the tree is in the harness's first message, which a run never sees.
- the finalizer records run_3, select_best applies the winner, then submit_patch.
- E030 (user 2026-11-30): agent.yaml is gate_1, gate_2, gate_3, finalizer; gate_k calls run_k as a nested tool (its
  own session, never compacted, never shown another run's work). When run_k comes back as a tool error (a context
  overflow or any other exception), gate_k calls crashed_k.py before the next gate records and resets: the
  candidate is then marked crashed, kept out of the exact-diff groups and ranked below every run that finished;
  it is used only when no finished run left a valid change. A gate called again after its run already left a
  change returns ALREADY_RAN instead of resetting (the run's change stays for the next gate to record).

State lives in <tmp>/x3_<sha1(repo)[:12]>/ (one dir per workspace; concurrent subprocess sandboxes never share it).
"""
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import time
from collections import Counter
from pathlib import Path

RUNS = ("run_1", "run_2", "run_3")
# Start gates (seconds of the task's clock, scaled like the harness cap): run_k starts only before its gate and only
# with at least MIN_CALLS_LEFT tool calls left; eval_config: 10 min, 180 tool calls, 210 turns, 60 s per command.
START_BEFORE = {"run_1": None, "run_2": 330, "run_3": 390}
MIN_CALLS_LEFT = 45
EARLY_LOCK_2OF2 = False  # off by default: lock before run_3 when run_1 and run_2 made the same valid change
OUT_CAP = 4500  # harness output limit is 5,000 characters
# Wall-clock gates scale with the hardware the way the harness time limit does (agent_eval --time-scale): 1.0 on the
# scorer; a Kaggle pool copy writes its scale into this line.
TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "1.0"))
# Where the per-task state dirs live. Empty (the scorer bundle): the sandbox temp dir. A pool copy writes a fixed
# folder into its copy so the state survives the task.
STATE_ROOT = ""
PROTECTED = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|(^|/)pytest\.ini$")
VENV_NAMES = {".venv", "venv", "env", ".env", "virtualenv", ".tox", ".nox", "node_modules", "site-packages"}
SCRATCH = re.compile(r"(^|/)(\.pytest_cache|__pycache__)(/|$)|\.pyc$|\.adk_exec_")
# The harness's workspace tree (swegemma agent_runner.build_workspace_tree_command, max_lines 200), shown in its first
# message under "## Workspace Layout". The gates write the same block for the runs (see start_line).
PRUNED_TOP_DIRS = ("docs", "docs_src", "tests", "test_data", "examples", "benchmarks", "assets", "imgs", "questions",
                   "site", "g3doc", "google3")
LAYOUT_FILE = "/workspace/.git/x3_layout.txt"  # the same file as the sandbox sees it


# ---------------------------------------------------------------- paths, files, git
def repo() -> str:
    for c in (os.environ.get("PWD"), "/workspace"):
        if c and os.path.isdir(os.path.join(c, ".git")):
            return c
    return os.environ.get("PWD") or "/workspace"


def sdir() -> Path:
    d = Path(STATE_ROOT or tempfile.gettempdir()) / ("x3_" + hashlib.sha1(os.path.realpath(repo()).encode()).hexdigest()[:12])
    d.mkdir(parents=True, exist_ok=True)
    return d


def _read(name, default=None):
    try:
        return json.loads((sdir() / name).read_text())
    except (OSError, ValueError):
        return default


def _write(name, obj) -> None:
    p = sdir() / name
    tmp = p.with_suffix(p.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    tmp.replace(p)


def git(*args, timeout=60):
    return subprocess.run(["git", *args], cwd=repo(), capture_output=True, text=True, timeout=timeout)


def clip(text: str, n: int = OUT_CAP) -> str:
    return text if len(text) <= n else text[: n - 40] + "\n... (cut)"


def venv_path(rel: str) -> bool:
    """A path inside a virtualenv (or similar tool folder): never deleted by the reset."""
    parts = rel.split("/")
    if any(p in VENV_NAMES for p in parts[:-1]):
        return True
    root = repo()
    for i in range(1, len(parts)):
        if os.path.exists(os.path.join(root, *parts[:i], "pyvenv.cfg")):
            return True
    return False


def untracked() -> list:
    r = git("status", "--porcelain", "--untracked-files=all")
    return sorted(l[3:].strip().strip('"') for l in r.stdout.splitlines() if l.startswith("?? "))


def pytest_caches() -> list:
    out, root = [], repo()
    for d, dirs, _files in os.walk(root):
        rel = os.path.relpath(d, root)
        keep = []
        for x in dirs:
            if x == ".pytest_cache":
                out.append(os.path.join(d, x))
            elif x != ".git" and not venv_path(os.path.normpath(os.path.join(rel, x, "f"))):
                keep.append(x)
        dirs[:] = keep
    return sorted(out)


# ---------------------------------------------------------------- baseline, clock, state
def baseline():
    return _read("baseline.json")


def ensure_baseline(elapsed_hint=None, late=False) -> dict:
    """Written by gate_1 before run_1. late: a later gate found none (gate_1 never ran its script), so run_1 already
    worked in the workspace: the harness commits the whole start state (git add -A), so the start had no untracked
    files, and the clock starts from the elapsed time get_status reported."""
    b = baseline()
    if b is None:
        cap = 900 if late else 300
        lead = float(elapsed_hint) if isinstance(elapsed_hint, (int, float)) and 0 <= elapsed_hint <= cap else 0.0
        head = git("rev-parse", "HEAD").stdout.strip()
        b = {"head": head, "commits": git("rev-list", "--max-count=4", "HEAD").stdout.split(),
             "untracked": [] if late else [u for u in untracked() if not SCRATCH.search(u)],
             "task_start_ts": time.time() - lead, "lead_s": round(lead, 1), "late": late, "repo": repo(),
             "state_dir": sdir().name}
        _write("baseline.json", b)
    return b


def elapsed() -> float:
    b = baseline()
    return time.time() - b["task_start_ts"] if b else 0.0


def load() -> dict:
    st = _read("state.json") or {}
    st.setdefault("active", None)
    st.setdefault("runs", {})
    st.setdefault("events", [])
    st.setdefault("missing_args", {})
    return st


def save(st: dict) -> None:
    _write("state.json", st)


def event(st: dict, kind: str, **kw) -> None:
    st["events"].append({"t": round(elapsed(), 1), "kind": kind, **kw})


def final():
    return _read("FINAL")


# ---------------------------------------------------------------- reset and the change of a run
def reset() -> None:
    """Back to the baseline commit: tracked files, the index and any commit a run made (git reset --hard), untracked
    files that were not there at the start (scratch files, new files of the previous run), and every .pytest_cache
    (so one run's test failures never reach the next). Virtualenvs and the harness's .adk_exec_ wrappers stay."""
    b = baseline() or {}
    r = git("reset", "-q", "--hard", b.get("head") or "HEAD")
    if r.returncode != 0:
        git("checkout", "--", ".")
    keep = set(b.get("untracked", []))
    for rel in untracked():
        if rel in keep or ".adk_exec_" in rel or venv_path(rel):
            continue
        try:
            os.remove(os.path.join(repo(), rel))
        except OSError:
            pass
    for d in pytest_caches():
        shutil.rmtree(d, ignore_errors=True)


def change_paths() -> list:
    """Untracked files that belong to the change (new source files, stray files), not caches or wrappers."""
    keep = set((baseline() or {}).get("untracked", []))
    return [u for u in untracked() if u not in keep and not SCRATCH.search(u) and not venv_path(u)]


def workspace_diff() -> str:
    """The run's change against the baseline commit, new files included (as the harness's submit diff)."""
    head = (baseline() or {}).get("head") or "HEAD"
    new = change_paths()
    if new:
        git("add", "-N", "--", *new)
    d = git("diff", "--binary", head).stdout
    if new:
        git("reset", "-q", "--", *new)
    return d


def code_fingerprint() -> str:
    """Hash of the change without caches: tracked diff against the baseline plus the content of new files."""
    head = (baseline() or {}).get("head") or "HEAD"
    h = hashlib.sha1(subprocess.run(["git", "diff", "--binary", head], cwd=repo(), capture_output=True).stdout)
    for rel in change_paths():
        try:
            h.update(rel.encode() + Path(repo(), rel).read_bytes())
        except OSError:
            pass
    return h.hexdigest()[:16]


def split_files(diff: str) -> dict:
    fl, cur, f = {}, [], None
    for line in diff.splitlines():
        if line.startswith("diff --git"):
            if f is not None:
                fl.setdefault(f, []).extend(cur)
            m = re.match(r"diff --git a/(.*?) b/(.*)$", line)
            cur, f = [line], (m.group(2) if m else None)
            continue
        if line.startswith("+++ b/"):
            f = line[6:].strip()
        cur.append(line)
    if f is not None:
        fl.setdefault(f, []).extend(cur)
    return fl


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


def norm_code(diff: str):
    """The consensus key: norm_diff over the .py files that are not tests (None when there is no such change)."""
    fl = split_files(diff)
    keep = [l for k in sorted(fl) if k.endswith(".py") and not PROTECTED.search(k) for l in fl[k]]
    return norm_diff("\n".join(keep)) if keep else None


def last_failed() -> list:
    """Node ids pytest's own cache marks as failed or errored (collection errors included) in this run."""
    out = []
    for d in pytest_caches():
        try:
            j = json.loads(Path(d, "v", "cache", "lastfailed").read_text())
            out += [str(k) for k, v in j.items() if v]
        except (OSError, ValueError, AttributeError):
            pass
    return sorted(set(out))


# ---------------------------------------------------------------- patch checker verdicts (written by check_patch.py)
def log_check(verdict: str, problems: list) -> None:
    st = load()
    run = st.get("active") or "none"
    rec = {"t": round(elapsed(), 1), "verdict": verdict, "problems": [str(p)[:200] for p in problems[:10]],
           "fingerprint": code_fingerprint()}
    with open(sdir() / f"checks_{run}.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")


def checks(run: str) -> list:
    try:
        return [json.loads(l) for l in (sdir() / f"checks_{run}.jsonl").read_text().splitlines() if l.strip()]
    except (OSError, ValueError):
        return []


# ---------------------------------------------------------------- candidates
def record(st: dict) -> dict | None:
    """Save the active run's change as candidate k (idempotent: a recorded run is never recorded again)."""
    run = st.get("active")
    if not run or st["runs"].get(run, {}).get("recorded"):
        return None
    k = RUNS.index(run) + 1
    diff = workspace_diff()
    (sdir() / f"cand_{k}.diff").write_text(diff)
    files = sorted(split_files(diff))
    ch = checks(run)
    last = ch[-1] if ch else None
    fp = code_fingerprint()
    lf = last_failed()
    info = st["runs"].setdefault(run, {})
    end = round(elapsed(), 1)
    crashed = bool(info.get("crashed"))  # E030: set by crashed_k.py when the nested run came back as an error
    c = {"k": k, "run": run, "files": files, "nonempty": bool(diff.strip()),
         "touched_tests": any(PROTECTED.search(f) for f in files),
         "norm": (norm_code(diff) or "all:" + norm_diff(diff)) if diff.strip() else None,
         "diff_lines": sum(1 for l in diff.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---"))),
         "last_failed": lf[:50], "failed_tests": bool(lf), "checks": len(ch),
         "checker_last": last and last["verdict"], "checker_fresh": bool(last and last["fingerprint"] == fp),
         "finished": not crashed, "crashed": crashed, "error_type": info.get("error_type"),
         "start_s": info.get("start_s"), "end_s": end,
         "dur_s": round(end - info["start_s"], 1) if info.get("start_s") is not None else None,
         "calls_left_at_start": info.get("calls_left")}
    c["clean"] = bool(c["finished"] and c["checker_last"] == "OK" and c["checker_fresh"])
    _write(f"cand_{k}.json", c)
    info.update(recorded=True, end_s=end, cand=k)
    st["active"] = None
    event(st, "recorded", run=run, k=k, nonempty=c["nonempty"], failed_tests=c["failed_tests"], clean=c["clean"],
          norm=c["norm"], dur_s=c["dur_s"], crashed=crashed)
    return c


# ---------------------------------------------------------------- E030: a nested run that came back as an error
ERROR_NAME = re.compile(r"^[A-Za-z_][\w.]*$")
ERROR_WORD = re.compile(r"error|exceed|exception|timeout|cancel|interrupt|limit|fail", re.I)


def mark_crashed(k: int, error_type) -> str:
    """crashed_k.py: gate_k saw run_k's tool result with status error. Marks run_k crashed before the next gate
    records it (or, if it was already recorded, its candidate). error_type must look like an exception name (the
    overflow comes back as ContextWindowExceededError); anything else (none, ok, a sentence) records nothing."""
    run = RUNS[k - 1]
    et = str(error_type or "").strip().strip("'\"")
    if not (ERROR_NAME.match(et) and ERROR_WORD.search(et)):
        return f"NOT_FLAGGED: {et[:60]!r} is not an error name; nothing recorded. Reply with the text DONE."
    st = load()
    info = st["runs"].get(run)
    if info is None:
        return f"NOT_FLAGGED: {run} was not started; nothing recorded. Reply with the text DONE."
    info.update(crashed=True, error_type=et[:80])
    p = sdir() / f"cand_{k}.json"
    if info.get("recorded") and p.exists():  # recorded already: mark the candidate itself
        c = json.loads(p.read_text())
        c.update(crashed=True, finished=False, clean=False, error_type=et[:80])
        _write(p.name, c)
    event(st, "crashed", run=run, error_type=et[:80])
    save(st)
    return (f"FLAGGED: {run} crashed ({et[:80]}); its change will rank below every run that finished. "
            "Reply with the text DONE.")


def pool() -> list:
    out = []
    for p in sorted(sdir().glob("cand_*.json"), key=lambda p: int(p.stem.split("_")[1])):
        try:
            out.append(json.loads(p.read_text()))
        except (OSError, ValueError):
            pass
    return out


def valid(c: dict) -> bool:
    """(1) a non-empty diff that touches only non-test source files."""
    return bool(c.get("nonempty")) and not c.get("touched_tests")


def rank(cands: list):
    """The select_best hierarchy (user spec 2026-11-29):
    (1) valid: non-empty diff touching only non-test source files;
    (2) negative test filter: drop candidates whose own pytest run left failed or errored tests ("passed" and "no test
        run" count the same); if every valid candidate failed or errored, keep them all;
    (3) largest group of candidates with the exact same normalized code diff (whitespace ignored);
    (4) tiebreak: clean normal exit + last patch checker OK (on the final code), then the earliest run.
    E030 (user 2026-11-30): (0) crashed candidates (the nested run came back as an error) take no part in steps 2-4
    and are never grouped; they are ranked only when no finished run left a valid change (then: no failed tests
    first, then the earliest run, each alone). Without crashed candidates the result is E029's exactly.
    Returns ([(candidate, group size)], note)."""
    v = [c for c in cands if valid(c)]
    if not v:
        return [], "no valid candidate"
    fin = [c for c in v if not c.get("crashed")]
    cr = [c for c in v if c.get("crashed")]
    names = ", ".join("cand_%d" % c["k"] for c in cr)
    if not fin:
        order = sorted(cr, key=lambda c: (1 if c.get("failed_tests") else 0, c["k"]))
        return [(c, 1) for c in order], f"no finished valid candidate: crashed {names} only"
    ranked, note = _rank_finished(fin)
    return ranked, (note + f"; crashed {names} not used" if cr else note)


def _rank_finished(v: list):
    """E029's steps 2-4 on the valid candidates of runs that finished."""
    ok = [c for c in v if not c.get("failed_tests")]
    if ok:
        keep, note = ok, (f"test filter dropped {', '.join('cand_%d' % c['k'] for c in v if c not in ok)}"
                          if len(ok) < len(v) else "test filter dropped none")
    else:
        keep, note = v, "every valid candidate had failed tests: all kept"
    size = Counter(c["norm"] for c in keep)
    order = sorted(keep, key=lambda c: (-size[c["norm"]], 0 if c.get("clean") else 1, c["k"]))
    return [(c, size[c["norm"]]) for c in order], note


def apply_candidate(k: int) -> bool:
    reset()
    p = sdir() / f"cand_{k}.diff"
    if not p.exists() or not p.read_text().strip():
        return False
    r = git("apply", "--binary", "--whitespace=nowarn", str(p))
    if r.returncode != 0:
        reset()
        return False
    return bool(workspace_diff().strip())


def select_and_apply(st: dict, how: str) -> dict:
    """Rank the recorded candidates, apply the first that applies, write FINAL. Without a valid candidate: the
    earliest non-empty one (the harness strips test files from the submitted diff), else nothing."""
    cands = pool()
    ranked, note = rank(cands)
    order = [c for c, _ in ranked] or sorted([c for c in cands if c.get("nonempty")],
                                             key=lambda c: (bool(c.get("crashed")), c["k"]))  # E030: crashed last
    win, n = None, 0
    for c in order:
        if apply_candidate(c["k"]):
            win = c
            n = next((m for x, m in ranked if x["k"] == c["k"]), 0)
            break
    if win is None:
        reset()
    fin = {"winner": win and win["k"], "how": how, "note": note, "group_size": n, "pool": len(cands),
           "ranking": [{"k": c["k"], "group": m, "clean": c.get("clean"), "failed_tests": c.get("failed_tests"),
                        "crashed": bool(c.get("crashed"))} for c, m in ranked],
           "crashed": [c["k"] for c in cands if c.get("crashed")], "t": round(elapsed(), 1)}
    _write("FINAL", fin)
    event(st, "final", **{x: fin[x] for x in ("winner", "how", "note", "group_size", "pool")})
    return fin


def reapply_final(fin: dict) -> bool:
    """A step after FINAL (a gate that did not submit, a rerun): the workspace goes back to exactly the winner."""
    return apply_candidate(fin["winner"]) if fin.get("winner") else (reset() or True)


def describe(fin: dict) -> str:
    rows = "; ".join(f"cand_{r['k']} same change x{r['group']}{' clean' if r['clean'] else ''}"
                     f"{' failed tests' if r['failed_tests'] else ''}{' crashed' if r.get('crashed') else ''}"
                     for r in fin.get("ranking", []))
    w = f"cand_{fin['winner']}" if fin.get("winner") else "no candidate"
    return f"{w} applied ({fin['how']}; {fin['note']}). Ranking: {rows or 'none'}"


# ---------------------------------------------------------------- the layout for the runs (E028)
def tree_command(workspace_dir: str, max_lines: int = 200) -> str:
    """The harness's own command (agent_runner.build_workspace_tree_command): breadth-first, pruned, 3 levels."""
    prune = " ".join(f'-not -path "./{d}/*"' for d in PRUNED_TOP_DIRS)
    return (f"cd {shlex.quote(workspace_dir)} && find . -mindepth 1 -maxdepth 3 "
            '-not -path "./.*" -not -name ".*" '
            '-not -name "*.pyc" -not -name "__pycache__" -not -path "*/__pycache__/*" '
            '-not -path "./*.egg-info*" '
            f"{prune} "
            f"| awk -F/ '{{print NF, $0}}' | sort -n -k1,1 -k2 | head -{max_lines} "
            "| cut -d' ' -f2- | sort")


def write_layout() -> bool:
    """Write the harness's layout block to <repo>/.git/x3_layout.txt. False when there is no tree (the harness then
    shows none either) or the file cannot be written."""
    try:
        r = subprocess.run(tree_command(repo()), shell=True, capture_output=True, text=True, timeout=30)
        tree = r.stdout.strip() if r.returncode == 0 else ""
        if not tree:
            return False
        Path(repo(), ".git", "x3_layout.txt").write_text(
            "## Workspace Layout\nThe repository is located at `/workspace`. Here is the directory tree (up to 3 "
            "levels):\n```\n" + tree + "\n```\n")
        return True
    except Exception:
        return False


def start_line(run: str) -> str:
    s = f"START {run}: the repository at /workspace is the original code; fix the issue described in your instructions."
    if write_layout():
        s += f" First run this command to see the directory tree of /workspace (up to 3 levels): cat {LAYOUT_FILE}"
    return s


# ---------------------------------------------------------------- the gates
def gate(k: int, calls_left=None, elapsed_hint=None) -> str:
    """gate_k: record the previous run, then start run_k or finish early. Returns the text to print."""
    if calls_left is not None and not 0 <= calls_left <= 1000:
        calls_left = None  # not a tool-call count
    st = load()
    run = RUNS[k - 1]
    if k == 1:
        ensure_baseline(elapsed_hint)
    elif baseline() is None:
        ensure_baseline(elapsed_hint, late=True)
        st["active"] = RUNS[k - 2]
        st["runs"].setdefault(RUNS[k - 2], {"start_s": None})
        event(st, "late_baseline", gate=k)
    fin = final()
    if fin is not None:
        reapply_final(fin)
        event(st, "final_locked", gate=k)
        save(st)
        return "FINAL_LOCKED: the chosen patch is applied; the finalizer submits it. Reply with the text DONE."  # E031
    if st.get("active") == run and not st["runs"].get(run, {}).get("recorded"):
        if workspace_diff().strip() or checks(run) or st["runs"][run].get("crashed"):
            # E030: gate_k called its script again after its nested run worked: keep the run's change for the next
            # gate to record (a reset here would erase it)
            event(st, "gate_repeat_after_run", gate=k)
            save(st)
            return f"ALREADY_RAN: {run} already ran; its change is kept for the next step. Reply with the text DONE."
        reset()  # this gate was called twice: run_k starts from the original code either way
        event(st, "gate_repeat", gate=k)
        save(st)
        return start_line(run)
    if k == 1 and (st.get("active") or any(r.get("recorded") for r in st["runs"].values())):
        record(st)  # the harness re-ran the sequence (no submit happened): finish with what was recorded
        fin = select_and_apply(st, "rerun after the sequence ended without a submit")
        save(st)
        return "FINISHED_EARLY: " + describe(fin) + "\nThe finalizer submits it. Reply with the text DONE."  # E031
    record(st)
    reason = None
    if k == 3 and EARLY_LOCK_2OF2:
        c = {x["k"]: x for x in pool()}
        if 1 in c and 2 in c and valid(c[1]) and valid(c[2]) and c[1]["norm"] and c[1]["norm"] == c[2]["norm"]:
            reason = "early lock: run_1 and run_2 made the same change"
    el = elapsed()
    lim = START_BEFORE[run]
    if reason is None and lim is not None and el >= lim * TIME_SCALE:
        reason = f"{run} not started: {el:.0f} s elapsed, start gate {lim * TIME_SCALE:.0f} s"
    if reason is None and k > 1:
        if calls_left is None and not st["missing_args"].get(run):
            st["missing_args"][run] = 1
            event(st, "missing_args", gate=k)
            save(st)
            return (f"ERROR: args missing. Call get_status, then call run_skill_script with skill_name x3-runner, "
                    f"file_path scripts/gate_{k}.py and args calls_remaining set to its tool_calls_remaining number "
                    f"and elapsed_s set to its agent_elapsed_seconds number.")
        if calls_left is not None and calls_left < MIN_CALLS_LEFT:
            reason = f"{run} not started: {calls_left} tool calls left (needs {MIN_CALLS_LEFT})"
    if reason is not None:
        event(st, "skip", run=run, reason=reason, calls_left=calls_left)
        fin = select_and_apply(st, reason)
        save(st)
        return "FINISHED_EARLY: " + describe(fin) + "\nThe finalizer submits it. Reply with the text DONE."  # E031
    reset()
    st["active"] = run
    st["runs"][run] = {"start_s": round(el, 1), "calls_left": calls_left, "elapsed_hint": elapsed_hint}
    event(st, "start", run=run, calls_left=calls_left, elapsed_hint=elapsed_hint)
    save(st)
    return f"Workspace reset (state {sdir().name}, {el:.0f} s, tool calls left {calls_left}).\n" + start_line(run)


def finalize() -> str:
    st = load()
    if baseline() is None:
        ensure_baseline(late=True)
        st["active"] = "run_3"
        st["runs"].setdefault("run_3", {"start_s": None})
    fin = final()
    if fin is not None:
        reapply_final(fin)
        event(st, "final_locked", gate="finalizer")
        save(st)
        return "FINAL_LOCKED: the chosen patch is applied. Call submit_patch now, then reply with the text DONE."
    record(st)
    fin = select_and_apply(st, "after run_3")
    save(st)
    return f"APPLIED {describe(fin)}\nCall submit_patch now, then reply with the text DONE."


def parse_args(argv: list) -> tuple:
    """--calls_remaining N --elapsed_s S (run_skill_script passes args as --key value); lenient on spelling."""
    vals = {}
    i = 0
    while i < len(argv):
        a = argv[i]
        if a.startswith("--"):
            key, _, v = a[2:].partition("=")
            if not v and i + 1 < len(argv) and not argv[i + 1].startswith("--"):
                v = argv[i + 1]
                i += 1
            vals[key.replace("-", "_").lower()] = v
        i += 1

    def num(*names):
        for n in names:
            m = re.search(r"-?\d+(\.\d+)?", str(vals.get(n, "")))
            if m:
                return float(m.group(0))
        return None
    calls = num("calls_remaining", "tool_calls_remaining", "calls_left", "calls")
    el = num("elapsed_s", "agent_elapsed_seconds", "elapsed")
    return (int(calls) if calls is not None else None), el
