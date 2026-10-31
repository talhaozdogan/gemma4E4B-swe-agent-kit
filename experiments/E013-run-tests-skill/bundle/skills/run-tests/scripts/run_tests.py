#!/usr/bin/env python3
"""Run targeted pytest, compare failures with the original code, print a verdict. Stdlib only.

Usage: python run_tests.py [--targets "tests/test_a.py tests/test_b.py::test_x"] [--timeout SECONDS] [--repo DIR]

Without targets it picks up to 3 test files related to the edited source files. When tests fail, it reruns the
failing ones on the original code (edit reverted from a saved diff, then restored and checked) and classifies each:
passes on the original and fails with the edit = broken by the edit: VERDICT: FIX if the error is raised inside an
edited file, VERDICT: CHECK if the test now sees different behaviour (assertion or error in test code, which is also
what an intended behaviour change looks like); fails on both = pre-existing.
The whole run stays under ~50 s (the scorer's per-command limit is 60 s). A saved diff left by an interrupted run is
re-applied at the start of the next run.
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

T0 = time.time()
LIMIT = 50  # seconds for the whole script
TEST_FILE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")



def state_file(repo, kind):
    """Per-repo file in the temp dir (concurrent sandboxes can share /tmp): kind 'saved' (the edit while it is
    reverted) or 'stamp' (diff fingerprint and verdict of the last run-tests)."""
    key = hashlib.sha1(os.path.realpath(repo).encode()).hexdigest()[:12]
    return os.path.join(tempfile.gettempdir(), f"run_tests_{kind}_{key}")


def fingerprint(repo):
    """Hash of the working-tree change: tracked diff plus untracked files (not the harness's .adk_exec_ wrappers)."""
    h = hashlib.sha1(subprocess.run(["git", "diff", "HEAD", "--binary"], cwd=repo, capture_output=True).stdout)
    st = subprocess.run(["git", "status", "--porcelain", "--untracked-files=all"], cwd=repo, capture_output=True,
                        text=True).stdout
    for l in sorted(st.splitlines()):
        if l.startswith("??") and ".adk_exec_" not in l:
            try:
                with open(os.path.join(repo, l[3:].strip()), "rb") as f:
                    h.update(l.encode() + f.read())
            except OSError:
                pass
    return h.hexdigest()

def find_repo(arg):
    """The task repo: --repo, else the sandbox's working directory ($PWD; skill scripts run from a temp dir), else
    /workspace (the scorer's path)."""
    for c in (arg, os.environ.get("PWD"), "/workspace"):
        if c and os.path.isdir(os.path.join(c, ".git")):
            return c
    return arg or os.environ.get("PWD") or "/workspace"


def git(repo, *args, binary=False):
    p = subprocess.run(["git", *args], cwd=repo, capture_output=True, text=not binary)
    return p.stdout


def heal(repo):
    """Re-apply the edit if an earlier run was interrupted while it was reverted."""
    saved = state_file(repo, "saved")
    if not os.path.exists(saved):
        return
    if not git(repo, "diff", "HEAD", "--binary", binary=True).strip():
        p = subprocess.run(["git", "apply", "--binary", saved], cwd=repo, capture_output=True, text=True)
        print("RESTORED your edit from an interrupted run" if p.returncode == 0 else
              f"WARNING: could not restore your edit from {saved}: {p.stderr.strip()[:200]}")
    os.remove(saved)


def changed_sources(repo):
    st = git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
    files = [l[3:].strip().split(" -> ")[-1] for l in st]
    return [f for f in files if f.endswith(".py") and not TEST_FILE.search(f) and ".adk_exec_" not in f]


def read(repo, path):
    try:
        with open(os.path.join(repo, path), encoding="utf-8", errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def changed_lines(repo, path):
    """New-side line numbers the edit touches (a pure deletion counts as the line where it happened)."""
    out = set()
    for a, b in re.findall(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", git(repo, "diff", "HEAD", "-U0", "--", path), re.M):
        out.update(range(int(a), int(a) + max(int(b or 1), 1)))
    return out


def edited_names(repo, sources):
    """Innermost function or class around each edited line, the class around a method, and module-level names the
    edit assigns (from the parsed file, so docstring examples do not count)."""
    import ast
    names = []
    for src in sources:
        lines = changed_lines(repo, src)
        try:
            tree = ast.parse(read(repo, src))
        except (SyntaxError, ValueError):
            continue
        for node in ast.walk(tree):
            span = set(range(node.lineno, (getattr(node, "end_lineno", None) or node.lineno) + 1)) \
                if hasattr(node, "lineno") else set()
            if not span & lines:
                continue
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
            elif isinstance(node, (ast.Assign, ast.AnnAssign)) and node in tree.body:
                for t in (node.targets if isinstance(node, ast.Assign) else [node.target]):
                    names += [n.id for n in ast.walk(t) if isinstance(n, ast.Name)]
    return [n for n in dict.fromkeys(names) if len(n) >= 3 and not n.startswith("__")]


def module_of(src):
    parts = os.path.splitext(src)[0].split("/")
    parts = parts[1:] if parts[0] in ("src", "lib") else parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def keys_of(src):
    """Words a test file name may carry for src, with weights: the module name, then its package directory."""
    parts = os.path.splitext(src)[0].split("/")
    parts = [p.lstrip("_").lower() for p in (parts[1:] if parts[0] in ("src", "lib") else parts) if p != "__init__"]
    keys = [(parts[-1], 1.0)] + ([(parts[-2], 0.6)] if len(parts) > 2 else [])  # never the top package alone
    return [(k, w) for k, w in keys if len(k) >= 2]


def key_match(test, key):
    words = re.sub(r"^test_|_test$", "", os.path.splitext(os.path.basename(test))[0].lower())
    stem = key[:-3] + "y" if key.endswith("ies") else key[:-1] if key.endswith("s") and len(key) > 4 else key
    if words in (key, stem):
        return 1.5
    return 1.0 if re.search(rf"(^|_){re.escape(stem)}s?(_|$)", words) else 0.0


def idf(n, df):
    return math.log((n + 1) / (df + 1))


def score_tests(tests, texts, sources, names, weight=1.0):
    """Test file -> score: named after a source (rare names count more), uses of the edited names (rare names count
    more), imports of a source module."""
    mods = [m for m in map(module_of, sources) if m]
    imp = [re.compile(rf"^\s*(from\s+{re.escape(m)}\s+import|import\s+{re.escape(m)}\b|from\s+"
                      rf"{re.escape(m.rpartition('.')[0])}\s+import\s[^\n]*\b{re.escape(m.rpartition('.')[2])}\b)",
                      re.M) for m in mods]
    use = {n: re.compile(rf"\b{re.escape(n)}\b") for n in names}
    name_idf = {n: idf(len(tests), sum(1 for t in tests if p.search(texts[t]))) for n, p in use.items()}
    keys = {}
    for s in sources:
        for k, w in keys_of(s):
            keys[k] = max(keys.get(k, 0), w)
    key_idf = {k: idf(len(tests), sum(1 for t in tests if key_match(t, k))) for k in keys}
    out = {}
    for t in tests:
        named = sum(w * key_match(t, k) * key_idf[k] for k, w in keys.items())
        uses = sum((1 + math.log(c)) * name_idf[n] for n, p in use.items() if (c := len(p.findall(texts[t]))))
        sc = weight * (4 * named + uses + 2 * any(p.search(texts[t]) for p in imp))
        if sc > 0.1:
            out[t] = sc
    return out


def related_tests(repo, sources, k=3):
    """Up to k test files for the edited sources, best first: file named after the module or its package, tests that
    use the edited functions/classes, tests that import the module (rare names count more); plus, at lower weight,
    the same for the source files that call the edited names or import the module (one hop)."""
    files = git(repo, "ls-files", "*.py").splitlines()
    tests = [f for f in files if re.search(r"(^|/)test_[^/]*\.py$|_test\.py$", f)]
    if not sources or not tests:
        return []
    texts = {t: read(repo, t) for t in tests}
    names = edited_names(repo, sources)
    scored = score_tests(tests, texts, sources, names)
    words = names + [m.rpartition(".")[2] for m in map(module_of, sources) if m]
    if words:
        pat = re.compile(r"\b(" + "|".join(map(re.escape, words)) + r")\b")
        users = [f for f in files if f not in texts and f not in sources and not TEST_FILE.search(f)
                 and pat.search(read(repo, f))][:15]
        for t, sc in score_tests(tests, texts, users, [], weight=0.3).items():
            scored[t] = scored.get(t, 0) + sc
    return [t for t, _ in sorted(scored.items(), key=lambda x: (-x[1], x[0]))[:k]]


TRACER = r"""
import json, os, sys, threading
_cfg = json.load(open(os.environ["RUN_TESTS_TRACE"]))
_want = {os.path.realpath(f): set(v) for f, v in _cfg["lines"].items()}
_hit = {f: set() for f in _want}
_memo = {}
def _key(fn):
    k = _memo.get(fn, 0)
    if k == 0:
        k = _memo[fn] = os.path.realpath(fn) if os.path.realpath(fn) in _want else None
    return k
_mon = getattr(sys, "monitoring", None)
_tool = None
if _mon:  # Python 3.12+: each line reports once, then is switched off (near-zero overhead)
    for t in (_mon.COVERAGE_ID, 3, 4):
        try:
            _mon.use_tool_id(t, "run-tests")
            _tool = t
            break
        except ValueError:
            pass
if _tool is not None:
    def _line(code, line):
        k = _key(code.co_filename)
        if k is not None and line in _want[k]:
            _hit[k].add(line)
        return _mon.DISABLE
    _mon.register_callback(_tool, _mon.events.LINE, _line)
    _mon.set_events(_tool, _mon.events.LINE)
else:
    def _global(frame, event, arg):
        k = _key(frame.f_code.co_filename)
        if k is None:
            return None
        want, hit = _want[k], _hit[k]
        def _local(frame, event, arg):
            if event == "line" and frame.f_lineno in want:
                hit.add(frame.f_lineno)
            return _local
        return _local
    sys.settrace(_global)
    threading.settrace(_global)
def pytest_unconfigure(config):
    if _tool is not None:
        ok = _mon.get_tool(_tool) == "run-tests"
        _mon.set_events(_tool, 0)
    else:
        ok = sys.gettrace() is _global
        sys.settrace(None)
    with open(_cfg["out"], "w") as f:
        json.dump({"ok": ok, "hit": {k: sorted(v) for k, v in _hit.items()}}, f)
"""


def executable_changed(repo, sources):
    """{file: changed lines that hold executable statements} (not def/class headers or docstrings)."""
    import ast
    out = {}
    for src in sources:
        changed = changed_lines(repo, src) if src in git(repo, "diff", "HEAD", "--name-only").split() else None
        try:
            tree = ast.parse(read(repo, src))
        except (SyntaxError, ValueError):
            continue
        lines = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.stmt) or isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef,
                                                                   ast.ClassDef, ast.Import, ast.ImportFrom)):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
                continue
            compound = any(isinstance(v, list) and v and isinstance(v[0], ast.stmt) for v in vars(node).values())
            lines.update([node.lineno] if compound else range(node.lineno, (node.end_lineno or node.lineno) + 1))
        lines = lines if changed is None else lines & changed  # a new file: all of it
        if lines:
            out[os.path.join(repo, src)] = sorted(lines)
    return out


def pytest(repo, targets, timeout, trace=None):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-rfE", "-p", "no:cacheprovider", "--maxfail=5",
           "--continue-on-collection-errors",
           *targets]
    if trace:
        d = tempfile.mkdtemp(prefix="run_tests_trace_")
        with open(os.path.join(d, "run_tests_tracer.py"), "w") as f:
            f.write(TRACER)
        with open(os.path.join(d, "in.json"), "w") as f:
            json.dump({"lines": trace, "out": os.path.join(d, "out.json")}, f)
        env.update(RUN_TESTS_TRACE=os.path.join(d, "in.json"),
                   PYTHONPATH=os.pathsep.join([d] + [p for p in [env.get("PYTHONPATH")] if p]))
        cmd[4:4] = ["-p", "run_tests_tracer"]
    try:
        p = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=max(1, timeout))
    except subprocess.TimeoutExpired:
        if trace:
            shutil.rmtree(d, ignore_errors=True)
        return None, [], ""
    lines = ((p.stdout or "") + (p.stderr or "")).splitlines()
    summary = next((l for l in reversed(lines) if re.search(r"\b(passed|failed|errors?|no tests ran)\b", l)), "")
    bad = []
    for l in lines:
        m = re.match(r"^(FAILED|ERROR) (\S+)", l)
        if m and m.group(2) not in bad:
            bad.append(m.group(2))
    if trace:
        try:
            with open(os.path.join(d, "out.json")) as f:
                trace["result"] = json.load(f)
        except (OSError, ValueError):
            pass
        shutil.rmtree(d, ignore_errors=True)
    return p.returncode, bad, "\n".join([summary.strip("= ")] + lines)


def first_failure(text, test_id=None, n=22):
    """The traceback section of test_id (pytest's '____ name ____' header), else the first section."""
    lines = text.splitlines()
    heads = [i for i, l in enumerate(lines) if re.match(r"^_{3,} \S.* _{3,}$", l)]  # not the '_ _ _' frame separators
    name = test_id.split("::")[-1] if test_id else None
    start = next((i for i in heads if name and f" {name} " in lines[i]), heads[0] if heads else None)
    if start is None:
        return lines[-n:]
    end = next((i for i in heads + [len(lines)] if i > start), len(lines))
    end = min(end, next((i for i, l in enumerate(lines) if i > start and l.startswith("=")), end))
    return lines[start:min(end, start + n)]


def show(repo, text, test_id=None, n=24):
    """The failure of test_id for the reader: frames outside the repo (pytest, importlib, site-packages) dropped,
    repo paths made relative."""
    out, keep = [], True
    for l in first_failure(text, test_id, n=400):
        l = l.replace(repo.rstrip("/") + "/", "")
        m = re.match(r"^(\S+):\d+: in ", l)
        if m:
            keep = not (m.group(1).startswith(("/", "<")) or "site-packages" in m.group(1))
        if keep and l.strip() not in ("???", ""):
            out.append(l[:220])
    if len(out) > n:  # the error lines ('E ...') and the failing location come last: keep the head and the tail
        out = out[:5] + ["    ..."] + out[-(n - 6):]
    return "\n".join(out)


def raised_in(text, test_id, edited):
    """True if the innermost traceback location of test_id's failure ('path:line: ExcType') is an edited file."""
    locs = re.findall(r'^(\S+\.py):\d+: \w|^E\s+File "([^"]+\.py)", line \d+',
                      "\n".join(first_failure(text, test_id, n=400)), re.M)  # the second form: SyntaxError
    last = next((a or b for a, b in reversed(locs)), "")
    return bool(last) and any(last == e or last.endswith("/" + e) for e in edited)


def coverage_note(repo, trace):
    """One line on whether the tests ran the lines you changed, or None if that is unknown."""
    res = trace.pop("result", None)
    if not trace or not res or not res.get("ok"):
        return None
    want = {f: set(v) for f, v in trace.items()}
    hit = {os.path.realpath(f): set(res["hit"].get(os.path.realpath(f), [])) for f in want}
    n = sum(map(len, want.values()))
    h = sum(len(hit[os.path.realpath(f)] & v) for f, v in want.items())
    if h == 0:
        where = ", ".join(f"{os.path.relpath(f, repo)}:{min(v)}" for f, v in list(want.items())[:3])
        return (f"NOT RUN: these tests never executed the {n} line(s) you changed ({where}), so passing says nothing "
                "about your fix. Run a test that calls your changed code (pass targets), or reproduce the issue "
                "with a short script in /tmp.")
    return f"your changed lines run by these tests: {h} of {n}"


def baseline(repo, ids, timeout):
    """Rerun ids with the edit reverted. Returns the set that fails there, or None if it could not run."""
    diff = git(repo, "diff", "HEAD", "--binary", binary=True)
    if not diff.strip():
        return set(ids)  # nothing to revert: every failure is pre-existing
    saved = state_file(repo, "saved")
    with open(saved, "wb") as f:
        f.write(diff)
    tracked = [l for l in git(repo, "diff", "HEAD", "--name-only").splitlines() if l]
    try:
        subprocess.run(["git", "checkout", "HEAD", "--", *tracked], cwd=repo, capture_output=True)
        rc, bad, text = pytest(repo, ids, timeout)
    finally:
        p = subprocess.run(["git", "apply", "--binary", saved], cwd=repo, capture_output=True, text=True)
        if p.returncode == 0 and git(repo, "diff", "HEAD", "--binary", binary=True) == diff:
            os.remove(saved)
        else:
            print(f"WARNING: your edit was not restored cleanly. Run: git apply {saved}")
    if rc is None:
        return None
    if rc in (4, 5):  # not collectable on the original code: the test is new
        return set()
    return set(bad) | ({i for i in ids if i.split("::")[0] in {b.split("::")[0] for b in bad if "::" not in b}})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("targets", nargs="*")
    ap.add_argument("--targets", dest="targets_str", default="", help="space-separated test files or node IDs")
    ap.add_argument("--timeout", type=int, default=30)
    ap.add_argument("--repo", default=None)
    args = ap.parse_args()
    repo = find_repo(args.repo)
    heal(repo)
    targets = [*args.targets, *args.targets_str.split()]
    auto = not targets
    if auto:
        targets = related_tests(repo, changed_sources(repo))
        if not targets:
            print("NO TARGETS: no edited source file with a matching test file. Pass targets, e.g. "
                  "targets=tests/test_x.py::test_y (find them with: grep -rl NAME tests | head -5).")
            return 2
        print("targets (auto, from your edited files): " + " ".join(targets))

    trace = executable_changed(repo, changed_sources(repo))
    budget = min(args.timeout, LIMIT - 15 - (time.time() - T0))
    rc, bad, text = pytest(repo, targets, min(budget, 22) if len(targets) > 1 else budget, trace=trace)
    if rc is None and len(targets) > 1:  # one slow file (e.g. network tests offline): keep the best-ranked one
        print(f"TIMEOUT running {' '.join(targets)}; running {targets[0]} alone")
        targets = targets[:1]
        rc, bad, text = pytest(repo, targets, min(args.timeout, LIMIT - 18 - (time.time() - T0)), trace=trace)
    summary = text.split("\n", 1)[0]
    note = coverage_note(repo, trace)
    if rc is None:
        print(f"TIMEOUT running {' '.join(targets)}. Narrow the targets to specific test functions.")
        print("VERDICT: UNKNOWN")
        return 1
    print(f"EXIT {rc}  {summary}")
    if rc == 0:
        if note:
            print(note)
        print("VERDICT: PASS")
        return 0
    if rc in (4, 5) or not bad:
        sug = related_tests(repo, changed_sources(repo))
        print("The command was wrong, not the code (no tests collected or path not found).")
        if sug and not auto:
            print("Related test files for your edit: " + " ".join(sug))
        print("VERDICT: WRONG TARGET")
        return 1

    new_files = {l[3:].strip() for l in git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
                 if l.startswith("??")}
    mine = [i for i in bad[:5] if i.split("::")[0] in new_files]  # tests in files the agent created
    old = [i for i in bad[:5] if i not in mine]
    left = LIMIT - (time.time() - T0)
    before = (baseline(repo, old, min(20, left - 5)) if old else set()) if left > 12 else None
    if before is None:
        for l in bad[:8]:
            print("  failed: " + l[:180])
        print("(no time to compare with the original code)")
        print("--- first failure ---")
        print(show(repo, text))
        print("VERDICT: UNKNOWN (read the failure: is it about your change?)")
        return 1
    broken = [i for i in old if i not in before] + mine
    edited = set(changed_sources(repo))
    crash = [i for i in broken if raised_in(text, i, edited)]  # exception raised inside a file you edited
    for i in bad[:8]:
        tag = "FAILS (in a test file you created)" if i in mine else "CRASH IN YOUR CODE" if i in crash else \
            "CHANGED (passed before your edit)" if i in broken else \
            "pre-existing (fails on the original code too)" if i in before else "not compared"
        print(f"  {tag}: {i[:160]}")
    if crash or mine:
        first = (crash or mine)[0]
        print("--- failure ---")
        print(show(repo, text, first))
        print(f"VERDICT: FIX - {len(crash or mine)} test(s) raise an error inside the code you edited. "
              "Fix the code (never the test) and run this again.")
        return 1
    if broken:
        print("--- failure ---")
        print(show(repo, text, broken[0]))
        print(f"VERDICT: CHECK - {len(broken)} test(s) passed before your edit and now see different behaviour. "
              "If the issue asks for exactly this new behaviour, keep your fix; otherwise fix the code.")
        return 1
    if not re.search(r"\d+ passed", summary):
        sug = [t for t in related_tests(repo, changed_sources(repo), k=6) if t not in targets][:3]
        print("No test in these targets could run, on the original code either (broken test file or environment), "
              "so they say nothing about your edit.")
        if sug:
            print("Other related test files: " + " ".join(sug))
        print("VERDICT: WRONG TARGET")
        return 1
    if note:
        print(note)
    print("VERDICT: PASS (only pre-existing failures; ignore them)")
    return 0


if __name__ == "__main__":
    import contextlib
    import io
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        main()
    out = buf.getvalue()
    print(out, end="")
    v = re.findall(r"VERDICT: (PASS|FIX|CHECK|WRONG TARGET|UNKNOWN)", out)
    try:  # check-patch reads this: did the code change after the last run-tests, and what did it say?
        r = find_repo(None if "--repo" not in sys.argv else sys.argv[sys.argv.index("--repo") + 1])
        with open(state_file(r, "stamp"), "w") as f:
            json.dump({"fingerprint": fingerprint(r), "verdict": v[-1] if v else "NO TARGETS"}, f)
    except (OSError, ValueError, IndexError):
        pass
    # always exit 0: a non-zero exit makes the harness add a "Command failed" warning; VERDICT carries it
