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
import os
import re
import subprocess
import sys
import tempfile
import time

T0 = time.time()
LIMIT = 50  # seconds for the whole script
TEST_FILE = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
SAVED = os.path.join(tempfile.gettempdir(), "run_tests_saved.diff")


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
    if not os.path.exists(SAVED):
        return
    if not git(repo, "diff", "HEAD", "--binary", binary=True).strip():
        p = subprocess.run(["git", "apply", "--binary", SAVED], cwd=repo, capture_output=True, text=True)
        print("RESTORED your edit from an interrupted run" if p.returncode == 0 else
              f"WARNING: could not restore your edit from {SAVED}: {p.stderr.strip()[:200]}")
    os.remove(SAVED)


def changed_sources(repo):
    st = git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
    files = [l[3:].strip().split(" -> ")[-1] for l in st]
    return [f for f in files if f.endswith(".py") and not TEST_FILE.search(f) and ".adk_exec_" not in f]


def edited_names(repo):
    """Functions and classes the edit touches: hunk headers of `git diff -U0` and added or removed def/class lines."""
    d = git(repo, "diff", "HEAD", "-U0")
    names = re.findall(r"^@@[^@]*@@.*?\b(?:def|class)\s+(\w+)", d, re.M)
    names += re.findall(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+(\w+)", d, re.M)
    return [n for n in dict.fromkeys(names) if len(n) >= 3 and not n.startswith("__")]


def related_tests(repo, sources, k=3):
    """Up to k test files for the edited sources, best first: named test_<module>.py, then files that use the edited
    function or class names (more uses first), then files that import the module."""
    tests = [f for f in git(repo, "ls-files", "*.py").splitlines()
             if re.search(r"(^|/)test_[^/]*\.py$|_test\.py$", f)]
    stems = []
    for src in sources:
        stem = os.path.splitext(os.path.basename(src))[0]
        stems.append(os.path.basename(os.path.dirname(src)) if stem == "__init__" else stem)
    names = edited_names(repo) if sources else []
    use = re.compile(r"\b(" + "|".join(map(re.escape, names)) + r")\b") if names else None
    imp = [re.compile(rf"^\s*(from|import)\s[\w.]*\b{re.escape(st)}\b", re.M) for st in stems]
    scored = []
    for t in tests:
        named = any(re.search(rf"(^|/)test_{re.escape(st)}\w*\.py$", t) for st in stems)
        try:
            with open(os.path.join(repo, t), encoding="utf-8", errors="replace") as f:
                text = f.read()
        except OSError:
            continue
        uses = len(use.findall(text)) if use else 0
        imports = any(p.search(text) for p in imp)
        score = 1000 * named + 10 * min(uses, 50) + imports
        if score:
            scored.append((score, t))
    return [t for _, t in sorted(scored, key=lambda x: (-x[0], x[1]))[:k]]


def pytest(repo, targets, timeout):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    cmd = [sys.executable, "-m", "pytest", "-q", "--no-header", "-rfE", "-p", "no:cacheprovider", "--maxfail=5",
           *targets]
    try:
        p = subprocess.run(cmd, cwd=repo, env=env, capture_output=True, text=True, timeout=max(1, timeout))
    except subprocess.TimeoutExpired:
        return None, [], ""
    lines = ((p.stdout or "") + (p.stderr or "")).splitlines()
    summary = next((l for l in reversed(lines) if re.search(r"\b(passed|failed|error|no tests ran)\b", l)), "")
    bad = []
    for l in lines:
        m = re.match(r"^(FAILED|ERROR) (\S+)", l)
        if m and m.group(2) not in bad:
            bad.append(m.group(2))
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


def raised_in(text, test_id, edited):
    """True if the innermost traceback location of test_id's failure ('path:line: ExcType') is an edited file."""
    locs = re.findall(r"^(\S+\.py):\d+: \w", "\n".join(first_failure(text, test_id, n=400)), re.M)
    return bool(locs) and any(locs[-1] == e or locs[-1].endswith("/" + e) for e in edited)


def baseline(repo, ids, timeout):
    """Rerun ids with the edit reverted. Returns the set that fails there, or None if it could not run."""
    diff = git(repo, "diff", "HEAD", "--binary", binary=True)
    if not diff.strip():
        return set(ids)  # nothing to revert: every failure is pre-existing
    with open(SAVED, "wb") as f:
        f.write(diff)
    tracked = [l for l in git(repo, "diff", "HEAD", "--name-only").splitlines() if l]
    try:
        subprocess.run(["git", "checkout", "HEAD", "--", *tracked], cwd=repo, capture_output=True)
        rc, bad, text = pytest(repo, ids, timeout)
    finally:
        p = subprocess.run(["git", "apply", "--binary", SAVED], cwd=repo, capture_output=True, text=True)
        if p.returncode == 0 and git(repo, "diff", "HEAD", "--binary", binary=True) == diff:
            os.remove(SAVED)
        else:
            print(f"WARNING: your edit was not restored cleanly. Run: git apply {SAVED}")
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

    rc, bad, text = pytest(repo, targets, min(args.timeout, LIMIT - 15 - (time.time() - T0)))
    summary = text.split("\n", 1)[0]
    if rc is None:
        print(f"TIMEOUT running {' '.join(targets)}. Narrow the targets to specific test functions.")
        print("VERDICT: UNKNOWN")
        return 1
    print(f"EXIT {rc}  {summary}")
    if rc == 0:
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
        print("\n".join(l[:200] for l in first_failure(text)))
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
        print("\n".join(l[:200] for l in first_failure(text, first)))
        print(f"VERDICT: FIX - {len(crash or mine)} test(s) raise an error inside the code you edited. "
              "Fix the code (never the test) and run this again.")
        return 1
    if broken:
        print("--- failure ---")
        print("\n".join(l[:200] for l in first_failure(text, broken[0])))
        print(f"VERDICT: CHECK - {len(broken)} test(s) passed before your edit and now see different behaviour. "
              "If the issue asks for exactly this new behaviour, keep your fix; otherwise fix the code.")
        return 1
    print("VERDICT: PASS (only pre-existing failures; ignore them)")
    return 0


if __name__ == "__main__":
    main()  # always exit 0: a non-zero exit makes the harness add a "Command failed" warning; VERDICT carries it
