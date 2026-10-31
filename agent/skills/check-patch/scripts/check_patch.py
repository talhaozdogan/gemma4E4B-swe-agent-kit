#!/usr/bin/env python3
"""Pre-submit review of the working-tree diff. Stdlib only.

Usage: python check_patch.py [--repo DIR]

Checks: empty diff, protected (test/config) files, stray files, debug output, syntax errors, large deletions, names
used on the changed lines that nothing defines, and that every edited existing module still imports (a failure
counts only when the traceback ends in an edited file; new files are only compiled). Prints OK or FIX.
"""
import argparse
import os
import re
import subprocess
import sys
import tempfile

PROTECTED = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$|"
                       r"(^|/)(pytest\.ini|tox\.ini|setup\.cfg|noxfile\.py)$|(^|/)\.github/")
DEBUG = re.compile(r"^\+(?!\+\+).*((?<![\w.])print\(|\bbreakpoint\(|\bpdb\.set_trace|\bimport pdb|\bipdb)")  # bare print only


SAVED = os.path.join(tempfile.gettempdir(), "run_tests_saved.diff")  # left by an interrupted run-tests


def find_repo(arg):
    """The task repo: --repo, else the sandbox's working directory ($PWD; skill scripts run from a temp dir), else
    /workspace (the scorer's path)."""
    for c in (arg, os.environ.get("PWD"), "/workspace"):
        if c and os.path.isdir(os.path.join(c, ".git")):
            return c
    return arg or os.environ.get("PWD") or "/workspace"


def heal(repo):
    if not os.path.exists(SAVED):
        return
    if not subprocess.run(["git", "diff", "HEAD"], cwd=repo, capture_output=True, text=True).stdout.strip():
        p = subprocess.run(["git", "apply", "--binary", SAVED], cwd=repo, capture_output=True, text=True)
        print("RESTORED your edit from an interrupted run-tests" if p.returncode == 0 else
              f"WARNING: could not restore your edit from {SAVED}")
    os.remove(SAVED)


def module_name(repo, path):
    parts = path[:-3].split("/")
    for root in ("src", "lib"):
        if parts[0] == root and len(parts) > 1 and not os.path.exists(os.path.join(repo, root, "__init__.py")):
            parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts and all(p.isidentifier() for p in parts) else None


def import_problem(repo, path, edited):
    mod = module_name(repo, path)
    if not mod:
        return None
    try:
        p = subprocess.run([sys.executable, "-c", f"import {mod}"], cwd=repo, capture_output=True, text=True,
                           timeout=20, env=dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    except subprocess.TimeoutExpired:
        return None
    if p.returncode == 0:
        return None
    frames = re.findall(r'File "([^"]+)", line (\d+)', p.stderr)
    last = p.stderr.strip().splitlines()[-1] if p.stderr.strip() else "error"
    if frames and any(frames[-1][0].endswith(e) for e in edited):
        return f"import {mod} fails in {os.path.relpath(frames[-1][0], repo)}:{frames[-1][1]}: {last[:150]}"
    return None


def changed_lines(diff_u0, path):
    out = set()
    sec = diff_u0.split(f"+++ b/{path}\n", 1)
    if len(sec) < 2:
        return out
    for a, b in re.findall(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@", sec[1].split("\ndiff --git", 1)[0], re.M):
        out.update(range(int(a), int(a) + int(b or 1)))
    return out


def undefined_names(src, lines):
    """Names read on the changed lines that nothing defines: not a builtin, not imported or assigned at module level,
    not a parameter or local of an enclosing function or class. Skips files with star imports."""
    import ast
    import builtins
    try:
        tree = ast.parse(src)
    except (SyntaxError, ValueError):
        return []
    if any(isinstance(n, ast.ImportFrom) and any(a.name == "*" for a in n.names) for n in ast.walk(tree)):
        return []

    def bound(node):  # names a node binds in its own scope (not descending into nested functions/classes)
        out, todo = set(), list(ast.iter_child_nodes(node))
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            a = node.args
            out |= {x.arg for x in a.posonlyargs + a.args + a.kwonlyargs + [a.vararg, a.kwarg] if x}
        out |= {p.name for p in getattr(node, "type_params", None) or []}
        while todo:
            n = todo.pop()
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                out.add(n.name)
                todo.extend(n.decorator_list)
                continue
            if isinstance(n, ast.Lambda):
                continue
            if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                out.add(n.id)
            elif isinstance(n, (ast.Import, ast.ImportFrom)):
                out |= {(a.asname or a.name).split(".")[0] for a in n.names}
            elif isinstance(n, (ast.Global, ast.Nonlocal)):
                out |= set(n.names)
            elif isinstance(n, ast.ExceptHandler) and n.name:
                out.add(n.name)
            elif isinstance(n, ast.MatchAs) and n.name or isinstance(n, ast.MatchStar) and n.name:
                out.add(n.name)
            elif isinstance(n, ast.MatchMapping) and n.rest:
                out.add(n.rest)
            todo.extend(ast.iter_child_nodes(n))
        return out

    known = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__path__", "__builtins__",
                                  "__loader__", "__package__", "__annotations__", "__class__", "__debug__"}
    found = []

    def visit(node, scopes):
        own = bound(node)
        scopes = scopes + [own]
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                visit(child, scopes)
            else:
                stack = [child]
                while stack:
                    n = stack.pop()
                    if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
                        visit(n, scopes)
                        continue
                    if isinstance(n, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
                        visit(n, scopes)
                        continue
                    if (isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.lineno in lines
                            and n.id not in known and not any(n.id in sc for sc in scopes)):
                        found.append((n.lineno, n.id))
                    stack.extend(ast.iter_child_nodes(n))

    visit(tree, [])
    return sorted(set(found))


def git(repo, *args):
    return subprocess.run(["git", *args], cwd=repo, capture_output=True, text=True).stdout


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=None)
    args = ap.parse_args()
    repo = find_repo(args.repo)
    heal(repo)
    problems = []

    status = git(repo, "status", "--porcelain", "--untracked-files=all").splitlines()
    changed = [l[3:].strip() for l in status if not l.startswith("??")]
    # .adk_exec_*.py is the harness's own wrapper for this script, written into the repo while it runs
    untracked = [l[3:].strip() for l in status if l.startswith("??") and ".adk_exec_" not in l]

    stat = git(repo, "diff", "HEAD", "--stat").strip()
    print("DIFF STAT")
    print(stat if stat else "  (no tracked changes)")

    if not changed and not untracked:
        problems.append("empty diff: nothing would be submitted")

    for path in changed + untracked:
        if PROTECTED.search(path):
            problems.append(f"protected file touched: {path} (grader resets tests/config; revert unless it is new source)")

    for path in untracked:
        if path.endswith((".pyc", ".log", ".orig", ".rej", ".bak")) or "__pycache__" in path or path.startswith("tmp"):
            problems.append(f"stray file: {path} (delete it; untracked files enter the patch)")
        elif not PROTECTED.search(path):
            print(f"  note: new file {path} will be included; keep only if the fix needs it")

    diff = git(repo, "diff", "HEAD", "--unified=0")
    for path in changed:  # a rewrite that dropped code still compiles and imports
        full = os.path.join(repo, path)
        if path.endswith(".py") and os.path.isfile(full) and not PROTECTED.search(path):
            before = git(repo, "show", f"HEAD:{path}").count("\n")
            with open(full, encoding="utf-8", errors="replace") as f:
                after = f.read().count("\n")
            if before - after >= 40 and after < 0.6 * before:  # human refactors in 397 files: at most 29% shorter
                problems.append(f"large deletion in {path}: {before} -> {after} lines. If you did not mean to delete "
                                f"code, restore it (git checkout -- {path}) and redo the change with edit_file")
    current = None
    for line in diff.splitlines():
        if line.startswith("+++ b/"):
            current = line[6:]
        elif DEBUG.search(line) and current and not PROTECTED.search(current):
            problems.append(f"debug output added in {current}: {line[1:].strip()[:100]}")

    for path in changed + untracked:
        full = os.path.join(repo, path)
        if path.endswith(".py") and os.path.isfile(full):
            try:
                with open(full, encoding="utf-8", errors="replace") as f:
                    compile(f.read(), path, "exec")
            except SyntaxError as e:
                problems.append(f"syntax error in {path}:{e.lineno}: {e.msg}")
                continue
            if not PROTECTED.search(path):
                with open(full, encoding="utf-8", errors="replace") as f:
                    src = f.read()
                lines = changed_lines(diff, path) if path in changed else set(range(1, src.count("\n") + 2))
                for ln, name in undefined_names(src, lines)[:3]:
                    problems.append(f"undefined name {name!r} in {path}:{ln} (missing import or typo?)")
            if path in changed and not PROTECTED.search(path):  # new files (examples, scripts) may not import by design
                prob = import_problem(repo, path, changed + untracked)
                if prob:
                    problems.append(prob)

    if problems:
        print("\nPROBLEMS")
        for p in problems[:20]:
            print("  - " + p)
        print("\nFIX")
        return 1
    print("\nOK")
    return 0


if __name__ == "__main__":
    main()  # always exit 0: a non-zero exit makes the harness add a "Command failed" warning; OK/FIX carries it
