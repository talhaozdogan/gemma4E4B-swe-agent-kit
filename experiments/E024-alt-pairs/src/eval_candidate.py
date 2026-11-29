#!/usr/bin/env python3
"""eval_candidate (E024, patch-harness): record the active patcher's edits as one candidate. Zero args.

FINAL lock and armed_stage check; empty or test/config diffs and syntax errors return FIX (up to 2 per stage, edits
undone, no candidate slot used); then one batched pytest run of Target A's tests (stage budget, clamped so nothing
runs past 255 s), degenerate-edit penalty and AST fingerprint (logged), normalized diff, cand_<k>.diff/.json and
feedback, then the best candidate is applied, or, when CONSENSUS candidates pass all existing tests with the same
normalized diff, the winner is applied and locked in FINAL (the remaining stages are skipped). RECORDED.
"""
import ast
import builtins
import hashlib
import json
import os
import py_compile
import re
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import alt_state as S  # noqa: E402

HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")


def parse_diff(diff):
    """[{file, old_start, old_len, new_start, new_len, removed, added, added_lines}] per hunk."""
    out, cur, f, new_no = [], None, None, 0
    for line in diff.splitlines():
        if line.startswith("+++ "):
            f = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@"):
            m = HUNK.match(line)
            if m and f:
                cur = {"file": f, "old_start": int(m.group(1)), "old_len": int(m.group(2) or 1),
                       "new_start": int(m.group(3)), "new_len": int(m.group(4) or 1), "removed": [], "added": [],
                       "added_lines": []}
                out.append(cur)
                new_no = cur["new_start"]
        elif cur is not None and not line.startswith(("---", "diff ", "index ")):
            if line.startswith("+"):
                cur["added"].append(line[1:])
                cur["added_lines"].append(new_no)
                new_no += 1
            elif line.startswith("-"):
                cur["removed"].append(line[1:])
            else:
                new_no += 1
    return out


def bound_names(tree):
    names = set(dir(builtins)) | {"__file__", "__name__", "__doc__", "__spec__", "__package__", "__path__",
                                  "__builtins__", "__loader__", "__class__", "__debug__"}
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(n.name)
        elif isinstance(n, ast.arg):
            names.add(n.arg)
        elif isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
            names.add(n.id)
        elif isinstance(n, (ast.Import, ast.ImportFrom)):
            names.update((a.asname or a.name).split(".")[0] for a in n.names)
        elif isinstance(n, (ast.Global, ast.Nonlocal)):
            names.update(n.names)
        elif isinstance(n, ast.ExceptHandler) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.MatchAs) and n.name:
            names.add(n.name)
        elif isinstance(n, ast.MatchStar) and n.name:
            names.add(n.name)
    return names


def syntax_errors(repo, hunks):
    errs = []
    added = {}
    for h in hunks:
        added.setdefault(h["file"], set()).update(h["added_lines"])
    for f, lines in added.items():
        if not f.endswith(".py") or not os.path.exists(os.path.join(repo, f)):
            continue
        src = open(os.path.join(repo, f), encoding="utf-8", errors="replace").read()
        try:
            tree = ast.parse(src)
        except SyntaxError as e:
            errs.append(f"{f}:{e.lineno}: SyntaxError: {e.msg}")
            continue
        try:
            with tempfile.TemporaryDirectory() as td:
                py_compile.compile(os.path.join(repo, f), cfile=os.path.join(td, "x.pyc"), doraise=True)
        except py_compile.PyCompileError as e:
            errs.append(f"{f}: compile error: {str(e)[:200]}")
            continue
        known = bound_names(tree)
        if "*" in known:  # a star import defines unknown names
            continue
        for n in ast.walk(tree):
            if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load) and n.lineno in lines and n.id not in known:
                errs.append(f"{f}:{n.lineno}: undefined name '{n.id}'")
    return errs[:6]


def _pytest(repo, files, k, budget):
    cmd = [sys.executable, "-m", "pytest", "-q", "--maxfail=3", "-p", "no:cacheprovider", *files] + (["-k", k] if k else [])
    t0, timed_out = time.time(), False
    try:
        r = subprocess.run(cmd, cwd=repo, capture_output=True, text=True, timeout=max(1.0, budget))
        out = (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired as e:
        timed_out = True
        out = ((e.stdout or b"").decode("utf-8", "replace") if isinstance(e.stdout, bytes) else (e.stdout or "")) + \
              ((e.stderr or b"").decode("utf-8", "replace") if isinstance(e.stderr, bytes) else (e.stderr or ""))
    counts = {k2: int(n) for n, k2 in re.findall(r"(\d+) (passed|failed|errors?)\b", out[-2000:])}
    passed = counts.get("passed", 0)
    total = passed + counts.get("failed", 0) + counts.get("error", 0) + counts.get("errors", 0)
    if timed_out or not counts:  # progress characters of -q output
        prog = "".join(l.split(" [")[0] for l in out.splitlines() if re.fullmatch(r"[.FEsxX]+(\s+\[\s*\d+%\])?", l.strip()))
        passed, total = prog.count("."), prog.count(".") + prog.count("F") + prog.count("E")
    return {"passed": passed, "total": total, "timed_out": timed_out, "tail": out[-1500:], "cmd": " ".join(cmd[3:])}


def run_tests(repo, tests, budget):
    """The packet test entries ('file' or 'file -k name'), within one shared budget. Files without a filter run in one
    batch; a file with -k runs on its own, because pytest applies -k to every file on the command line (Step 1 run 2:
    'test_application.py -k get_default_logging_config' plus test_configurable.py selected nothing: 0/0). A -k that
    selects nothing falls back to the whole file."""
    entries = []
    for t in tests:
        parts = t.split()
        if parts:
            k = parts[parts.index("-k") + 1] if "-k" in parts and parts.index("-k") + 1 < len(parts) else None
            entries.append((parts[0], k))
    if not entries:
        return {"passed": 0, "total": 0, "timed_out": False, "seconds": 0.0, "tail": "(no tests listed in the packets)"}
    plain = [f for f, k in entries if not k]
    runs = ([(plain, None)] if plain else []) + [([f], k) for f, k in entries if k]
    t0, passed, total, timed_out, tails, cmds = time.time(), 0, 0, False, [], []
    for files, k in runs:
        left = budget - (time.time() - t0)
        if left < 1:
            timed_out = True
            break
        r = _pytest(repo, files, k, left)
        if k and r["total"] == 0 and not r["timed_out"] and budget - (time.time() - t0) >= 1:
            r = _pytest(repo, files, None, budget - (time.time() - t0))
        passed, total, timed_out = passed + r["passed"], total + r["total"], timed_out or r["timed_out"]
        tails.append(r["tail"])
        cmds.append(r["cmd"])
    return {"passed": passed, "total": total, "timed_out": timed_out, "seconds": round(time.time() - t0, 1),
            "tail": "\n".join(tails)[-1500:], "cmd": " ; ".join(cmds)}


def degenerate(hunks, spans):
    pen, why = 0, []
    for h in hunks:
        rem = [l.strip() for l in h["removed"] if l.strip() and not l.strip().startswith("#")]
        add = [l.strip() for l in h["added"] if l.strip() and not l.strip().startswith("#")]
        if any(re.match(r"(raise|assert)\b", l) for l in rem) and not any(re.match(r"(raise|assert)\b", l) for l in add):
            pen += 1
            why.append(f"{h['file']}:{h['old_start']} removes raise/assert")
        if add and all(re.fullmatch(r"pass|return( None)?", l) for l in add) and len(rem) >= 2:
            pen += 1
            why.append(f"{h['file']}:{h['old_start']} body replaced by pass/return None")
        inside = any(rel == h["file"] and h["old_start"] <= b and h["old_start"] + max(h["old_len"], 1) - 1 >= a
                     for rel, a, b in spans.values())
        if spans and not inside:
            pen += 1
            why.append(f"{h['file']}:{h['old_start']} outside the localized symbols")
    return pen, why


def fingerprint(repo, hunks):
    dumps = []
    by_file = {}
    for h in hunks:
        by_file.setdefault(h["file"], set()).update(h["added_lines"] or [h["new_start"]])
    for f, lines in by_file.items():
        try:
            tree = ast.parse(open(os.path.join(repo, f), encoding="utf-8", errors="replace").read())
        except (SyntaxError, OSError, ValueError):
            continue
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and any(n.lineno <= x <= n.end_lineno for x in lines):
                body = n.body[1:] if (n.body and isinstance(n.body[0], ast.Expr) and
                                      isinstance(getattr(n.body[0], "value", None), ast.Constant) and
                                      isinstance(n.body[0].value.value, str)) else n.body
                dumps.append(f + ":" + n.name + ":" + "".join(ast.dump(x, annotate_fields=False) for x in body))
    if not dumps:
        dumps = [h["file"] + "".join(l.strip() for l in h["added"]) for h in hunks]
    return hashlib.sha1("\n".join(sorted(dumps)).encode()).hexdigest()[:16]


def main() -> int:
    st = S.load()
    msg = S.guard(st, "eval_candidate")
    S.count_call(st, "eval_candidate")
    if msg:
        S.save(st)
        print(msg)
        return 0
    repo, stage = S.repo(), st.get("active_stage") or ""
    if not stage.startswith("patcher") or st.get("armed_stage") != stage:
        S.apply_best()  # the unarmed edits go; the best recorded candidate (or the original code) stays
        S.event(st, "unarmed_eval", stage=stage, armed=st.get("armed_stage"))
        S.save(st)
        name = stage if stage.startswith("patcher") else "patcher_<k>"
        print(f"ERROR: Call enter_{name}.py first — your edits were discarded.")
        return 0
    k = int(stage.split("_")[1])
    used = "a"
    tgt = st["targets"].get(used) or {}
    diff = S.git("diff", "HEAD").stdout
    if not diff.strip():
        S.event(st, "fix", stage=stage, why="empty diff")
        S.save(st)
        print("FIX: empty diff — make your edits with edit.py first, then call eval_candidate.py once.")
        return 0
    files = S.git("diff", "--name-only", "HEAD").stdout.split()
    prot = [f for f in files if S.PROTECTED.search(f)]
    hunks = parse_diff(diff)
    errs = syntax_errors(repo, [h for h in hunks if h["file"] not in prot])
    problems = ([f"edited test/config files: {', '.join(prot)}"] if prot else []) + errs
    if problems and st.get("fix_retries", 0) < 2:
        st["fix_retries"] = st.get("fix_retries", 0) + 1
        S.safe_reset()
        S.event(st, "fix", stage=stage, why=problems[:3], retry=st["fix_retries"])
        S.save(st)
        print("FIX: " + "; ".join(problems) + " — your edits were undone; re-apply corrected edits (never edit "
              "tests), then call eval_candidate.py once.")
        return 0
    if prot:  # out of retries: record without the protected files
        S.git("checkout", "--", *prot)
        diff = S.git("diff", "HEAD").stdout
        hunks = parse_diff(diff)
    syntax_ok = not errs
    budget = min(S.TEST_BUDGET[stage], max(5, S.TAIL * S.TIME_SCALE - S.elapsed()))
    tests = S.test_set(st)  # the same tests for every candidate: Target A's
    late = S.past_deadline()  # recorded untested: it can still win when nothing else was recorded
    if not syntax_ok:
        tr = {"passed": 0, "total": 0, "timed_out": False, "seconds": 0, "tail": "(tests not run: syntax errors)"}
    elif late:
        tr = {"passed": 0, "total": 0, "timed_out": False, "seconds": 0, "tail": "(tests not run: past the patching deadline)"}
    else:
        tr = run_tests(repo, tests, budget)
    pen, why = degenerate(hunks, tgt.get("spans") or {})
    cand = {"k": k, "stage": stage, "target": used, "syntax_ok": syntax_ok, "clean_files_ok": not prot,
            "existing_pytest_passed": tr["passed"], "existing_pytest_total": tr["total"],
            "tests_timed_out": tr["timed_out"], "test_seconds": tr["seconds"], "test_budget": round(budget, 1),
            "test_cmd": tr.get("cmd"), "test_set": tests, "tests_skipped_late": late, "guard_tests_ok": True, "bug_tests_passed": 0, "degenerate_penalty": pen,
            "degenerate_why": why, "diff_lines": sum(len(h["added"]) + len(h["removed"]) for h in hunks),
            "ast_fingerprint": fingerprint(repo, hunks), "norm_diff": S.norm_diff(diff),
            "files": [f for f in files if f not in prot], "errors": errs, "elapsed": round(S.elapsed(), 1),
            **{x: (st.get("stage_info") or {}).get(x) for x in ("pair", "mode", "view", "repair_of")}}
    pdir = S.sdir() / "pool"
    pdir.mkdir(exist_ok=True)
    (pdir / f"cand_{k}.diff").write_text(diff)
    (pdir / f"cand_{k}.json").write_text(json.dumps(cand, indent=1))
    fb = diff[:1200] + ("\n--- syntax errors ---\n" + "\n".join(errs) if errs else
                        f"\n--- tests ({tr['passed']}/{tr['total']} passed{', timed out' if tr['timed_out'] else ''}) ---\n"
                        + tr["tail"][-700:])
    (S.sdir() / f"cand_{k}_feedback.txt").write_text(fb)
    st["armed_stage"] = None
    st["stage_done"] = True
    agree = S.consensus()
    if agree:  # CONSENSUS candidates agree: the winner is applied and locked, the remaining stages are skipped
        win, n = agree
        ok = S.apply_candidate(win["k"])
        S.write_final({"winner": win["k"], "how": "consensus", "applied": ok, "group_size": n, "after": stage})
        best = win["k"]
        S.event(st, "consensus", winner=win["k"], group_size=n, applied=ok, after=stage)
    else:
        best = S.apply_best()  # the workspace holds the best candidate so far (Step 1 run 2: a cap graded a reset tree)
    S.event(st, "recorded", best=best, stage=stage, k=k, tests=f"{tr['passed']}/{tr['total']}", penalty=pen, syntax_ok=syntax_ok)
    S.save(st)
    print(f"RECORDED cand_{k} — output DONE{' (untested: past the deadline)' if late else ''} | syntax {'ok' if syntax_ok else 'BROKEN'} | tests {tr['passed']}/"
          f"{tr['total']}{' (timed out)' if tr['timed_out'] else ''}"
          + (f" | CONSENSUS: {agree[1]} candidates pass all tests with the same change; cand_{agree[0]['k']} is the final "
             "patch and the remaining stages are skipped" if agree else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
