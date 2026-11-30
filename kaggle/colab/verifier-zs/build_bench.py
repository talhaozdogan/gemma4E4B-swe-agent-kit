#!/usr/bin/env python3
"""Package the 75-task Step 4 verifier benchmark (user 2026-11-30; CPU only, no model).

    .venv/bin/python -I kaggle/colab/verifier-zs/build_bench.py --snapshots <dir with <task>.tgz>

Two pools of three candidates per task on the same 75 held-out pool tasks (packs s1 + s2):
  E030    the three nested runs of ozdogant/e030-pool (x3_state cand_k.json / cand_k.diff), labels from the exact CPU
          grading (eval/results/E030-x3-nested/grade: official Evaluator, 2 passes; solved = resolved in both);
  E019x3  the three saved E019 pool runs (E023 step4-pool, E024 pool, E025 pool archives), labels = each run's own
          graded result; candidate fields as the E027 offline pick built them (26/75): failed tests from the run's
          last pytest result per target, test files from the last check-patch, clean = submitted + last check OK
          with no edit after it.
Stage 1 (deterministic, the frozen runner's own code: experiments/E031-step4-freeze/src/x3_state.rank): valid only,
crashed runs out of the groups (used only when no finished run left a valid change), the pytest last-failed filter,
then the largest group of identical normalized changes; all agree -> auto. Stage 2 splits = what the groups leave:
tie2 (two different changes, one each), tie3 (three different), 2v1 (two runs agree, one differs; Stage 1 takes the
majority). One representative per group (Stage 1's own first choice within the group).
Checks printed: Stage 1 reproduces E030's pool pick (19/75, every FINAL winner) and the E027 offline pick on E019
(26/75); E030 with crossgl__crosstl-95's gate bug excluded (the gate's submit_patch ended the task before select_best;
here select_best ranks its three runs); the oracle left inside the splits; V1/V2 prompt lengths (Gemma tokenizer).

Writes data/verifier/zs-bench/: bench.jsonl (one row per pool and task: issue, Stage 1 decision, representatives with
label, V1 and V2 fields; candidate ids are opaque), run-map.json (id -> run, kept local), summary.txt.
"""
import argparse
import ast
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/E031-step4-freeze/src"))
import x3_state as X  # noqa: E402  (rank, valid, norm_code, norm_diff, split_files, PROTECTED)
sys.path.insert(0, str(HERE))
import verifier_zs as V  # noqa: E402  (prompt assembly, shared with the Colab scorer)

E030 = ROOT / "eval/results/E030-x3-nested"
A30, XS30 = E030 / "pool/student/E030-x3-nested", E030 / "pool/x3_state/E030-x3-nested"
E019_TGZ = [ROOT / "eval/results/E023-alternative/step4-pool/step4-pool.tgz",
            ROOT / "eval/results/E024-alt-pairs/pool/e024-pool.tgz",
            ROOT / "eval/results/E025-fresh-views/pool/e025-pool.tgz"]
ARM19 = "student/E019-verify-tests"
OUT = ROOT / "data/verifier/zs-bench"
CACHE = ROOT / "data/verifier/cache"
TOKENIZER = ROOT / "harness/tokenizers/.kh/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2/tokenizer.json"
GATE_BUG = "crossgl__crosstl-95"

# rendering caps (per candidate)
DIFF_CONTEXT = 8
MAX_DIFF_LINES = 400
SNIPPET_LINES = 80
MAX_SNIPPETS = 6
MAX_TEST_RUNS = 4
TAIL_LINES = 15
LINE_CHARS = 200


def rd(p: Path) -> str:
    return p.read_text(errors="replace") if p.exists() else ""


# ---------------------------------------------------------------------------------------------- trace parsing
TESTY = re.compile(r"\bpytest\b|-m\s+unittest\b|\bpython3?\s+-c\b|\bpython3?\s+(?!-)\S+\.py\b")  # E027 offline
RUNNER = re.compile(r"\bpytest\b|-m\s+unittest\b")  # V2 evidence: test runners only
SANDBOX = re.compile(r"/tmp/swegemma_sandbox_[^/\s]*/workspace")


def obs(s):
    o = s.get("observation") or {}
    c = o.get("content") if isinstance(o, dict) else o
    try:
        j = json.loads(c) if isinstance(c, str) else (c or {})
    except Exception:
        j = {"error_message": str(c)}
    if not isinstance(j, dict):
        j = {"error_message": str(j)}
    d = j.get("details") if isinstance(j.get("details"), dict) else {}
    text = "\n".join(str(x or "") for x in (j.get("stdout"), j.get("stderr"), d.get("stdout"), d.get("stderr"), j.get("error_message")))
    return j, text


def outcome(j, text, cmd):
    """pass | fail | error | no result (as the E027 offline pick)."""
    if j.get("error_type") == "TimeoutExceeded":
        return "no result"
    low = text.lower()
    summ = re.findall(r"=+ (.*?) in [\d.]+s", text)
    s = summ[-1].lower() if summ else ""
    if re.search(r"\d+ failed", s) or re.search(r"^FAILED ", text, re.M):
        return "fail"
    if re.search(r"\d+ errors?\b", s) or "errors during collection" in low or "error collecting" in low \
            or "importerror while importing test module" in low:
        return "error"
    if "no tests ran" in low or "collected 0 items" in low or "file or directory not found" in low or "usage: pytest" in low:
        return "no result"
    if j.get("status") == "ok" and j.get("exit_code") == 0:
        return "pass"
    if re.search(r"\d+ passed", s):
        return "pass"
    if "pytest" not in cmd and re.search(r"Traceback \(most recent call last\)|AssertionError|Error:", text):
        return "fail"
    if re.search(r"^(FAIL|ERROR):|^FAILED \(", text, re.M):
        return "fail"
    return "no result"


def trace_signals(steps: list, author=None) -> dict:
    """E027 offline's per-run signals (checks, edits, tests) plus the V2 test evidence, for one run's steps."""
    out, k = {"checks": [], "edits": [], "tests": [], "evidence": []}, 0
    for s in steps:
        for tc in s.get("tool_calls") or []:
            if author and (tc.get("extra") or {}).get("author") != author:
                continue
            k += 1
            fn, a = tc["function_name"], tc.get("arguments") or {}
            j, text = obs(s)
            if fn == "run_skill_script" and "check_patch" in (a.get("file_path") or ""):
                o = (j.get("stdout") or text or "").strip()
                out["checks"].append((k, o.splitlines()[-1].strip() if o else "?", o))
            elif fn in ("edit_file", "write_file"):
                out["edits"].append(k)
            elif fn == "run_command":
                cmd = a.get("command") or ""
                if TESTY.search(cmd) and not re.search(r"\bpip\b", cmd):
                    out["tests"].append((k, outcome(j, text, cmd), " ".join(cmd.split())))
                elif re.search(r"\bgit\s+checkout\b|\bsed\s+-i\b|>\s*\S+\.py\b", cmd):
                    out["edits"].append(k)
                if RUNNER.search(cmd) and not re.search(r"\bpip\b", cmd):
                    d = j.get("details") if isinstance(j.get("details"), dict) else {}
                    ec = j.get("exit_code", d.get("exit_code"))
                    if j.get("error_type") == "TimeoutExceeded":
                        ec = "timeout"
                    raw = "\n".join(str(x or "") for x in (j.get("stdout"), d.get("stdout"), j.get("stderr"), d.get("stderr")))
                    if not raw.strip():
                        raw = str(j.get("error_message") or "")
                    lines = [SANDBOX.sub("/workspace", l)[:LINE_CHARS] for l in raw.splitlines() if l.strip()]
                    out["evidence"].append({"cmd": SANDBOX.sub("/workspace", " ".join(cmd.split()))[:300],
                                            "exit": "unknown" if ec is None else ec, "tail": "\n".join(lines[-TAIL_LINES:])})
    out["evidence"] = out["evidence"][-MAX_TEST_RUNS:]
    return out


def failed_from_tests(tests: list) -> bool:
    """pytest's last-failed cache as the runner reads it: some pytest target whose last run failed or errored."""
    last = {}
    for _, o, cmd in tests:
        if "pytest" not in cmd:
            continue
        tg = tuple(sorted(t for t in cmd.split() if ("/" in t or t.endswith(".py") or "::" in t) and not t.startswith("-"))) or ("(all)",)
        last[tg] = o
    return any(o in ("fail", "error") for o in last.values())


# ---------------------------------------------------------------------------------------------- pools
def e030_pool(ids: list):
    """Per task: recorded candidates (cand_k.json + diff) and, for a run a gate's submit_patch ended before it was
    recorded, a candidate built from the submitted patch and the run's trace. Labels from the CPU grading."""
    cache = CACHE / "e030-grade"
    if not (cache / "cands.json").exists():
        cache.mkdir(parents=True, exist_ok=True)
        with tarfile.open(E030 / "grade/e030-grade.tgz") as tf:
            tf.extract("cands.json", cache, filter="data")
    lab = collections.defaultdict(list)
    for x in map(json.loads, (E030 / "grade/labels.jsonl").open()):
        lab[(x["iid"], x["round"])].append(bool(x["resolved"]))
    solved = {(c["iid"], c["diff"]): all(lab[(c["iid"], c["round"])]) for c in json.loads((cache / "cands.json").read_text())}
    R = {json.loads(l)["instance_id"]: json.loads(l) for l in (A30 / "results.jsonl").open()}
    RU = {(r["instance_id"], r["run"]): r for r in map(json.loads, (XS30 / "runs.jsonl").open())}
    FIN = {json.loads(l)["instance_id"]: (json.loads(l).get("final") or None) for l in (XS30 / "final.jsonl").open()}
    pools = {}
    for i in ids:
        steps = json.loads((A30 / "traces" / f"trace_{i}.json").read_text())["steps"]
        fin_patch = rd(A30 / "patches" / f"{i}.patch")
        cands = []
        for k in (1, 2, 3):
            r = RU.get((i, f"run_{k}"))
            if not r or not r.get("started"):
                continue
            sig = trace_signals(steps, f"run_{k}")
            if r.get("recorded") and (XS30 / i / f"cand_{k}.json").exists():
                c = json.loads((XS30 / i / f"cand_{k}.json").read_text())
                diff = rd(XS30 / i / f"cand_{k}.diff")
                c["synth"] = False
            else:  # a gate's submit_patch ended the task: this run's change is the submitted patch
                diff = fin_patch
                files = sorted(X.split_files(diff))
                c = {"k": k, "run": f"run_{k}", "files": files, "nonempty": bool(diff.strip()),
                     "touched_tests": any(X.PROTECTED.search(f) for f in files),
                     "norm": (X.norm_code(diff) or "all:" + X.norm_diff(diff)) if diff.strip() else None,
                     "failed_tests": failed_from_tests(sig["tests"]), "crashed": bool(r.get("crashed")),
                     "finished": not r.get("crashed"), "clean": False, "synth": True}
            c["diff"] = diff
            c["solved"] = bool(diff.strip()) and solved.get((i, diff), None)
            assert c["solved"] is not None or not diff.strip(), (i, k, "change not graded")
            c["solved"] = bool(c["solved"])
            c["evidence"] = sig["evidence"]
            cands.append(c)
        pools[i] = {"cands": cands, "final": FIN.get(i), "as_run_solved": bool(R[i]["resolved"])}
    return pools


def e019_pool(ids: list):
    dirs = []
    for n, tgz in enumerate(E019_TGZ, 1):
        d = CACHE / f"e019-run{n}"
        if not (d / ARM19 / "results.jsonl").exists():
            d.mkdir(parents=True, exist_ok=True)
            with tarfile.open(tgz) as tf:
                ms = [m for m in tf.getmembers() if m.name.startswith((f"{ARM19}/results.jsonl", f"{ARM19}/patches/", f"{ARM19}/traces/"))]
                tf.extractall(d, members=ms, filter="data")
        dirs.append(d / ARM19)
    R = [{json.loads(l)["instance_id"]: json.loads(l) for l in (d / "results.jsonl").open()} for d in dirs]
    pools = {}
    for i in ids:
        cands = []
        for j, d in enumerate(dirs):
            r = R[j][i]
            diff = rd(d / "patches" / f"{i}.patch")
            sig = trace_signals(json.loads((d / "traces" / f"trace_{i}.json").read_text())["steps"])
            last = sig["checks"][-1] if sig["checks"] else None
            fresh = bool(last and not any(e > last[0] for e in sig["edits"]))
            cands.append({"k": j + 1, "run": f"E019 run {j + 1}", "nonempty": bool(diff.strip()),
                          "touched_tests": bool(last and last[1] == "FIX" and re.search(r"protected file|test file", last[2], re.I)),
                          "norm": (X.norm_code(diff) or "all:" + X.norm_diff(diff)) if diff.strip() else None,
                          "failed_tests": failed_from_tests(sig["tests"]),
                          "clean": r["ended_by"] == "submitted" and bool(last) and last[1] == "OK" and fresh,
                          "crashed": r["ended_by"] == "sandbox_error", "ended_by": r["ended_by"],
                          "files": sorted(X.split_files(diff)), "diff": diff, "solved": bool(r["resolved"]),
                          "evidence": sig["evidence"], "synth": False})
        pools[i] = {"cands": cands}
    return pools


def stage1(cands: list, crash_rule: bool = True):
    """The frozen runner's select_best on these candidates. Returns (pick, split kind, representatives, note)."""
    cs = [dict(c) for c in cands]
    if not crash_rule:
        for c in cs:
            c["crashed"] = False
    ranked, note = X.rank(cs)
    order = [c for c, _ in ranked] or sorted([c for c in cs if c.get("nonempty")], key=lambda c: (bool(c.get("crashed")), c["k"]))
    pick = order[0] if order else None
    fin = [c for c in cs if X.valid(c) and not c.get("crashed")]
    if not fin:
        return pick, ("none" if pick is None else "crashed_or_invalid_only"), [], note
    reps, sizes = [], collections.Counter(c["norm"] for c, _ in ranked)
    for c, _ in ranked:
        if all(r["norm"] != c["norm"] for r in reps):
            reps.append(c)
    shape = sorted(sizes.values(), reverse=True)
    kind = {(1,): "single", (2,): "agree", (3,): "agree", (2, 1): "2v1", (1, 1): "tie2", (1, 1, 1): "tie3"}[tuple(shape)]
    if kind == "agree" and shape == [3]:
        kind = "all3"
    return pick, kind, reps, note


# ---------------------------------------------------------------------------------------------- V1 rendering
def git(repo, *a, inp=None):
    return subprocess.run(["git", *a], cwd=repo, capture_output=True, text=True, input=inp)


def node_spans(src: str):
    with warnings.catch_warnings():  # repo code with old escape sequences
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(src)
    spans = []
    for n in ast.walk(tree):
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            start = min([n.lineno] + [d.lineno for d in n.decorator_list])
            kind = "class" if isinstance(n, ast.ClassDef) else "function"
            spans.append((start, n.end_lineno, kind, n.name, n.lineno))
    return spans


def changed_lines(diff_u8: str) -> dict:
    """New-file line numbers touched by each file's hunks (added lines, and the line after a removal)."""
    out, f, new = collections.defaultdict(set), None, 0
    for line in diff_u8.splitlines():
        if line.startswith("+++ "):
            f = line[6:] if line.startswith("+++ b/") else None
        elif line.startswith("@@"):
            m = re.match(r"@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@", line)
            new = int(m.group(1)) if m else 0
        elif f and line.startswith("+") and not line.startswith("+++"):
            out[f].add(new)
            new += 1
        elif f and line.startswith("-") and not line.startswith("---"):
            out[f].add(max(new, 1))
        elif f and (line.startswith(" ") or line == ""):
            new += 1
    return out


def snippets_for(repo: Path, diff_u8: str):
    snips, notes = [], []
    for f, lines in sorted(changed_lines(diff_u8).items()):
        if not f.endswith(".py") or X.PROTECTED.search(f):
            continue
        p = repo / f
        if not p.exists():
            continue
        src = p.read_text(errors="replace")
        try:
            spans = node_spans(src)
        except SyntaxError as e:
            notes.append(f"{f} does not parse after the change (SyntaxError: {e.msg}, line {e.lineno}).")
            continue
        code = src.splitlines()
        groups = collections.defaultdict(set)
        for ln in lines:
            inner = [s for s in spans if s[0] <= ln <= s[1]]
            fn = [s for s in inner if s[2] == "function"]
            pick = min(fn or inner, key=lambda s: s[1] - s[0]) if (fn or inner) else None
            if pick:
                groups[pick].add(ln)
        for (start, end, kind, name, defline), lns in sorted(groups.items()):
            lo, hi = start, end
            if hi - lo + 1 > SNIPPET_LINES:  # long: a window around the changed lines inside the node
                lo = max(start, min(lns) - 15)
                hi = min(end, max(lo + SNIPPET_LINES - 1, max(lns) + 15))
                hi = min(hi, lo + SNIPPET_LINES - 1)
            body = code[lo - 1:hi]
            if lo > defline:
                body = [code[defline - 1], "    ..."] + body
            snips.append({"path": f, "start": lo, "end": hi, "what": f"{kind} {name}", "code": "\n".join(body)})
    return snips[:MAX_SNIPPETS], notes, len(snips)


def render(repo: Path, c: dict):
    """Apply the candidate to the snapshot, take the diff with 8 context lines and the code around each change, then
    revert. Falls back to the saved diff when it does not apply."""
    diff = c["diff"]
    r = git(repo, "apply", "--whitespace=nowarn", "-", inp=diff)
    if r.returncode != 0:
        return {"diff_u8": diff, "diff_note": "(saved diff shown with its own context: it did not apply to the snapshot)",
                "snippets": [], "snippet_note": "", "apply_ok": False}
    try:
        files = sorted(X.split_files(diff))
        new = [f for f in files if (repo / f).exists() and git(repo, "ls-files", "--error-unmatch", "--", f).returncode != 0]
        if new:
            git(repo, "add", "-N", "--", *new)
        d8 = git(repo, "diff", f"-U{DIFF_CONTEXT}", "--no-color", "--", *files).stdout
        if new:
            git(repo, "reset", "-q", "--", *new)
        snips, notes, nsn = snippets_for(repo, d8)
    finally:
        rr = git(repo, "apply", "-R", "--whitespace=nowarn", "-", inp=diff)
        assert rr.returncode == 0, ("revert failed", rr.stderr[:300])
        assert not git(repo, "status", "--porcelain").stdout.strip(), "snapshot not clean after revert"
    lines = d8.splitlines()
    note = ""
    if len(lines) > MAX_DIFF_LINES:
        note = f"(diff cut at {MAX_DIFF_LINES} of {len(lines)} lines)"
        d8 = "\n".join(lines[:MAX_DIFF_LINES])
    sn_note = " ".join(notes) + (f" ({nsn - MAX_SNIPPETS} more changed functions not shown)" if nsn > MAX_SNIPPETS else "")
    return {"diff_u8": d8, "diff_note": note, "snippets": snips, "snippet_note": sn_note.strip(), "apply_ok": True}


# ---------------------------------------------------------------------------------------------- main
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshots", type=Path, required=True, help="dir with <task>.tgz repo snapshots (packs s1/s2)")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    ids = sorted(json.loads(l)["instance_id"] for l in (A30 / "results.jsonl").open())
    assert len(ids) == 75
    TB = {json.loads(l)["instance_id"]: json.loads(l) for l in (ROOT / "data/b/tasks.jsonl").open()}
    lines = []
    P = lambda *x: (print(*x, flush=True), lines.append(" ".join(str(y) for y in x)))

    # ---- E030: reproduce the pool pick, then the gate bug excluded
    p30 = e030_pool(ids)
    match = sum(1 for i in ids if p30[i]["final"] and p30[i]["final"].get("winner") and (stage1([c for c in p30[i]["cands"] if not c["synth"]])[0] or {}).get("k") == p30[i]["final"]["winner"])
    nfin = sum(1 for i in ids if p30[i]["final"] and p30[i]["final"].get("winner"))
    as_run = sum(p30[i]["as_run_solved"] for i in ids)
    rep_run = sum((stage1([c for c in p30[i]["cands"] if not c["synth"]])[0] or {}).get("solved", False) if p30[i]["final"]
                  else p30[i]["as_run_solved"] for i in ids)
    gate_tasks = [i for i in ids if not p30[i]["final"]]
    fixed = {i: stage1(p30[i]["cands"]) for i in ids}
    s30 = sum(bool(fixed[i][0] and fixed[i][0]["solved"]) for i in ids)
    P("### Stage 1 (frozen select_best) reproduction")
    P(f"E030 as run: {as_run}/75 (pool labels); Stage 1 re-run on the recorded candidates reproduces every FINAL winner "
      f"{match}/{nfin}; graded score of those picks + the {len(gate_tasks)} gate-ended tasks as submitted: {rep_run}/75")
    for i in gate_tasks:
        c = p30[i]["cands"]
        P(f"   gate-ended {i}: runs started {[x['k'] for x in c]}, solved {[x['k'] for x in c if x['solved']]}, "
          f"submitted solved {p30[i]['as_run_solved']}; select_best on its runs picks run_{fixed[i][0]['k'] if fixed[i][0] else None} "
          f"(solved {bool(fixed[i][0] and fixed[i][0]['solved'])})")
    P(f"E030 with the {GATE_BUG} gate bug excluded (select_best ranks its runs instead of the gate submitting): {s30}/75")

    # ---- E019 x3: the E027 offline pick, and with the crashed rule
    p19 = e019_pool(ids)
    s19_e027 = sum(bool(stage1(p19[i]["cands"], crash_rule=False)[0] and stage1(p19[i]["cands"], crash_rule=False)[0]["solved"]) for i in ids)
    f19 = {i: stage1(p19[i]["cands"]) for i in ids}
    s19 = sum(bool(f19[i][0] and f19[i][0]["solved"]) for i in ids)
    crashed19 = sum(c["crashed"] for i in ids for c in p19[i]["cands"])
    P(f"E019 x3: Stage 1 without the crashed rule (the E027 offline pick): {s19_e027}/75; with E030's crashed rule "
      f"({crashed19} runs ended by a sandbox error count as crashed): {s19}/75; runs alone "
      f"{[sum(p19[i]['cands'][j]['solved'] for i in ids) for j in range(3)]}")

    # ---- splits, oracle
    P("\n### Stage 2 splits (one representative per group of identical changes; oracle = some representative solves)")
    P(f"{'pool':7s} {'split':24s} {'tasks':>5s} {'stage1 solved':>13s} {'oracle':>6s} {'gain':>4s}")
    bench, runmap = [], {}
    for pool, pp, fx in (("E030", p30, fixed), ("E019x3", p19, f19)):
        kinds = collections.defaultdict(list)
        for i in ids:
            pick, kind, reps, note = fx[i]
            kinds[kind].append(i)
        tot_s1 = tot_or = 0
        for kind in ("all3", "agree", "single", "2v1", "tie2", "tie3", "crashed_or_invalid_only", "none"):
            ts = kinds.get(kind, [])
            s1 = sum(bool(fx[i][0] and fx[i][0]["solved"]) for i in ts)
            orc = sum(bool(fx[i][0] and fx[i][0]["solved"]) or (kind in ("2v1", "tie2", "tie3") and any(r["solved"] for r in fx[i][2])) for i in ts)
            tot_s1 += s1
            tot_or += orc
            if ts:
                P(f"{pool:7s} {kind:24s} {len(ts):5d} {s1:13d} {orc:6d} {orc - s1:4d}")
        ties = [i for k in ("tie2", "tie3") for i in kinds.get(k, [])]
        o_t = sum(bool(fx[i][0]["solved"]) or any(r["solved"] for r in fx[i][2]) for i in ties)
        P(f"{pool:7s} {'TOTAL':24s} {75:5d} {tot_s1:13d} {tot_or:6d} {tot_or - tot_s1:4d}   "
          f"(ceiling ties-only: {tot_s1 - sum(bool(fx[i][0]['solved']) for i in ties) + o_t}/75; ties + 2v1: {tot_or}/75)")
        for i in ids:
            pick, kind, reps, note = fx[i]
            split = kind if kind in ("2v1", "tie2", "tie3") else "none"
            row = {"pool": pool, "iid": i, "issue": TB[i]["problem_statement"], "hints": (TB[i].get("hints_text") or "").strip(),
                   "stage1": {"decision": kind, "split": split, "note": note, "pick_solved": bool(pick and pick["solved"])},
                   "reps": []}
            if pool == "E030":
                row["stage1"]["as_run_solved"] = pp[i]["as_run_solved"]
            for rank_, c in enumerate(reps if split != "none" else []):
                cid = "c_" + hashlib.sha1(f"{pool}|{i}|{c['diff']}".encode()).hexdigest()[:10]
                runmap[cid] = {"pool": pool, "iid": i, "run": c["run"]}
                row["reps"].append({"id": cid, "solved": c["solved"], "stage1_rank": rank_,
                                    "group": sum(1 for x in pp[i]["cands"] if X.valid(x) and not x.get("crashed") and x["norm"] == c["norm"]),
                                    "files": c["files"], "diff": c["diff"], "tests": c["evidence"]})
            bench.append(row)

    # ---- V1 rendering from the snapshots
    need = sorted({r["iid"] for r in bench if r["reps"]})
    P(f"\n### rendering V1 for {sum(len(r['reps']) for r in bench)} representatives on {len(need)} tasks")
    bad = 0
    for i in need:
        with tempfile.TemporaryDirectory() as td:
            with tarfile.open(a.snapshots / f"{i}.tgz") as tf:
                tf.extractall(td, filter="data")
            repo = Path(td)
            assert not git(repo, "status", "--porcelain").stdout.strip(), f"{i}: snapshot not clean"
            for r in bench:
                if r["iid"] != i:
                    continue
                for c in r["reps"]:
                    c.update(render(repo, c))
                    bad += not c["apply_ok"]
    P(f"applied to the snapshot: {sum(len(r['reps']) for r in bench) - bad}, did not apply (saved diff shown): {bad}")
    leak = [(r["pool"], r["iid"]) for r in bench for c in r["reps"] for v in ("v1", "v2")
            if re.search(r"\brun_[123]\b|\bcand_[123]\b|E019 run|swegemma_sandbox", V.candidate_block(c, "A", v))]
    P(f"anonymization: candidate blocks naming a run, cand_k or a sandbox path: {len(leak)} {leak[:5]}")
    with open(a.out / "bench.jsonl", "w") as f:
        for r in bench:
            for c in r["reps"]:
                c.pop("diff", None)
            f.write(json.dumps(r) + "\n")
    (a.out / "run-map.json").write_text(json.dumps(runmap, indent=1))

    # ---- prompt lengths
    L = V.lengths(bench, str(TOKENIZER))
    P("\n### pairwise prompt lengths, Gemma 4 E4B tokenizer (tokens, one order, thinking off; all split pairs incl. 2v1)")
    P(f"{'prompt':6s} {'pool':7s} {'pairs':>5s} {'p50':>6s} {'p90':>6s} {'p99':>6s} {'max':>6s}")
    for (v, pool), n in L.items():
        P(f"{v:6s} {pool:7s} {len(n):5d} {V.pct(n, 50):6d} {V.pct(n, 90):6d} {V.pct(n, 99):6d} {max(n) if n else 0:6d}")
    (a.out / "summary.txt").write_text("\n".join(lines) + "\n")
    print("wrote", a.out / "bench.jsonl", f"{(a.out / 'bench.jsonl').stat().st_size / 1e6:.1f} MB")
    return 0


if __name__ == "__main__":
    sys.exit(main())
