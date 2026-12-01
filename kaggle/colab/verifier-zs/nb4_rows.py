#!/usr/bin/env python3
"""Training rows for Notebook 4 (user 2026-12-01): the Notebook 2 recipe (pairwise V2 prompt, thinking off, loss on the
answer letter only, both orders) on same-issue (winner, loser) pairs from nebius/SWE-rebench-openhands-trajectories
(Qwen3-Coder-480B in OpenHands; cc-by-4.0; public). CPU only.

    .venv/bin/python -I kaggle/colab/verifier-zs/nb4_rows.py --snap-cache <scratch dir> [--pairs 4000] [--workers 8]

Steps
  1. Trajectories (data/nebius/trajectories.parquet): exit_status == "submit", non-empty model_patch. Each patch is
     reduced to what our harness grades (test files removed, as submit_patch / the grader strip them,
     x3_state.PROTECTED) and must still change a non-test .py file (x3_state.norm_code, as Notebook 2).
  2. Holdout: every instance_id of the 75 pool tasks, eval and dev, and every repository whose name matches one of
     theirs (72 pool repositories + the 4 dev/eval ones, matched by name as in nb23_audit) is removed.
  3. Per issue: distinct normalised changes; a change seen both resolved and unresolved is dropped; winners = resolved,
     losers = unresolved. Candidate pairs W x L, ranked: same source file changed in both first, then a loser that
     passes its own generated tests (pred_passes_gen_tests > 0), then random (seed 0). At most --cap pairs per issue.
     All kept pairs ranked the same way across issues; the first --pairs are rendered. The output keeps that order, so
     the first N pairs of the file are the N best by this rule.
  4. Rendering as build_bench / nb23_rows: the patch applied to the repository at the issue's base commit (GitHub,
     shallow fetch), the diff with 8 context lines, the code around each change; V2 test evidence from the
     trajectory's own test runs (pytest / unittest commands: command, exit code, last 15 lines, at most 4 runs).
     OpenHands' workspace path (/workspace/<repo dir>) is shown as /workspace, as our harness shows its sandbox.
  5. Rows: verifier_zs.chat_text(SYSTEM, user_text(task, A, B, "v2"), think=False) + "Answer: Candidate" + letter,
     label on the letter only; both orders per pair; rows over 16,000 tokens dropped.
Writes data/verifier/nb4-in-upload/rows-nb4.jsonl.gz (+ rows-nb4-summary.txt, pairs-nb4.jsonl with provenance).
"""
import argparse
import collections
import concurrent.futures as cf
import gzip
import hashlib
import json
import random
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import nb23_rows as R  # noqa: E402  (holdout, render with the CRLF-safe restore)
import nb23_audit as AU  # noqa: E402

BB, X, V = R.BB, R.X, R.V
NEB = ROOT / "data/nebius"
UP = ROOT / "data/verifier/nb4-in-upload"
MAX_TOKENS = 16_000
LIGHT = ["trajectory_id", "instance_id", "repo", "model_patch", "exit_status", "resolved", "gen_tests_correct",
         "pred_passes_gen_tests"]
FOOTER = re.compile(r"^\[(The command|Current working directory|Python interpreter|Command finished|Below is the output)")
EXIT = re.compile(r"\[The command completed with exit code (-?\d+)\.\]")
TIMEOUT = re.compile(r"\[The command (timed out|has no new output)")
WS = re.compile(r"/workspace/[A-Za-z0-9_.\-]+__[A-Za-z0-9_.\-]+")


def strip_tests(diff: str) -> str:
    """The patch as our harness grades it: file sections of protected (test) files removed."""
    out, keep = [], True
    for chunk in re.split(r"(?m)^(?=diff --git )", diff):
        if not chunk.strip():
            continue
        m = re.match(r"diff --git a/(\S+) b/(\S+)", chunk)
        keep = not (m and (X.PROTECTED.search(m.group(1)) or X.PROTECTED.search(m.group(2))))
        if keep:
            out.append(chunk)
    s = "".join(out)
    return s if s.endswith("\n") or not s else s + "\n"


def src_files(diff: str):
    return {f for f in X.split_files(diff) if f.endswith(".py") and not X.PROTECTED.search(f)}


def evidence(traj) -> list:
    """V2 test evidence from an OpenHands trajectory: execute_bash calls running pytest / unittest (not pip)."""
    out = []
    msgs = list(traj)
    by_id = {m.get("tool_call_id"): m for m in msgs if m.get("role") == "tool" and m.get("tool_call_id")}
    for i, m in enumerate(msgs):
        for tc in m.get("tool_calls") or []:
            fn = (tc.get("function") or {}).get("name")
            if fn != "execute_bash":
                continue
            try:
                cmd = json.loads((tc.get("function") or {}).get("arguments") or "{}").get("command") or ""
            except (json.JSONDecodeError, AttributeError):
                continue
            if not BB.RUNNER.search(cmd) or re.search(r"\bpip\b", cmd):
                continue
            resp = by_id.get(tc.get("id"))
            text = (resp or {}).get("content") or ""
            em = EXIT.search(text)
            ec = int(em.group(1)) if em else ("timeout" if TIMEOUT.search(text) else "unknown")
            lines = [WS.sub("/workspace", l)[:BB.LINE_CHARS] for l in text.splitlines() if l.strip() and not FOOTER.match(l.strip())]
            out.append({"cmd": WS.sub("/workspace", " ".join(cmd.split()))[:300], "exit": ec,
                        "tail": "\n".join(lines[-BB.TAIL_LINES:])})
    return out[-BB.MAX_TEST_RUNS:]


def fetch(iid, meta, cache: Path) -> Path:
    d = cache / iid
    shutil.rmtree(d, ignore_errors=True)
    d.mkdir(parents=True)
    url = f"https://github.com/{meta['repo']}.git"
    for cmd in (["git", "init", "-q"], ["git", "fetch", "-q", "--depth", "1", url, meta["base_commit"]],
                ["git", "checkout", "-q", "FETCH_HEAD"]):
        r = subprocess.run(cmd, cwd=d, capture_output=True, text=True, timeout=600)
        if r.returncode:
            raise RuntimeError(f"{' '.join(cmd[:3])}: {r.stderr.strip()[-200:]}")
    for _ in range(5):  # line-ending rewrites on checkout: out of status (as nb23_rows.snapshot)
        BB.git(d, "update-index", "-q", "--refresh")
        dirty = [e[3:] for e in BB.git(d, "status", "--porcelain", "-z").stdout.split("\0") if e.strip()]
        if not dirty:
            break
        BB.git(d, "update-index", "--assume-unchanged", "--", *dirty)
    assert not BB.git(d, "status", "--porcelain").stdout.strip(), "snapshot not clean"
    return d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-cache", type=Path, required=True)
    ap.add_argument("--pairs", type=int, default=4000)
    ap.add_argument("--cap", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    import pyarrow.parquet as pq
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    P("# Notebook 4 rows: nebius/SWE-rebench-openhands-trajectories -> pairwise V2, thinking off, answer letter only")
    TB, name, bad_ids, bad_names = R.holdout()
    pf = pq.ParquetFile(NEB / "trajectories.parquet")
    t = pf.read(columns=LIGHT).to_pylist()
    for k, r in enumerate(t):
        r["row"] = k
    P(f"trajectories {len(t)}, issues {len({r['instance_id'] for r in t})}, repos {len({r['repo'] for r in t})}")
    meta = {}
    for f in sorted(NEB.glob("rebench-*.parquet")):
        for r in pq.read_table(f, columns=["instance_id", "repo", "base_commit", "problem_statement", "hints_text"]).to_pylist():
            meta.setdefault(r["instance_id"], r)
    cnt = collections.Counter()
    keep = []
    for r in t:
        if r["exit_status"] != "submit":
            cnt["not submit"] += 1
            continue
        if not (r["model_patch"] or "").strip():
            cnt["empty patch"] += 1
            continue
        i, rn = r["instance_id"], (r["repo"] or "").split("/")[-1].lower()
        if i in bad_ids or rn in bad_names or AU.repo_name_of_id(i) in bad_names:
            cnt["holdout id or repository"] += 1
            continue
        if i not in meta:
            cnt["no SWE-rebench task record"] += 1
            continue
        d = strip_tests(r["model_patch"])
        n = X.norm_code(d) if d.strip() else None
        if n is None:
            cnt["no non-test .py change"] += 1
            continue
        r.update(diff=d, norm=n, files=src_files(d))
        keep.append(r)
    P(f"filtered: {dict(cnt)}; kept {len(keep)} trajectories on {len({r['instance_id'] for r in keep})} issues")
    by = collections.defaultdict(list)
    for r in keep:
        by[r["instance_id"]].append(r)
    rng = random.Random(a.seed)
    cands, noisy = [], 0
    for i in sorted(by):
        rs = sorted(by[i], key=lambda r: r["trajectory_id"])
        res = collections.defaultdict(set)
        for r in rs:
            res[r["norm"]].add(bool(r["resolved"]))
        conflict = {n for n, v in res.items() if len(v) == 2}
        noisy += len(conflict)
        W, L = {}, {}
        for r in rs:
            if r["norm"] in conflict:
                continue
            if r["resolved"]:
                W.setdefault(r["norm"], r)
            else:  # representative loser: one that passes its own generated tests if any
                cur = L.get(r["norm"])
                if cur is None or ((r["pred_passes_gen_tests"] or 0) > 0 and not (cur["pred_passes_gen_tests"] or 0) > 0):
                    L[r["norm"]] = r
        ps = []
        for w in W.values():
            for l in L.values():
                tier = 2 * bool(w["files"] & l["files"]) + bool((l["pred_passes_gen_tests"] or 0) > 0)
                ps.append((tier, rng.random(), w, l))
        ps.sort(key=lambda x: (-x[0], x[1]))
        cands += ps[:a.cap]
    cands.sort(key=lambda x: (-x[0], x[1]))
    tiers = collections.Counter(x[0] for x in cands)
    P(f"issues with a winner and a loser: {len({x[2]['instance_id'] for x in cands})}; candidate pairs (cap {a.cap} per "
      f"issue) {len(cands)}; changes seen both resolved and unresolved (dropped) {noisy}")
    P("   tiers (same source file, loser passes its own tests): " + ", ".join(
        f"{('same file' if k >= 2 else 'other files')} + {('passes' if k % 2 else 'no pass')} {tiers[k]}" for k in (3, 2, 1, 0)))
    sel = cands[:a.pairs]
    need = sorted({x[2]["instance_id"] for x in sel})
    P(f"selected {len(sel)} pairs on {len(need)} issues, {len({meta[i]['repo'] for i in need})} repos")

    # trajectories of the selected runs: test evidence
    rows_needed = {x[2]["row"] for x in sel} | {x[3]["row"] for x in sel}
    ev = {}
    t0 = time.time()
    base = 0
    for g in range(pf.num_row_groups):
        n = pf.metadata.row_group(g).num_rows
        want = [k for k in range(base, base + n) if k in rows_needed]
        if want:
            tab = pf.read_row_group(g, columns=["trajectory"]).column("trajectory")
            for k in want:
                ev[k] = evidence(tab[k - base].as_py())
        base += n
    P(f"test evidence read for {len(ev)} runs in {time.time() - t0:.0f} s; runs with some test run: "
      f"{sum(1 for v in ev.values() if v)}")

    # render per issue on a fresh shallow checkout, in parallel; the checkout is removed after
    a.snap_cache.mkdir(parents=True, exist_ok=True)
    rendered, failed = {}, {}
    lock = threading.Lock()
    per_issue = collections.defaultdict(set)
    for x in sel:
        per_issue[x[2]["instance_id"]] |= {x[2]["row"], x[3]["row"]}
    rowmap = {r["row"]: r for r in keep}

    def work(i):
        try:
            d = fetch(i, meta[i], a.snap_cache)
        except Exception as e:  # noqa: BLE001
            with lock:
                failed[i] = f"{type(e).__name__}: {e}"[:200]
            return
        try:
            for k in per_issue[i]:
                r = rowmap[k]
                c = {"files": sorted(X.split_files(r["diff"])), "diff": r["diff"], "tests": ev.get(k, [])}
                c.update(R.render(d, c))
                c.pop("diff")
                with lock:
                    rendered[k] = c
        except Exception as e:  # noqa: BLE001
            with lock:
                failed[i] = f"render {type(e).__name__}: {e}"[:200]
        finally:
            shutil.rmtree(d, ignore_errors=True)

    t0 = time.time()
    with cf.ThreadPoolExecutor(a.workers) as ex:
        for n_done, _ in enumerate(ex.map(work, need), 1):
            if n_done % 100 == 0:
                print(f"   rendered {n_done}/{len(need)} issues ({time.time() - t0:.0f} s, failed {len(failed)})", flush=True)
    P(f"rendering: {len(need) - len(failed)}/{len(need)} issues in {time.time() - t0:.0f} s; failed {len(failed)} "
      f"{collections.Counter(v.split(':')[0] for v in failed.values()).most_common(4)}")
    P(f"   candidates applied to the snapshot: {sum(c['apply_ok'] for c in rendered.values())}/{len(rendered)}")

    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(BB.TOKENIZER))
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    answer = enc(V.ANSWER)
    letter = {L_: enc(V.ANSWER + " " + L_)[-1] for L_ in "AB"}
    UP.mkdir(parents=True, exist_ok=True)
    nrows, toks, skipped, pairs_out = 0, [], collections.Counter(), []
    with gzip.open(UP / "rows-nb4.jsonl.gz", "wt") as fo, open(UP / "pairs-nb4.jsonl", "w") as fp:
        for rank, (tier, _, w, l) in enumerate(sel):
            i = w["instance_id"]
            if w["row"] not in rendered or l["row"] not in rendered:
                skipped["issue not rendered"] += 1
                continue
            task = {"issue": meta[i]["problem_statement"], "hints": (meta[i].get("hints_text") or "").strip()}
            cw, cl = rendered[w["row"]], rendered[l["row"]]
            pid = hashlib.sha1(f"{i}|{w['norm']}|{l['norm']}".encode()).hexdigest()[:10]
            out = []
            for win_letter, (ca, cb) in (("A", (cw, cl)), ("B", (cl, cw))):
                ids = enc(V.chat_text(V.SYSTEM, V.user_text(task, ca, cb, "v2"), False)) + answer
                if len(ids) + 1 > MAX_TOKENS:
                    break
                out.append({"id": f"nb4-{pid}-{win_letter}", "instance_id": i, "repo": meta[i]["repo"], "pair_rank": len(pairs_out),
                            "input_ids": ids + [letter[win_letter]], "labels": [-100] * len(ids) + [letter[win_letter]],
                            "n_tokens": len(ids) + 1, "answer": win_letter})
            if len(out) < 2:
                skipped[f"longer than {MAX_TOKENS} tokens"] += 1
                continue
            for o in out:
                fo.write(json.dumps(o) + "\n")
                toks.append(o["n_tokens"])
            nrows += 2
            pairs_out.append(pid)
            fp.write(json.dumps({"pair_rank": len(pairs_out) - 1, "pair": pid, "instance_id": i, "repo": meta[i]["repo"], "tier": tier,
                                 "winner": {"trajectory_id": w["trajectory_id"], "pred_passes_gen_tests": w["pred_passes_gen_tests"]},
                                 "loser": {"trajectory_id": l["trajectory_id"], "pred_passes_gen_tests": l["pred_passes_gen_tests"]},
                                 "source": "nebius/SWE-rebench-openhands-trajectories (cc-by-4.0), labels = its resolved field",
                                 "prompt": "verifier_zs V2 pairwise, thinking off"}) + "\n")
    order = list(toks)  # file order: pair rank
    toks.sort()
    P(f"\nrows: {nrows} = {len(pairs_out)} pairs x 2 orders on {len({json.loads(l)['instance_id'] for l in open(UP / 'pairs-nb4.jsonl')})} "
      f"issues; skipped pairs {dict(skipped)}")
    P(f"   tokens per row: median {toks[len(toks) // 2]}, p90 {toks[int(0.9 * len(toks))]}, max {toks[-1]}, total {sum(toks):,}")
    P("   training time per epoch on one L4 (estimate at Notebook 2's measured 1,518,224 trained-through tokens in 2,304 s):")
    for n in sorted({500, 1000, 1400, 2000, 3000, len(pairs_out)}):
        if n <= len(pairs_out):
            P(f"      first {n:5d} pairs ({2 * n} rows): {sum(order[:2 * n]) * 2304 / 1518224 / 3600:.1f} h per epoch")
    P(f"holdout check: {sum(1 for l in open(UP / 'pairs-nb4.jsonl') if (lambda p: p['instance_id'] in bad_ids or p['repo'].split('/')[-1].lower() in bad_names)(json.loads(l)))} pairs touch the holdout")
    (UP / "rows-nb4-summary.txt").write_text("\n".join(lines) + "\n")
    print("wrote", UP)
    return 0


if __name__ == "__main__":
    sys.exit(main())
