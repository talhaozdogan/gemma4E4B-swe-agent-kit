#!/usr/bin/env python3
"""Training rows for Notebooks 2 and 3 of the verifier suite (user 2026-11-30): pairwise V2 judge, thinking off,
loss on the answer letter only. CPU only.

    .venv/bin/python -I kaggle/colab/verifier-zs/nb23_rows.py [--snap-cache <dir>]

Pairs come from the same sources, holdout and cleaning as nb23_audit.py (every pool, eval and dev id and repository
removed; a change seen both resolved and unresolved is dropped; one representative run per distinct normalised change):
  nb2   winner = an E4B change that resolves (plain, hinted or replay run)   x loser = an E4B change that does not
  nb3   winner = a teacher change that resolves                               x loser = the same E4B losers
Only the winner's source differs between the two notebooks.

Each pair gives two rows, winner as Candidate A and winner as Candidate B, so position never predicts the answer.
A row is exactly what the zero-shot scorer feeds the model with thinking off: verifier_zs.chat_text(SYSTEM,
user_text(task, A, B, "v2"), think=False) tokenized, then the tokens of "Answer: Candidate", then the letter. Only the
letter is labelled (labels -100 elsewhere), so the loss is on one token per row.
Candidates are rendered as in build_bench.py: the change applied to the repository at the task's base commit, the diff
with 8 context lines, the code around each change, and the test runs from that run's own trace (V2). Repository
snapshots come from the local environment packs; a task not in a pack is fetched from GitHub at its base commit.

Writes data/verifier/nb23-in-upload/: rows-nb2.jsonl, rows-nb3.jsonl (input_ids, labels, n_tokens, id, instance_id,
provenance), rows-summary.txt; plus the files the Colab cell needs (bench.jsonl, train_lora.py, verifier_zs.py,
vmetrics.py, nb23_eval.py).
"""
import argparse
import collections
import hashlib
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import build_bench as BB  # noqa: E402  (render, trace_signals; imports x3_state and verifier_zs)
import nb23_audit as AU  # noqa: E402  (sources, holdout helpers)

X, V = BB.X, BB.V
UP = ROOT / "data/verifier/nb23-in-upload"
MAX_TOKENS = 16_000
E4B = ("E4B plain", "E4B hinted", "E4B replay")


def holdout():
    TB = {json.loads(l)["instance_id"]: json.loads(l) for l in open(AU.B / "tasks.jsonl")}
    pool = {json.loads(l)["iid"] for l in open(ROOT / "data/verifier/zs-bench/bench.jsonl")}
    ev, dv = AU.ids_of(ROOT / "eval/eval.txt"), AU.ids_of(ROOT / "eval/dev.txt")
    name = lambda i: (TB[i]["repo"].split("/")[-1].lower() if i in TB and TB[i].get("repo") else AU.repo_name_of_id(i))
    return TB, name, pool | ev | dv, {name(i) for i in pool} | {AU.repo_name_of_id(i) for i in ev | dv}


def collect(TB, name, bad_ids, bad_names):
    """iid -> list of runs (source, folder, norm, resolved, diff), holdout removed, as nb23_audit counts them."""
    runs = collections.defaultdict(list)
    for src, dirs in AU.SOURCES.items():
        for d in dirs:
            for l in open(d / "results.jsonl"):
                r = json.loads(l)
                i = r["instance_id"]
                if i in bad_ids or name(i) in bad_names or not isinstance(r.get("resolved"), bool):
                    continue
                pf = d / "patches" / f"{i}.patch"
                diff = pf.read_text(errors="replace") if pf.exists() else ""
                n = X.norm_code(diff) if diff.strip() else None
                if n is None:
                    continue
                runs[i].append({"src": src, "dir": d, "norm": n, "resolved": r["resolved"], "diff": diff})
    return runs


def pairs_for(rs, win_src):
    """(winners, losers): one representative run per distinct change (first in source/folder order)."""
    res = collections.defaultdict(set)
    for r in rs:
        res[r["norm"]].add(r["resolved"])
    conflict = {n for n, v in res.items() if len(v) == 2}
    allwin = {r["norm"] for r in rs if r["resolved"]}
    rep = {}
    W, L = {}, {}
    for r in sorted(rs, key=lambda r: (list(AU.SOURCES).index(r["src"]), str(r["dir"]))):
        if r["norm"] in conflict:
            continue
        if r["resolved"] and r["src"] in win_src:
            W.setdefault(r["norm"], r)
        elif not r["resolved"] and r["src"] in E4B and r["norm"] not in allwin:
            L.setdefault(r["norm"], r)
    return list(W.values()), list(L.values())


def snapshot(iid, TB, packs, cache: Path) -> Path:
    """A clean git checkout of the task's repository at its base commit (cached)."""
    d = cache / iid
    if (d / ".git").exists() and not BB.git(d, "status", "--porcelain").stdout.strip():
        return d
    shutil.rmtree(d, ignore_errors=True)  # scratch cache only (never under data/)
    d.mkdir(parents=True)
    if iid in packs:
        with tarfile.open(packs[iid]) as tf:
            inner = tf.extractfile(f"pool/snapshots/{iid}.tgz")
            with tempfile.TemporaryDirectory() as td:
                Path(td, "s.tgz").write_bytes(inner.read())
                with tarfile.open(Path(td, "s.tgz")) as t2:
                    t2.extractall(d, filter="data")
        src = "pack"
    else:
        t = TB[iid]
        url = f"https://github.com/{t['repo']}.git"
        for cmd in (["git", "init", "-q"], ["git", "fetch", "-q", "--depth", "1", url, t["base_commit"]],
                    ["git", "checkout", "-q", "FETCH_HEAD"]):
            r = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(f"{iid}: {' '.join(cmd[:3])} failed: {r.stderr[-300:]}")
        src = "github"
    ignored = set()
    for _ in range(5):  # files the repository's .gitattributes rewrites on checkout (line endings): out of status
        BB.git(d, "update-index", "-q", "--refresh")
        dirty = [e[3:] for e in BB.git(d, "status", "--porcelain", "-z").stdout.split("\0") if e.strip()]
        if not dirty:
            break
        BB.git(d, "update-index", "--assume-unchanged", "--", *dirty)
        ignored |= set(dirty)
    if ignored:
        src += f" ({len(ignored)} line-ending files ignored)"
    assert not BB.git(d, "status", "--porcelain").stdout.strip(), f"{iid}: snapshot not clean"
    (cache / f"{iid}.src").write_text(src)
    return d


def render(repo: Path, c: dict):
    """build_bench.render with one difference: the snapshot is restored with git checkout / clean instead of
    `git apply -R`, which leaves a CRLF file rewritten with LF endings (mill1000__midea-msmart-180). Same output."""
    diff = c["diff"]
    r = BB.git(repo, "apply", "--whitespace=nowarn", "-", inp=diff)
    if r.returncode != 0:
        return {"diff_u8": diff, "diff_note": "(saved diff shown with its own context: it did not apply to the snapshot)",
                "snippets": [], "snippet_note": "", "apply_ok": False}
    files = sorted(X.split_files(diff))
    new = [f for f in files if (repo / f).exists() and BB.git(repo, "ls-files", "--error-unmatch", "--", f).returncode != 0]
    try:
        if new:
            BB.git(repo, "add", "-N", "--", *new)
        d8 = BB.git(repo, "diff", f"-U{BB.DIFF_CONTEXT}", "--no-color", "--", *files).stdout
        if new:
            BB.git(repo, "reset", "-q", "--", *new)
        snips, notes, nsn = BB.snippets_for(repo, d8)
    finally:
        BB.git(repo, "apply", "-R", "--whitespace=nowarn", "-", inp=diff)  # build_bench's own revert first
        BB.git(repo, "update-index", "-q", "--refresh")
        if BB.git(repo, "status", "--porcelain").stdout.strip():  # e.g. CRLF rewritten as LF: restore from git
            old = [f for f in files if f not in new and BB.git(repo, "ls-files", "--error-unmatch", "--", f).returncode == 0]
            if old:
                BB.git(repo, "checkout", "-q", "--", *old)
            for f in new:
                p = repo / f
                if p.is_dir() and not p.is_symlink():
                    shutil.rmtree(p)
                elif p.exists() or p.is_symlink():
                    p.unlink()
            BB.git(repo, "update-index", "-q", "--refresh")
        assert not BB.git(repo, "status", "--porcelain").stdout.strip(), "snapshot not clean after restore"
    lines = d8.splitlines()
    note = ""
    if len(lines) > BB.MAX_DIFF_LINES:
        note = f"(diff cut at {BB.MAX_DIFF_LINES} of {len(lines)} lines)"
        d8 = "\n".join(lines[:BB.MAX_DIFF_LINES])
    sn_note = " ".join(notes) + (f" ({nsn - BB.MAX_SNIPPETS} more changed functions not shown)" if nsn > BB.MAX_SNIPPETS else "")
    return {"diff_u8": d8, "diff_note": note, "snippets": snips, "snippet_note": sn_note.strip(), "apply_ok": True}


def candidate(r, repo: Path):
    steps = json.loads((r["dir"] / "traces" / f"trace_{r['iid']}.json").read_text())["steps"]
    c = {"files": sorted(X.split_files(r["diff"])), "diff": r["diff"], "tests": BB.trace_signals(steps)["evidence"]}
    c.update(render(repo, c))
    c.pop("diff")
    return c


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--snap-cache", type=Path, default=Path(tempfile.gettempdir()) / "nb23-snap-cache")
    a = ap.parse_args()
    a.snap_cache.mkdir(parents=True, exist_ok=True)
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(BB.TOKENIZER))
    enc = lambda s: tk.encode(s, add_special_tokens=False).ids
    answer = enc(V.ANSWER)
    letter = {}
    for L_ in "AB":
        x = enc(V.ANSWER + " " + L_)
        assert x[:-1] == answer
        letter[L_] = x[-1]
    bos = tk.token_to_id("<bos>")

    TB, name, bad_ids, bad_names = holdout()
    runs = collect(TB, name, bad_ids, bad_names)
    for i, rs in runs.items():
        for r in rs:
            r["iid"] = i
    packs = {}
    for tj in sorted((ROOT / "data/pool/packdata").glob("pool-env-pack-*/tasks.jsonl")):
        for l in open(tj):
            packs.setdefault(json.loads(l)["instance_id"], tj.parent / "pool-data.tar")
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    P("# Verifier training rows (pairwise V2, thinking off, answer letter only)")
    UP.mkdir(parents=True, exist_ok=True)
    rendered = {}  # (iid, folder) -> candidate block fields
    for run, win_src in (("nb2", set(E4B)), ("nb3", {"teacher"})):
        rows, skipped, tasks, srcs = [], collections.Counter(), set(), collections.Counter()
        for i in sorted(runs):
            W, L = pairs_for(runs[i], win_src)
            if not (W and L):
                continue
            assert i not in bad_ids and name(i) not in bad_names
            repo = snapshot(i, TB, packs, a.snap_cache)
            task = {"issue": TB[i]["problem_statement"], "hints": (TB[i].get("hints_text") or "").strip()}
            for r in W + L:
                k = (i, str(r["dir"]))
                if k not in rendered:
                    rendered[k] = candidate(r, repo)
            for w in W:
                for l in L:
                    cw, cl = rendered[(i, str(w["dir"]))], rendered[(i, str(l["dir"]))]
                    pid = hashlib.sha1(f"{i}|{w['norm']}|{l['norm']}".encode()).hexdigest()[:10]
                    for win_letter, (ca, cb) in (("A", (cw, cl)), ("B", (cl, cw))):
                        ids = enc(V.chat_text(V.SYSTEM, V.user_text(task, ca, cb, "v2"), False)) + answer
                        assert ids[0] == bos, (i, ids[:3])
                        if len(ids) + 1 > MAX_TOKENS:
                            skipped["longer than %d tokens" % MAX_TOKENS] += 1
                            continue
                        rows.append({"id": f"{run}-{pid}-{win_letter}", "instance_id": i, "repo": TB[i]["repo"],
                                     "input_ids": ids + [letter[win_letter]],
                                     "labels": [-100] * len(ids) + [letter[win_letter]],
                                     "n_tokens": len(ids) + 1, "answer": win_letter,
                                     "provenance": {"winner": {"source": w["src"], "run": str(w["dir"].relative_to(ROOT))},
                                                    "loser": {"source": l["src"], "run": str(l["dir"].relative_to(ROOT))},
                                                    "labels": "harness grading (resolved) of each run",
                                                    "prompt": "verifier_zs V2 pairwise, thinking off"}})
                        tasks.add(i)
                        srcs[(w["src"], l["src"])] += 1
        with open(UP / f"rows-{run}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        n = sorted(r["n_tokens"] for r in rows)
        snap_src = collections.Counter((a.snap_cache / f"{i}.src").read_text() for i in tasks)
        applied = sum(1 for k, c in rendered.items() if k[0] in tasks and c["apply_ok"])
        P(f"\n{run}: {len(rows)} rows = {len(rows) // 2} pairs x 2 orders, {len(tasks)} tasks, "
          f"{len({name(i) for i in tasks})} repos; answer A {sum(r['answer'] == 'A' for r in rows)} / B "
          f"{sum(r['answer'] == 'B' for r in rows)}; skipped {dict(skipped)}")
        P(f"   tokens per row: median {n[len(n) // 2]}, p90 {n[int(0.9 * len(n))]}, max {n[-1]}, total {sum(n):,}; "
          f"labelled tokens {len(rows)}")
        P(f"   rows by (winner, loser) source: {dict(sorted((f'{a_} > {b_}', v) for (a_, b_), v in srcs.items()))}")
        P(f"   snapshots: {dict(snap_src)}; candidates applied to the snapshot {applied}/"
          f"{sum(1 for k in rendered if k[0] in tasks)}")
    t2 = {json.loads(l)["instance_id"] for l in open(UP / "rows-nb2.jsonl")}
    t3 = {json.loads(l)["instance_id"] for l in open(UP / "rows-nb3.jsonl")}
    P(f"\ntasks in both notebooks: {len(t2 & t3)}; holdout check (pool/eval/dev id or repository in the rows): "
      f"{sum(1 for i in t2 | t3 if i in bad_ids or name(i) in bad_names)}")
    leak = sum(1 for c in rendered.values() for v in ("v2",)
               if re.search(r"swegemma_sandbox", V.candidate_block(c, "A", v)))
    P(f"candidate blocks with a sandbox path: {leak}")
    (UP / "rows-summary.txt").write_text("\n".join(lines) + "\n")
    shutil.copy(ROOT / "data/verifier/zs-bench/bench.jsonl", UP / "bench.jsonl")
    shutil.copy(ROOT / "training/sft/train_lora.py", UP / "train_lora.py")
    for f in ("verifier_zs.py", "vmetrics.py", "nb23_eval.py"):
        if (HERE / f).exists():
            shutil.copy(HERE / f, UP / f)
    (UP / "dataset-metadata.json").write_text(json.dumps({"title": "verifier-nb23-in", "id": "ozdogant/verifier-nb23-in",
                                                         "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
    print("wrote", UP, sorted(p.name for p in UP.iterdir()))
    return 0


if __name__ == "__main__":
    sys.exit(main())
