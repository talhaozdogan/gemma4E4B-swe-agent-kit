#!/usr/bin/env python3
"""Data audit for Notebooks 2 and 3 of the verifier suite (user 2026-11-30; counts only, nothing is trained or written
besides the report). How many clean (winner, loser) patch pairs exist for training a pairwise verifier, after removing
every task whose instance_id OR repository appears in the 75-task verifier pool (s1 + s2) or in the frozen eval and
dev lists (the dev rule: no dev task is ever used for training).

Repositories are matched by name (the part after the slash, lowercased): eval and dev ids carry only the name
(<name>_<number>), so a name match is the safe side.

Sources (each a results.jsonl with a patches/ folder; resolved = the harness's own grading of that run):
  E4B plain    data/b/s1, s1b, p3x, pyz, hinted1/plain        (E4B runs without hints)
  E4B hinted   data/b/*/student/hinted                         (E4B runs with a teacher-written hint in the prompt)
  E4B replay   data/b/s2/replay, s2-j2/replay                  (E4B continuing after a teacher's correction)
  teacher      data/teacher/*/teacher/main                     (DeepSeek V4 runs in the harness; canaries left out)
Left out: s1-pre-merge (superseded by s1), audit/fake-hinted (mock), eval screens (no patches), the verifier cache
(pool runs).
A patch counts when it is non-empty and changes a non-test .py file (x3_state.norm_code, whitespace ignored, which
also merges identical patches). A loser is an unresolved patch whose normalised change differs from every resolving
patch on the task; a change seen both resolved and unresolved is dropped as noisy.

    .venv/bin/python -I kaggle/colab/verifier-zs/nb23_audit.py
"""
import collections
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT / "experiments/E031-step4-freeze/src"))
import x3_state as X  # noqa: E402

OUT = ROOT / "data/verifier/nb23-audit.txt"
B = ROOT / "data/b"
SOURCES = {
    "E4B plain": [B / "s1/student", B / "s1b/student", B / "p3x/student", B / "pyz/student", B / "hinted1/student/plain"],
    "E4B hinted": sorted(p.parent for p in B.glob("*/student/hinted/results.jsonl")),
    "E4B replay": [B / "s2/replay", B / "s2-j2/replay"],
    "teacher": sorted(p.parent for p in (ROOT / "data/teacher").glob("*/teacher/main/results.jsonl")),
}


def ids_of(path):
    return {l.strip() for l in open(path) if l.strip() and not l.startswith("#")}


def repo_name_of_id(iid):
    if "__" in iid:  # owner__name-123
        return iid.split("__", 1)[1].rsplit("-", 1)[0].lower()
    return iid.rsplit("_", 1)[0].lower()  # eval / dev: name_123


def main() -> int:
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    TB = {json.loads(l)["instance_id"]: json.loads(l) for l in open(B / "tasks.jsonl")}
    pool = {json.loads(l)["iid"] for l in open(ROOT / "data/verifier/zs-bench/bench.jsonl")}
    ev, dv = ids_of(ROOT / "eval/eval.txt"), ids_of(ROOT / "eval/dev.txt")
    name = lambda i: (TB[i]["repo"].split("/")[-1].lower() if i in TB and TB[i].get("repo") else repo_name_of_id(i))
    bad_ids = pool | ev | dv
    bad_names = {name(i) for i in pool} | {repo_name_of_id(i) for i in ev | dv}
    P("# NB2/NB3 data audit: clean (winner, loser) pairs after the holdout")
    P(f"excluded: {len(pool)} pool ids ({len({name(i) for i in pool})} repos), {len(ev)} eval + {len(dv)} dev ids "
      f"({len({repo_name_of_id(i) for i in ev | dv})} repos); {len(bad_names)} repository names in all")

    rows = collections.defaultdict(list)  # iid -> (source, norm, resolved)
    seen = collections.Counter()
    for src, dirs in SOURCES.items():
        for d in dirs:
            for l in open(d / "results.jsonl"):
                r = json.loads(l)
                i = r["instance_id"]
                seen[(src, "rows")] += 1
                if i in bad_ids:
                    seen[(src, "dropped: holdout id")] += 1
                    continue
                if name(i) in bad_names:
                    seen[(src, "dropped: holdout repo")] += 1
                    continue
                pf = d / "patches" / f"{i}.patch"
                diff = pf.read_text(errors="replace") if pf.exists() else ""
                n = X.norm_code(diff) if diff.strip() else None
                if not isinstance(r.get("resolved"), bool):
                    seen[(src, "dropped: no grading")] += 1
                    continue
                if n is None:
                    seen[(src, "dropped: empty or no source .py change")] += 1
                    continue
                seen[(src, "kept")] += 1
                rows[i].append((src, n, r["resolved"], str(d.relative_to(ROOT))))
    P("\nrows per source (runs):")
    for src in SOURCES:
        P(f"  {src:11s} " + ", ".join(f"{k} {seen[(src, k)]}" for k in ("rows", "dropped: holdout id", "dropped: holdout repo",
          "dropped: no grading", "dropped: empty or no source .py change", "kept")))
        P(f"  {'':11s} folders: {', '.join(str(d.relative_to(ROOT)) for d in SOURCES[src])}")

    def pairs(win_src, lose_src):
        tasks = npairs = nw = nl = noisy = 0
        repos, tasks_set = set(), set()
        for i, rs in rows.items():
            res = collections.defaultdict(set)
            for src, n, ok, _ in rs:
                res[n].add(ok)
            conflict = {n for n, v in res.items() if len(v) == 2}
            noisy += len(conflict)
            W = {n for src, n, ok, _ in rs if ok and src in win_src and n not in conflict}
            allwin = {n for src, n, ok, _ in rs if ok}
            L = {n for src, n, ok, _ in rs if not ok and src in lose_src and n not in conflict and n not in allwin}
            if W and L:
                tasks += 1
                npairs += len(W) * len(L)
                nw += len(W)
                nl += len(L)
                repos.add(name(i))
                tasks_set.add(i)
        pairs.last = tasks_set
        return tasks, len(repos), nw, nl, npairs, noisy

    P("\nclean pairs (distinct normalised changes; pairs = winners x losers per task):")
    P(f"  {'winner from':28s} {'loser from':22s} {'tasks':>5s} {'repos':>5s} {'winners':>7s} {'losers':>6s} {'pairs':>6s}")
    for wl, ws, ls in (("E4B plain", {"E4B plain"}, {"E4B plain"}),
                       ("E4B plain + hinted + replay", {"E4B plain", "E4B hinted", "E4B replay"}, {"E4B plain"}),
                       ("E4B plain + hinted + replay", {"E4B plain", "E4B hinted", "E4B replay"}, {"E4B plain", "E4B hinted", "E4B replay"}),
                       ("teacher", {"teacher"}, {"E4B plain"}),
                       ("teacher", {"teacher"}, {"E4B plain", "E4B hinted", "E4B replay"}),
                       ("teacher + all E4B", {"teacher", "E4B plain", "E4B hinted", "E4B replay"}, {"E4B plain", "E4B hinted", "E4B replay"})):
        lab = "E4B plain" if ls == {"E4B plain"} else "all E4B"
        t, rp, nw, nl, n, noisy = pairs(ws, ls)
        P(f"  {wl:28s} {lab:22s} {t:5d} {rp:5d} {nw:7d} {nl:6d} {n:6d}")
    packs = {}
    for tj in sorted((ROOT / "data/pool/packdata").glob("pool-env-pack-*/tasks.jsonl")):
        for l in open(tj):
            packs.setdefault(json.loads(l)["instance_id"], tj.parent.name)
    pairs({"teacher", "E4B plain", "E4B hinted", "E4B replay"}, {"E4B plain", "E4B hinted", "E4B replay"})
    pt = pairs.last
    P(f"\nrepository snapshots (needed to render the V1/V2 prompts): {sum(i in packs for i in pt)}/{len(pt)} pair tasks are in "
      f"a local environment pack ({dict(collections.Counter(packs[i] for i in pt if i in packs))})")
    allt = {i for i in rows}
    P(f"\ntasks with any kept patch: {len(allt)} ({len({name(i) for i in allt})} repos); changes seen both resolved and "
      f"unresolved (dropped as noisy): {pairs({'teacher', 'E4B plain', 'E4B hinted', 'E4B replay'}, {'E4B plain'})[5]}")
    leak = [i for i in allt if i in bad_ids or name(i) in bad_names]
    P(f"holdout check: kept tasks with a pool/eval/dev id or repository: {len(leak)}")
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
