#!/usr/bin/env python3
"""Stage 0 diagnostics of the verifier suite (user 2026-11-30), CPU only, from saved files:

  H0a  gating and truncation: the four zero-shot settings of ozdogant/verifier-zs-out (data/verifier/zs-out-1)
       re-scored with the strict agreement rule (vmetrics.py: discrete answers, Stage 1 overridden only when both
       orders agree, any flip keeps Stage 1), plus accuracy when the thought finished vs hit the 1,024-token budget.
  H0b  Stage 1 leak: every solving change Stage 1 puts out of the verifier's reach, why, and Stage 1 / ceilings under
       two rule changes, alone and together: (A) a change is invalid only when it touches test files ONLY (the grader
       strips test files before applying a patch, harness verification.strip_protected_files_from_patch), judged
       from the diff itself; (B) the failed-test filter off, or used only as a tiebreak after the group size.
  H0c  error taxonomy: the tasks the verifier broke in all four settings, dumped in full for reading
       (data/verifier/exp0/h0c-cases.md); the classification is written by hand into the lab notebook.

    .venv/bin/python -I kaggle/colab/verifier-zs/exp0_diagnostics.py

Writes data/verifier/exp0/report.txt and h0c-cases.md. Pool tasks only (no eval task is read).
"""
import collections
import itertools
import json
import sys
import warnings
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
warnings.filterwarnings("ignore")
import build_bench as BB  # noqa: E402  (pools from the saved runs; X = the frozen x3_state)
import vmetrics as M  # noqa: E402

X = BB.X
BENCH = ROOT / "data/verifier/zs-bench/bench.jsonl"
ZS = ROOT / "data/verifier/zs-out-1"
OUT = ROOT / "data/verifier/exp0"
TAGS = ("v1-think0", "v1-think1024", "v2-think0", "v2-think1024")
H0C = (("E030", "lidatong__dataclasses-json-426"), ("E019x3", "redis__redis-py-3264"),
       ("E019x3", "softlayer__softlayer-python-2188"))


# ---------------------------------------------------------------------------------------------- H0b: rule variants
def valid_v(c, vrule):
    if not c.get("nonempty"):
        return False
    if vrule == "flag":  # the frozen rule: the candidate's touched_tests field (E030: from the diff; E019: from check-patch)
        return not c.get("touched_tests")
    return any(not X.PROTECTED.search(f) for f in c["files"])  # "src": invalid only when every changed file is a test file


def rank_v(cands, vrule="flag", filt="drop"):
    """x3_state.rank with the two switches; ("flag", "drop") is the frozen rule (checked against X.rank)."""
    v = [c for c in cands if valid_v(c, vrule)]
    if not v:
        return [], "no valid candidate"
    fin = [c for c in v if not c.get("crashed")]
    cr = [c for c in v if c.get("crashed")]
    if not fin:
        return [(c, 1) for c in sorted(cr, key=lambda c: (1 if c.get("failed_tests") else 0, c["k"]))], "crashed only"
    if filt == "drop":
        ok = [c for c in fin if not c.get("failed_tests")]
        keep = ok or fin
        key = lambda c, s: (-s[c["norm"]], 0 if c.get("clean") else 1, c["k"])
    elif filt == "off":
        keep = fin
        key = lambda c, s: (-s[c["norm"]], 0 if c.get("clean") else 1, c["k"])
    else:  # "tiebreak": group size first, then no failed tests, then clean, then earliest
        keep = fin
        key = lambda c, s: (-s[c["norm"]], 1 if c.get("failed_tests") else 0, 0 if c.get("clean") else 1, c["k"])
    size = collections.Counter(c["norm"] for c in keep)
    order = sorted(keep, key=lambda c: key(c, size))
    return [(c, size[c["norm"]]) for c in order], ""


def stage1_v(cands, vrule, filt):
    ranked, _ = rank_v(cands, vrule, filt)
    order = [c for c, _ in ranked] or sorted([c for c in cands if c.get("nonempty")], key=lambda c: (bool(c.get("crashed")), c["k"]))
    pick = order[0] if order else None
    if not any(valid_v(c, vrule) and not c.get("crashed") for c in cands):
        return pick, "none" if pick is None else "crashed_or_invalid_only", []
    reps = []
    for c, _ in ranked:
        if all(r["norm"] != c["norm"] for r in reps):
            reps.append(c)
    shape = tuple(sorted(collections.Counter(c["norm"] for c, _ in ranked).values(), reverse=True))
    kind = {(1,): "single", (2,): "agree", (3,): "all3", (2, 1): "2v1", (1, 1): "tie2", (1, 1, 1): "tie3"}[shape]
    return pick, kind, reps


def h0b(P, ids, pools):
    P("## H0b  Stage 1 leak: solving changes Stage 1 puts out of the verifier's reach\n")
    for pool, pp in pools:
        same = sum([c["k"] for c, _ in rank_v(pp[i]["cands"])[0]] == [c["k"] for c, _ in X.rank([dict(c) for c in pp[i]["cands"]])[0]] for i in ids)
        P(f"{pool}: frozen rule re-implemented here = x3_state.rank on {same}/75 tasks")
    P("")
    for pool, pp in pools:
        for i in ids:
            cs = pp[i]["cands"]
            if not any(c["solved"] for c in cs):
                continue
            pick, kind, reps = stage1_v(cs, "flag", "drop")
            if (pick and pick["solved"]) or (kind in M.SPLITS and any(r["solved"] for r in reps)):
                continue
            P(f"{pool} {i}: Stage 1 split {kind}, pick run {pick and pick['k']} (solves: {bool(pick and pick['solved'])})")
            for c in cs:
                test_files = [f for f in c["files"] if X.PROTECTED.search(f)]
                why = []
                if not c["nonempty"]:
                    why.append("empty")
                elif c.get("touched_tests"):
                    why.append("invalid: touched_tests flag" + (f" (diff test files {test_files})" if test_files else
                                                                " (from the run's last check-patch message; the saved diff has no test file)"))
                if c.get("failed_tests") and c["nonempty"]:
                    lf = c.get("last_failed") or []
                    why.append("failed-test filter" + (f" ({len(lf)} failed: {', '.join(x.split('::')[-1] for x in lf[:3])})" if lf else ""))
                if c.get("crashed"):
                    why.append("crashed")
                P(f"   run {c['k']}: solves {c['solved']}, files {c['files']}, {'; '.join(why) or 'kept'}")
    P("")
    P("Variants (A = invalid only when the change touches test files only, judged from the diff; B = failed-test filter):")
    P(f"{'rule':34s} {'pool':7s} {'stage1':>6s} {'+W':>3s} {'-L':>3s} {'ceiling ties':>12s} {'ceiling +2v1':>12s} {'any run':>7s}  splits")
    base = {}
    for vrule, filt, name in (("flag", "drop", "frozen (flag, filter drops)"), ("src", "drop", "A only"),
                              ("flag", "off", "B off only"), ("flag", "tiebreak", "B tiebreak only"),
                              ("src", "off", "A + B off"), ("src", "tiebreak", "A + B tiebreak")):
        for pool, pp in pools:
            s1 = c_t = c_a = anyrun = 0
            W, L = [], []
            kinds = collections.Counter()
            for i in ids:
                cs = pp[i]["cands"]
                pick, kind, reps = stage1_v(cs, vrule, filt)
                kinds[kind] += 1
                got = bool(pick and pick["solved"])
                s1 += got
                c_t += got or (kind in ("tie2", "tie3") and any(r["solved"] for r in reps))
                c_a += got or (kind in M.SPLITS and any(r["solved"] for r in reps))
                anyrun += any(c["solved"] for c in cs)
                b = base.setdefault((pool, i), got)
                if got and not b:
                    W.append(i)
                elif b and not got:
                    L.append(i)
            P(f"{name:34s} {pool:7s} {s1:6d} {len(W):3d} {len(L):3d} {c_t:12d} {c_a:12d} {anyrun:7d}  "
              + " ".join(f"{k} {kinds[k]}" for k in ("tie2", "tie3", "2v1")))
            if W or L:
                P(f"{'':34s}   won {W}  lost {L}")
    P("")


# ---------------------------------------------------------------------------------------------- H0a
def h0a(P, bench):
    P("## H0a  strict agreement gating on the saved zero-shot runs (discrete answers, any flip keeps Stage 1)\n")
    soft = json.loads((ZS / "report.json").read_text())
    for tag in TAGS:
        calls = M.calls_from_zs([json.loads(l) for l in open(ZS / f"pairs-{tag}.jsonl")])
        r = M.report(bench, calls, "pair", tag)
        for line in M.summary_lines(r):
            P(line)
        s = next(x for x in soft if x["tag"] == tag)
        P("    averaged-probability rule of the first report, for comparison: " + "; ".join(
            f"{k} {s[k]['verifier']} (+{len(s[k]['wins'])} -{len(s[k]['losses'])})" for k in
            ("ties-only E019x3", "ties-only E030", "ties+2v1 E019x3", "ties+2v1 E030")))
        P("    gate outcome (tasks): " + "; ".join(f"{k} {v['reasons']}" for k, v in r["tasks"].items()))
        P("    wins/losses: " + "; ".join(f"{k} +{v['wins']} -{v['losses']}" for k, v in r["tasks"].items() if v["wins"] or v["losses"]))
        if "thinking" in r:
            t = r["thinking"]
            P(f"    thinking: finished on its own {t['thoughts finished']}; decisive-pair calls right: "
              + ", ".join(f"{k} {v}" for k, v in t["calls on decisive pairs"].items())
              + "; decisive pairs right: " + ", ".join(f"{k} {v}" for k, v in t["decisive pairs"].items()))
        lat = r["latency"]["per split task"]
        P("    (4) per split task: " + ", ".join(f"{k} {v['calls']} calls {v['seconds mean']:.0f} s" for k, v in lat.items()))
        P("")


# ---------------------------------------------------------------------------------------------- H0c
def h0c(P, bench, pools):
    P("## H0c  tasks broken in all four settings: dumped to h0c-cases.md\n")
    B = {(t["pool"], t["iid"]): t for t in bench}
    zs = {tag: M.by_task(M.calls_from_zs([json.loads(l) for l in open(ZS / f"pairs-{tag}.jsonl")])) for tag in TAGS}
    TB = {json.loads(l)["instance_id"]: json.loads(l) for l in (ROOT / "data/b/tasks.jsonl").open()}
    md = []
    for pool, iid in H0C:
        t = B[(pool, iid)]
        reps = t["reps"]
        P(f"{pool} {iid}: split {t['stage1']['split']} ({t['stage1']['note']}); reps: "
          + ", ".join(f"{r['id']} solves {r['solved']} (Stage 1 rank {r['stage1_rank']}, group {r['group']})" for r in reps))
        md += [f"# {pool} {iid}", "", f"Stage 1: {t['stage1']}", "", "## Issue", "", t["issue"].strip(), ""]
        gold = TB.get(iid, {}).get("patch", "")
        md += ["## Reference fix (pool task)", "", "```diff", gold.strip(), "```", ""]
        md += ["## Pair scores (P(x over y) in each order; the first is x shown as A)", ""]
        for tag in TAGS:
            for x, y in itertools.combinations([r["id"] for r in reps], 2):
                ps = [M.p_over(c, x, y) for c in zs[tag][(pool, iid)] if x in c["order"] and y in c["order"]]
                tt = [(c.get("thought_tokens"), c.get("thought_closed")) for c in zs[tag][(pool, iid)] if x in c["order"] and y in c["order"]]
                sx = next(r["solved"] for r in reps if r["id"] == x)
                sy = next(r["solved"] for r in reps if r["id"] == y)
                line = f"{tag:13s} {x}({'S' if sx else '-'}) vs {y}({'S' if sy else '-'}): " + ", ".join(f"{p:.3f}" for p in ps) + f"  thoughts {tt}"
                md.append("    " + line)
                P("   " + line)
        md.append("")
        for r in reps:
            md += [f"## Candidate {r['id']} (solves: {r['solved']}, Stage 1 rank {r['stage1_rank']}, group {r['group']})", "",
                   M_block(r), ""]
        P("")
    (OUT / "h0c-cases.md").write_text("\n".join(md))


def M_block(r):
    sys.path.insert(0, str(HERE))
    import verifier_zs as V
    return V.candidate_block(r, "X", "v2")


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    bench = [json.loads(l) for l in open(BENCH)]
    ids = sorted({t["iid"] for t in bench})
    assert len(ids) == 75
    pools = (("E030", BB.e030_pool(ids)), ("E019x3", BB.e019_pool(ids)))
    P("# Stage 0 diagnostics (CPU, saved files only)\n")
    h0a(P, bench)
    h0b(P, ids, pools)
    h0c(P, bench, pools)
    (OUT / "report.txt").write_text("\n".join(lines) + "\n")
    print("wrote", OUT / "report.txt", OUT / "h0c-cases.md")
    return 0


if __name__ == "__main__":
    sys.exit(main())
