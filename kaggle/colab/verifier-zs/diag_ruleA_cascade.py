#!/usr/bin/env python3
"""Two CPU diagnostics on saved outputs only (user 2026-12-01; no model, no GPU; same 75 pool tasks as every verifier
number so far, so these are diagnostics, not tuned choices):

  1. Rule A isolation: Stage 1 score, Stage 2 ceilings and split counts for the frozen rule, Rule A alone (a change is
     invalid only when every changed file is a test file; the failed-test filter still drops) and A + B tiebreak, on
     E030 and E019x3 (exp0_diagnostics.stage1_v, checked equal to x3_state.rank there), with the verifier calls each
     would need (pairwise, ties only: 2 per tie2, 6 per tie3).
  2. Cascade: per pair, the NB2 adapter (0.5 epoch, thinking off) decides when its two orders name the same candidate;
     only when they disagree are the saved zero-shot V2 thinking-1,024 calls for that pair used. Then the strict task
     rule (vmetrics.decide). Decisive pairs (/42), consistency (/160), whole-task gain, and time: every pair costs the
     NB2 calls, the flipped pairs also cost the two thinking calls (vmetrics.call_seconds; LoRA overhead not included).

    .venv/bin/python -I kaggle/colab/verifier-zs/diag_ruleA_cascade.py
Writes data/verifier/diag-ruleA-cascade.txt.
"""
import collections
import itertools
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE))
import exp0_diagnostics as E  # noqa: E402
import vmetrics as M  # noqa: E402

BB = E.BB
NB2 = ROOT / "data/verifier/nb2-out-1/verifier-nb2-out/eval/calls-adapter-e0.5.jsonl"
ZS = ROOT / "data/verifier/zs-out-1/pairs-v2-think1024.jsonl"
OUT = ROOT / "data/verifier/diag-ruleA-cascade.txt"


def rule_a(P, ids, pools):
    P("## 1. Rule A isolation (Stage 1 = the frozen select_best with the rule changed; ceilings = Stage 1 or a solving "
      "representative inside the verifier's splits)")
    P(f"{'rule':30s} {'pool':7s} {'stage1':>6s} {'ceil ties':>9s} {'ceil +2v1':>9s} {'tie2':>4s} {'tie3':>4s} {'2v1':>4s} "
      f"{'calls ties':>10s} {'calls +2v1':>10s}  changed vs frozen")
    base = {}
    for vrule, filt, name in (("flag", "drop", "frozen"), ("src", "drop", "A alone (filter still drops)"),
                              ("src", "tiebreak", "A + B tiebreak")):
        for pool, pp in pools:
            s1 = c_t = c_a = 0
            kinds = collections.Counter()
            W, L = [], []
            for i in ids:
                pick, kind, reps = E.stage1_v(pp[i]["cands"], vrule, filt)
                kinds[kind] += 1
                got = bool(pick and pick["solved"])
                s1 += got
                c_t += got or (kind in ("tie2", "tie3") and any(r["solved"] for r in reps))
                c_a += got or (kind in M.SPLITS and any(r["solved"] for r in reps))
                b = base.setdefault((pool, i), got)
                (W if got and not b else L if b and not got else []).append(i)
            ct = 2 * kinds["tie2"] + 6 * kinds["tie3"]
            P(f"{name:30s} {pool:7s} {s1:6d} {c_t:9d} {c_a:9d} {kinds['tie2']:4d} {kinds['tie3']:4d} {kinds['2v1']:4d} "
              f"{ct:10d} {ct + 2 * kinds['2v1']:10d}  +{len(W)} -{len(L)} {W + L if W or L else ''}")
    P("")


def cascade(P, bench):
    P("## 2. Cascade on saved outputs: NB2 adapter e0.5 (thinking off) first; zero-shot V2 thinking 1,024 only on the "
      "pairs where NB2's two orders disagree")
    nb2 = [json.loads(l) for l in open(NB2)]
    zs = M.calls_from_zs([json.loads(l) for l in open(ZS)])
    key = lambda c: (c["pool"], c["iid"], frozenset(c["order"]))
    g2, gz = collections.defaultdict(list), collections.defaultdict(list)
    for c in nb2:
        g2[key(c)].append(c)
    for c in zs:
        gz[key(c)].append(c)
    decision, executed = [], []
    flips = agree = 0
    flip_pairs = set()
    for t in bench:
        if t["stage1"]["split"] not in M.SPLITS:
            continue
        for x, y in itertools.combinations([r["id"] for r in t["reps"]], 2):
            k = (t["pool"], t["iid"], frozenset((x, y)))
            a, z = g2[k], gz[k]
            assert len(a) == 2 and len(z) == 2, k
            executed += a
            picks = [M.pick(c) for c in a]
            if None not in picks and picks[0] == picks[1]:
                decision += a
                agree += 1
            else:
                decision += z
                executed += z
                flips += 1
                flip_pairs.add(k)
    P(f"pairs: {agree + flips}; NB2 both orders agree {agree}, flip {flips} (thinking calls on those {flips} pairs only)")
    by_split = collections.Counter(t["stage1"]["split"] for t in bench for x, y in itertools.combinations([r["id"] for r in t["reps"]], 2)
                                   if (t["pool"], t["iid"], frozenset((x, y))) in flip_pairs)
    P(f"   flipped pairs by split: {dict(by_split)}")
    rows = []
    for tag, calls, cost in (("NB2 e0.5 alone", nb2, nb2), ("zero-shot V2 thinking 1,024 alone", zs, zs),
                             ("cascade", decision, executed)):
        r = M.report(bench, calls, "pair", tag)
        lat = M.latency(bench, cost)
        rows.append((tag, r, lat))
        T = r["tasks"]
        P(f"\n{tag}: (1) decisive {r['pairs']['decisive pairs right']}  (2) consistent {r['pairs']['order-swap consistent']}")
        for mode in M.MODES:
            cells = " | ".join(f"{pool} {T[f'{mode} {pool}']['verifier']}/75 ({T[f'{mode} {pool}']['stage1']} -> "
                               f"+{T[f'{mode} {pool}']['W']} -{T[f'{mode} {pool}']['L']})" for pool in ("E019x3", "E030"))
            mins = " / ".join(f"{lat[f'{mode} {pool}']['added minutes per 120 tasks']:.0f}" for pool in ("E019x3", "E030"))
            P(f"   (3) {mode:9s} {cells}   (4) +{mins} min per 120 tasks (E019x3 / E030)")
        P(f"   wins {T['ties-only E019x3']['wins'] + T['ties-only E030']['wins']}  losses "
          f"{T['ties-only E019x3']['losses'] + T['ties-only E030']['losses']} (ties only)")
    P("\n(4) is the sequential estimate from E030 scorer timings: NB2 calls are prompt-only (~0.4 s each); the LoRA engine"
      " was ~18% slower per call in Notebook 2, not included. Thinking calls use their saved thought lengths.")


def main() -> int:
    lines = []
    P = lambda s="": (print(s, flush=True), lines.append(s))
    bench = [json.loads(l) for l in open(E.BENCH)]
    ids = sorted({t["iid"] for t in bench})
    pools = (("E030", BB.e030_pool(ids)), ("E019x3", BB.e019_pool(ids)))
    P("# Rule A isolation and the NB2 -> thinking cascade (saved outputs, CPU)\n")
    rule_a(P, ids, pools)
    cascade(P, bench)
    OUT.write_text("\n".join(lines) + "\n")
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
