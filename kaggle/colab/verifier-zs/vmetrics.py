"""The four numbers every verifier-suite experiment reports (user 2026-11-30), computed one way for all of them (CPU,
standard library only, so the Colab notebooks and the local checks share it).

Inputs: the bench rows (bench.jsonl: per pool and task, Stage 1's decision and the representatives with labels) and
"call rows", one per model call:
    {"pool", "iid", "order": [candidate ids, in letter order A, B, C], "lp": {"A": logprob, "B": ..., "C": ...},
     "prompt_tokens", "thought_tokens", "thought_closed": True / False (None without thinking)}
A pairwise call shows 2 candidates; a listwise call shows all 2 or 3 candidates of the task.

(1) decisive pairs right (x/42): pairs where exactly one candidate solves. In each call that shows both, P(x over y) =
    the two letters' probabilities renormalised; averaged over those calls; right when above 0.5 toward the solver
    (exactly 0.5 is not right). For pairwise calls this is the verifier-zs report's number.
(2) order-swap consistency (x/160): pairs whose preferred candidate is the same in both calls (verifier-zs rule).
(3) bundle-realistic whole-task gain (+W -L): discrete answers only (each call's highest letter, as a greedy judge in
    the bundle would answer), and Stage 1 is overridden only when the calls agree:
      pairwise: every pair of the task got the same winner in both orders, and one candidate wins all its pairs;
      listwise: both calls picked the same candidate.
    A flip, an exact tie or a cycle keeps Stage 1's pick. Reported per pool and mode, against Stage 1.
(4) sequential latency (estimate): per call 0.31 s + 0.011 s per 1k prompt tokens + 17.33 s per 1k generated tokens
    (thought + 4 answer tokens): the least-squares fit of 4,355 E030 pool requests on Kaggle L4x4, one request at a
    time (about 58 generated tokens/s). Calls of one task run one after another, as they would inside the agent.
"""
import collections
import itertools
import math
import statistics

MODES = {"ties-only": ("tie2", "tie3"), "ties+2v1": ("tie2", "tie3", "2v1")}
SPLITS = ("tie2", "tie3", "2v1")
SEC_BASE, SEC_PER_KPROMPT, SEC_PER_KOUT, ANSWER_TOKENS = 0.31, 0.011, 17.33, 4
LETTERS = "ABC"


def by_task(calls):
    out = collections.defaultdict(list)
    for c in calls:
        out[(c["pool"], c["iid"])].append(c)
    return out


def p_over(call, x, y):
    """P(x over y) in this call (the two letters renormalised), or None if the call does not show both."""
    pos = {cid: LETTERS[k] for k, cid in enumerate(call["order"])}
    if x not in pos or y not in pos or not call.get("lp"):
        return None
    lx, ly = call["lp"][pos[x]], call["lp"][pos[y]]
    m = max(lx, ly)
    return math.exp(lx - m) / (math.exp(lx - m) + math.exp(ly - m))


def pick(call):
    """The candidate a greedy judge would name (highest letter); None on an exact tie."""
    if not call.get("lp"):  # prompt too long: no answer
        return None
    ls = LETTERS[:len(call["order"])]
    best = max(call["lp"][l] for l in ls)
    top = [k for k, l in enumerate(ls) if call["lp"][l] == best]
    return call["order"][top[0]] if len(top) == 1 else None


def decide(task, calls, fmt):
    """(chosen candidate id or None for Stage 1, reason) under the strict agreement rule."""
    reps = [r["id"] for r in task["reps"]]
    if fmt == "list":
        cs = [c for c in calls if len(c["order"]) == len(reps)]
        picks = [pick(c) for c in cs]
        if len(cs) < 2 or None in picks or len(set(picks)) != 1:
            return None, "flip"
        return picks[0], "agree"
    wins = collections.Counter()
    for x, y in itertools.combinations(reps, 2):
        cs = [c for c in calls if len(c["order"]) == 2 and set(c["order"]) == {x, y}]
        picks = [pick(c) for c in cs]
        if len(cs) < 2 or None in picks or len(set(picks)) != 1:
            return None, "flip"
        wins[picks[0]] += 1
    top = [r for r in reps if wins[r] == len(reps) - 1]
    return (top[0], "agree") if top else (None, "cycle")


def pair_metrics(bench, calls):
    """(1) and (2) over every pair of every split task (all three splits)."""
    bt = by_task(calls)
    dec = right = agree = npairs = 0
    for t in bench:
        if t["stage1"]["split"] not in SPLITS:
            continue
        solved = {r["id"]: r["solved"] for r in t["reps"]}
        for x, y in itertools.combinations([r["id"] for r in t["reps"]], 2):
            ps = [p for p in (p_over(c, x, y) for c in bt[(t["pool"], t["iid"])]) if p is not None]
            npairs += 1
            if len(ps) == 2 and (ps[0] > 0.5) == (ps[1] > 0.5):
                agree += 1
            if solved[x] != solved[y] and ps:
                dec += 1
                p = sum(ps) / len(ps)
                right += (p > 0.5 and solved[x]) or (p < 0.5 and solved[y])
            elif solved[x] != solved[y]:
                dec += 1
    return {"decisive pairs right": f"{right}/{dec}", "order-swap consistent": f"{agree}/{npairs}",
            "_right": right, "_dec": dec, "_agree": agree, "_pairs": npairs}


def task_scores(bench, calls, fmt):
    """(3) per mode and pool: Stage 1, verifier (strict agreement), oracle, wins, losses, overrides, reasons."""
    bt = by_task(calls)
    out = {}
    for mode, splits in MODES.items():
        for pool in sorted({t["pool"] for t in bench}):
            s1 = ver = orc = changed = n = 0
            wins, losses, why = [], [], collections.Counter()
            for t in bench:
                if t["pool"] != pool:
                    continue
                n += 1
                st = t["stage1"]
                s1 += st["pick_solved"]
                if st["split"] not in splits:
                    ver += st["pick_solved"]
                    orc += st["pick_solved"]
                    continue
                orc += bool(st["pick_solved"] or any(r["solved"] for r in t["reps"]))
                cid, reason = decide(t, bt[(pool, t["iid"])], fmt)
                why[reason] += 1
                solved = {r["id"]: r["solved"] for r in t["reps"]}
                got = st["pick_solved"] if cid is None else solved[cid]
                changed += cid is not None and cid != t["reps"][0]["id"]
                ver += got
                if got and not st["pick_solved"]:
                    wins.append(t["iid"])
                elif st["pick_solved"] and not got:
                    losses.append(t["iid"])
            out[f"{mode} {pool}"] = {"tasks": n, "stage1": s1, "verifier": ver, "oracle": orc, "W": len(wins), "L": len(losses),
                                     "net": len(wins) - len(losses), "changed pick": changed, "reasons": dict(why),
                                     "wins": wins, "losses": losses}
    return out


def call_seconds(c):
    return SEC_BASE + SEC_PER_KPROMPT * c.get("prompt_tokens", 0) / 1000 + \
        SEC_PER_KOUT * ((c.get("thought_tokens") or 0) + ANSWER_TOKENS) / 1000


def latency(bench, calls):
    """(4) calls and sequential seconds per split task, and the added minutes per 75 and per 120 tasks by mode."""
    bt = by_task(calls)
    per_split = collections.defaultdict(list)
    sec = {}
    for t in bench:
        if t["stage1"]["split"] not in SPLITS:
            continue
        cs = bt[(t["pool"], t["iid"])]
        sec[(t["pool"], t["iid"])] = (len(cs), sum(call_seconds(c) for c in cs))
        per_split[t["stage1"]["split"]].append(sec[(t["pool"], t["iid"])])
    out = {"per split task": {s: {"tasks": len(v), "calls": round(statistics.mean(n for n, _ in v), 2),
                                  "seconds mean": round(statistics.mean(x for _, x in v), 1),
                                  "seconds max": round(max(x for _, x in v), 1)} for s, v in per_split.items() if v}}
    for mode, splits in MODES.items():
        for pool in sorted({t["pool"] for t in bench}):
            tot = sum(sec[(t["pool"], t["iid"])][1] for t in bench if t["pool"] == pool and t["stage1"]["split"] in splits)
            out[f"{mode} {pool}"] = {"added minutes per 75 tasks": round(tot / 60, 1),
                                     "added minutes per 120 tasks": round(tot / 60 * 120 / 75, 1)}
    return out


def thought_split(bench, calls):
    """Accuracy on decisive pairs when the thought finished on its own vs hit the budget (calls with thinking)."""
    bt = by_task(calls)
    per_call = collections.defaultdict(lambda: [0, 0])
    per_pair = collections.defaultdict(lambda: [0, 0])
    for t in bench:
        if t["stage1"]["split"] not in SPLITS:
            continue
        solved = {r["id"]: r["solved"] for r in t["reps"]}
        cs = [c for c in bt[(t["pool"], t["iid"])] if c.get("thought_closed") is not None]
        for x, y in itertools.combinations([r["id"] for r in t["reps"]], 2):
            if solved[x] == solved[y]:
                continue
            win, lose = (x, y) if solved[x] else (y, x)
            both = [c for c in cs if win in c["order"] and lose in c["order"]]
            both = [c for c in both if c.get("lp")]
            for c in both:
                k = "finished" if c["thought_closed"] else "cut at budget"
                per_call[k][0] += p_over(c, win, lose) > 0.5
                per_call[k][1] += 1
            if both:
                k = "all finished" if all(c["thought_closed"] for c in both) else "some cut"
                per_pair[k][0] += sum(p_over(c, win, lose) for c in both) / len(both) > 0.5
                per_pair[k][1] += 1
    fmt = lambda d: {k: f"{a}/{n} ({100 * a / n:.0f}%)" for k, (a, n) in sorted(d.items()) if n}
    return {"calls on decisive pairs": fmt(per_call), "decisive pairs": fmt(per_pair),
            "thoughts finished": f"{sum(1 for c in calls if c.get('thought_closed'))}/{sum(1 for c in calls if c.get('thought_closed') is not None)}"}


def report(bench, calls, fmt, tag):
    r = {"tag": tag, "format": fmt, "calls": len(calls)}
    r["pairs"] = {k: v for k, v in pair_metrics(bench, calls).items() if not k.startswith("_")}
    r["tasks"] = task_scores(bench, calls, fmt)
    r["latency"] = latency(bench, calls)
    if any(c.get("thought_closed") is not None for c in calls):
        r["thinking"] = thought_split(bench, calls)
    return r


def summary_lines(r):
    """Short text for logs: the four numbers."""
    p, T = r["pairs"], r["tasks"]
    out = [f"{r['tag']:22s} (1) decisive {p['decisive pairs right']:6s} (2) consistent {p['order-swap consistent']:8s}"]
    for mode in MODES:
        cells = []
        for pool in sorted({k.split(' ', 1)[1] for k in T}):
            x = T[f"{mode} {pool}"]
            cells.append(f"{pool} {x['verifier']}/{x['tasks']} ({x['stage1']} -> +{x['W']} -{x['L']}, oracle {x['oracle']})")
        lat = r["latency"]
        mins = " / ".join(f"{lat[f'{mode} {pool}']['added minutes per 120 tasks']:.0f}"
                          for pool in sorted({k.split(' ', 1)[1] for k in T}))
        out.append(f"    (3) {mode:9s} " + " | ".join(cells) + f"   (4) +{mins} min per 120 tasks")
    return out


def calls_from_zs(rows):
    """verifier-zs pairs-*.jsonl rows -> call rows."""
    out = []
    for r in rows:
        order = [r["x"], r["y"]] if r["order"] == "x=A" else [r["y"], r["x"]]
        out.append({"pool": r["pool"], "iid": r["iid"], "order": order, "lp": {"A": r["lp_a"], "B": r["lp_b"]},
                    "prompt_tokens": r.get("prompt_tokens", 0), "thought_tokens": r.get("thought_tokens", 0),
                    "thought_closed": r.get("thought_closed_by_model") if "thought_tokens" in r else None})
    return out
