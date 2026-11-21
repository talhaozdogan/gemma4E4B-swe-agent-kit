"""Plan B Phase 2: rewards, group advantages and weighted rows from RL rollouts (output of kaggle/b-rl).

Each state is a judged pre-error state of an S1 run (training/b/judge.py, validation ok, held-out excluded). The b-rl
session replayed the recorded S1 calls up to the state G times (agent_eval --replay-plan without an injected turn),
then E4B (the arm's bundle) acted live for at most H main calls (horizon); the harness graded the working tree.

Reward (SCoRe): 1.0 resolved; else 0.5 if the first live action makes the verified correction's decision
(bcore.same_decision); else 0.1 if it is well formed (a known tool, required arguments, no unknown ones), not an exact
repeat of an earlier call of the run, and not the student's original decision at the state; else 0.
Advantage: r - mean(r) over the group's valid rollouts (no division by the std, so a 0.1-vs-0 group does not get
+-1); groups with fewer than --min-valid valid rollouts or equal rewards give no rows. A rollout is valid if the
replay reached the state ("live" at inject_at), did not diverge, was not skipped and had no sandbox error.
Rows: convert.convert_task on the rollout's request log, loss only on the main calls the live policy made (the state
call and up to H-1 after it; the recorded prefix and the hook's closing answers are context), weight = advantage.
Positive rows keep convert's masks (tool errors, rule breaks, over-budget thoughts); negative rows train every live
turn down. train_lora.py refuses weighted rows without --weights.

Usage: rl.py --rollouts DIR --out data/sft/rl1.jsonl [--exclude data/b/heldout.txt] [--min-valid 2]
DIR holds states.json, provenance.json and one agent_eval run per sample (g0, g1, ...). Writes OUT, OUT.card.json
and OUT.rewards.jsonl (one line per rollout)."""
import argparse
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "sft")]
import bcore  # noqa: E402
import convert  # noqa: E402


def well_formed(action, tools: list) -> bool:
    if not action or not isinstance(action[1], dict):
        return False
    schema = {(t.get("function") or {}).get("name"): (t.get("function") or {}).get("parameters") or {} for t in tools}
    name, args = action
    if name not in schema:
        return False
    if any(r not in args for r in schema[name].get("required") or []):
        return False
    return not set(args) - set(schema[name].get("properties") or {})


def earlier_actions(main: list, upto: int) -> list:
    out = []
    for c in main[:upto]:
        for tc in convert.response_message(c["response"]).get("tool_calls") or []:
            fn = tc.get("function") or {}
            out.append((fn.get("name"), bcore.parse_args(fn.get("arguments"))))
    return out


def reward(action, state: dict, tools: list, before: list, resolved: bool) -> tuple[float, str]:
    if resolved:
        return 1.0, "resolved"
    if action and bcore.same_decision(action, tuple(state["correction"])):
        return 0.5, "correction"
    if not well_formed(action, tools):
        return 0.0, "malformed" if action else "no_action"
    if action in before:
        return 0.0, "repeat"
    if state.get("student") and bcore.same_decision(action, tuple(state["student"])):
        return 0.0, "same_as_student"
    return 0.1, "different"


def rollout(gdir: Path, iid: str, state: dict, tools_by_sha: dict, result: dict | None, statuses: list) -> dict:
    """Reward of one rollout, or why it is invalid."""
    out = {"instance_id": iid, "g": gdir.name}
    if result is None or result.get("skipped"):
        return {**out, "invalid": "skipped"}
    if result.get("ended_by") == "sandbox_error":
        return {**out, "invalid": "sandbox_error"}
    if any(x["status"] == "diverged" for x in statuses):
        return {**out, "invalid": "diverged"}
    if not any(x["status"] == "live" and x.get("call") == state["inject_at"] for x in statuses):
        return {**out, "invalid": "state_not_reached"}
    log = gdir / "requests" / f"{iid}.jsonl"
    if not log.exists():
        return {**out, "invalid": "no_request_log"}
    calls = sorted(map(json.loads, log.read_text().splitlines()), key=lambda c: c["t"])
    if len(calls) <= state["inject_at"]:
        return {**out, "invalid": "short_log"}
    main = convert.main_of(calls, tools_by_sha)
    sc = calls[state["inject_at"]]
    k_main = next((j for j, c in enumerate(main) if c["t"] == sc["t"]), None)
    if k_main is None:
        return {**out, "invalid": "state_not_main"}
    action = bcore.first_action(convert.response_message(sc["response"]))
    r, why = reward(action, state, tools_by_sha[sc["tools_sha"]], earlier_actions(main, k_main), bool(result.get("resolved")))
    return {**out, "reward": r, "why": why, "resolved": bool(result.get("resolved")), "k_main": k_main,
            "action": bcore.describe(action) if action else None, "ended_by": result.get("ended_by"),
            "horizon_hit": any(x["status"] == "horizon" for x in statuses)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rollouts", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--exclude", type=Path, default=Path("data/b/heldout.txt"))
    ap.add_argument("--min-valid", type=int, default=2)
    ap.add_argument("--thinking-budget", type=int, default=4096)
    a = ap.parse_args()
    states = json.loads((a.rollouts / "states.json").read_text())
    prov = json.loads((a.rollouts / "provenance.json").read_text())
    excluded = {l.split()[0] for l in a.exclude.read_text().splitlines() if l.strip()} if a.exclude else set()
    banned = convert.forbidden_ids()
    gdirs = sorted(d for d in a.rollouts.iterdir() if d.is_dir() and d.name[:1] == "g" and d.name[1:].isdigit())
    assert gdirs, f"no g* run dirs in {a.rollouts}"
    card, recs, runs = Counter(), [], {}
    for gdir in gdirs:
        results = {r["instance_id"]: r for r in map(json.loads, (gdir / "results.jsonl").read_text().splitlines())}
        repos = {r["instance_id"]: r.get("repo") for r in map(json.loads, (gdir / "task_results.jsonl").read_text().splitlines())} \
            if (gdir / "task_results.jsonl").exists() else {}
        tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (gdir / "requests").glob("tools-*.json")}
        rp = [json.loads(l) for l in (gdir / "replay.jsonl").read_text().splitlines()] if (gdir / "replay.jsonl").exists() else []
        runs[gdir.name] = (tools_by_sha, repos)
        for iid, st in sorted(states.items()):
            if iid in excluded:
                card["drop_excluded"] += 1
                continue
            if iid in banned or repos.get(iid) in convert.DEV_REPOS:
                raise SystemExit(f"{iid}: dev/eval task in RL input; refusing")
            rec = rollout(gdir, iid, st, tools_by_sha, results.get(iid), [x for x in rp if x["instance_id"] == iid])
            rec["repo"] = repos.get(iid)
            card["rollouts"] += 1
            card["invalid_" + rec["invalid"] if "invalid" in rec else "reward_" + rec["why"]] += 1
            recs.append(rec)
    groups = {}
    for rec in recs:
        if "reward" in rec:
            groups.setdefault(rec["instance_id"], []).append(rec)
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(convert.MODEL_DIR / "tokenizer.json"))
    render = convert.template()
    rows = []
    for iid, g in sorted(groups.items()):
        card["groups"] += 1
        if len(g) < a.min_valid:
            card["groups_too_few_valid"] += 1
            continue
        mean = sum(x["reward"] for x in g) / len(g)
        if all(x["reward"] == g[0]["reward"] for x in g):
            card["groups_equal_rewards"] += 1
            for x in g:
                x["advantage"] = 0.0
            continue
        card["groups_used"] += 1
        for x in g:
            x["advantage"] = round(x["reward"] - mean, 6)
            if x["advantage"] == 0:
                continue
            gdir = a.rollouts / x["g"]
            tools_by_sha, _ = runs[x["g"]]
            calls = sorted(map(json.loads, (gdir / "requests" / f"{iid}.jsonl").read_text().splitlines()), key=lambda c: c["t"])
            horizon = int(states[iid].get("horizon") or 0) or 10**6
            keep = set(range(x["k_main"], x["k_main"] + horizon))
            sub = Counter()
            try:
                examples = convert.convert_task(render, tok, calls, tools_by_sha, a.thinking_budget, sub, "all",
                                                keep=keep, masks=x["advantage"] > 0)
            except (AssertionError, KeyError) as e:
                card["drop_render_error"] += 1
                print(f"{iid} {x['g']}: dropped ({type(e).__name__}: {e})", file=sys.stderr)
                continue
            for k_, v in sub.items():
                card[("pos_" if x["advantage"] > 0 else "neg_") + k_] += v
            for i, ex in enumerate(examples):
                ids, labels, straddle = convert.tokenize(tok, ex)
                card["straddling_tokens"] += straddle
                if len(ids) > convert.MAX_LEN:
                    card["drop_example_over_32k"] += 1
                    continue
                n_tr = sum(l != -100 for l in labels)
                if not n_tr:
                    continue
                sign = "pos" if x["advantage"] > 0 else "neg"
                card[f"rows_{sign}"] += 1
                card[f"trained_tokens_{sign}"] += n_tr
                card["tokens"] += len(ids)
                rows.append({"id": f"{iid}/rl-{x['g']}-{i}", "instance_id": iid, "repo": x["repo"], "calls": ex["calls"],
                             "kind": "rl", "weight": x["advantage"], "reward": x["reward"], "n_tokens": len(ids),
                             "input_ids": ids, "labels": labels,
                             "provenance": {"run": str(gdir), "kind": "plan B RL rollout: E4B live from a judged state",
                                            "teacher": None, "student_arm": prov.get("arm"), "adapter": prov.get("adapter"),
                                            "git_commit": prov.get("git_commit"), "sources": prov.get("task_sources")}})
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with open(a.out, "w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    with open(str(a.out) + ".rewards.jsonl", "w") as f:
        for rec in recs:
            f.write(json.dumps(rec) + "\n")
    valid = [r for r in recs if "reward" in r]
    summary = {"rollouts_dir": str(a.rollouts), "samples": [d.name for d in gdirs], "states": len(states),
               "mean_reward": round(sum(r["reward"] for r in valid) / max(1, len(valid)), 4),
               "resolved": sum(r["resolved"] for r in valid), "valid": len(valid), **dict(card)}
    Path(str(a.out) + ".card.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
