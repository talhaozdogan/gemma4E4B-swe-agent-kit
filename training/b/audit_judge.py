#!/usr/bin/env python3
"""Audit judge verdicts (training/b/judge.py output) against the reference fix, the run and the S2 outcome.
Training-pool tasks only (judge.py refuses others).

    .venv/bin/python -I training/b/audit_judge.py --run data/b/s1/student --judge data/b/judge/s1 [--s2 data/b/s2/replay]

Per verdict: the correction's file vs the reference fix's files, whether E4B's final patch already touched those
files (a "wrong_localization" verdict on a run that edited the right file is suspect), the step vs E4B's first edit,
how much of the run the judge's prompt showed (result clip level, share of result text cut) and the judge's
reasoning length. With --s2: step-k status and the replay outcome per verdict."""
import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "b"), str(ROOT / "training" / "sft")]
import bcore  # noqa: E402
import convert  # noqa: E402
import judge  # noqa: E402

EDITS = ("edit_file", "write_file")


def diff_files(patch: str) -> set:
    return {m.group(1) for m in re.finditer(r"^\+\+\+ b/(\S+)", patch or "", re.M)}


def jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def clip_level(main: list, res: dict) -> tuple:
    """(result cap judge.steps_text used, chars of result text shown, chars of result text in the run)."""
    parts = [res.get(tc.get("id"), "") for c in main
             for tc in convert.response_message(c["response"]).get("tool_calls") or []]
    full = sum(len(p) for p in parts)
    for cap in (1500, 900, 500, 300):  # the order judge.steps_text tries; it keeps the first that fits 110k chars
        if len("\n\n".join(_steps(main, res, cap))) <= 110_000 or cap == 300:
            return cap, sum(min(len(p), cap) for p in parts), full


def _steps(main, res, cap):
    out = []
    for k, c in enumerate(main):
        msg = convert.response_message(c["response"])
        th = bcore.thought_of(msg) or convert.text_of(msg.get("content"))
        lines = [f"[step {k}]", f"THOUGHT: {judge.clip(' '.join(th.split()), 700)}"]
        for tc in msg.get("tool_calls") or []:
            fn = tc.get("function") or {}
            lines.append(f"ACTION: {fn.get('name')}({judge.clip(fn.get('arguments'), 600)})")
            lines.append(f"RESULT: {judge.clip(res.get(tc.get('id'), '(no result recorded)'), cap)}")
        out.append("\n".join(lines))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--tasks", type=Path, default=ROOT / "data/b/tasks.jsonl")
    ap.add_argument("--s2", type=Path)
    ap.add_argument("--out", type=Path, help="per-verdict audit rows (jsonl)")
    a = ap.parse_args()
    tasks = {t["instance_id"]: t for t in map(json.loads, a.tasks.read_text().splitlines())}
    tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (a.run / "requests").glob("tools-*.json")}
    sk = {r["instance_id"]: r for r in jsonl(a.s2 / "stepk.jsonl")} if a.s2 else {}
    s2res = {r["instance_id"]: r for r in jsonl(a.s2 / "results.jsonl")} if a.s2 else {}
    rows = []
    for f in sorted(a.judge.glob("*.json")):
        if f.name in ("provenance.json", "summary.json"):
            continue
        v = json.loads(f.read_text())
        iid = v["instance_id"]
        t = tasks[iid]
        calls = sorted(jsonl(a.run / "requests" / f"{iid}.jsonl"), key=lambda c: c["t"])
        main_ = convert.main_of(calls, tools_by_sha)
        res = judge.results_by_id(calls)
        acts = [bcore.first_action(convert.response_message(c["response"])) for c in main_]
        first_edit = next((i for i, x in enumerate(acts) if x and x[0] in EDITS), None)
        sub_calls = len(calls) - len(main_)
        gold = diff_files(t.get("patch"))
        pf = a.run / "patches" / f"{iid.replace('/', '__')}.patch"
        agent_files = diff_files(pf.read_text()) if pf.exists() else set()
        cap, shown, full = clip_level(main_, res)
        row = {"instance_id": iid, "validation": v.get("validation"), "n_steps": len(main_), "sub_calls": sub_calls,
               "gold_files": sorted(gold), "agent_files": sorted(agent_files),
               "agent_touched_gold": bool(gold & agent_files), "first_edit": first_edit,
               "result_cap": cap, "result_shown_frac": round(shown / max(1, full), 3),
               "reasoning_chars": v.get("reasoning_chars"), "usage": v.get("usage")}
        vd = v.get("verdict") or {}
        corr = vd.get("correction") or {}
        if v.get("validation") == "ok":
            args = corr.get("arguments") if isinstance(corr.get("arguments"), dict) else bcore.parse_args(corr.get("arguments"))
            tg = bcore.target(corr.get("name"), args)
            paths = {tg[1]} if len(tg) > 1 and isinstance(tg[1], str) and tg[1] else set()
            if corr.get("name") == "run_command":
                paths = set(tg[2])
            row.update(step=vd.get("step"), error_type=vd.get("error_type"), tool=corr.get("name"),
                       corr_paths=sorted(paths), corr_in_gold=bool({bcore.norm_path(p) for p in paths} & gold),
                       before_first_edit=first_edit is None or vd.get("step") <= first_edit)
        if iid in sk:
            row["stepk"] = sk[iid]["status"]
            row["own_match"] = sum(sk[iid]["info"]["own_match"])
        if iid in s2res:
            r2 = s2res[iid]
            row["s2_resolved"] = bool(r2.get("resolved"))
            p2 = a.s2 / "patches" / f"{iid.replace('/', '__')}.patch"
            row["s2_touched_gold"] = bool(gold & diff_files(p2.read_text())) if p2.exists() else None
        rows.append(row)
    ok = [r for r in rows if r["validation"] == "ok"]
    n = len(ok)
    pct = lambda x: f"{x}/{n} ({x / max(1, n):.0%})"
    print(f"verdicts {len(rows)}, ok {n}")
    print("judge prompt, result clip level used:", dict(Counter(r["result_cap"] for r in rows)),
          "| median share of result text shown", sorted(r["result_shown_frac"] for r in rows)[len(rows) // 2])
    print("runs with sub-agent calls hidden from the judge:", sum(r["sub_calls"] > 0 for r in rows),
          "| total hidden calls", sum(r["sub_calls"] for r in rows))
    rc = sorted(r["reasoning_chars"] or 0 for r in rows)
    print("judge reasoning chars: median", rc[len(rc) // 2], "p10", rc[len(rc) // 10], "max", rc[-1])
    print("ok: correction names a reference-fix file:", pct(sum(r["corr_in_gold"] for r in ok)),
          "| E4B's final patch already touched a reference-fix file:", pct(sum(r["agent_touched_gold"] for r in ok)))
    wl = [r for r in ok if r["error_type"] == "wrong_localization"]
    print(f"wrong_localization {len(wl)}: E4B's patch touched a reference-fix file anyway "
          f"{sum(r['agent_touched_gold'] for r in wl)}; correction names a reference-fix file {sum(r['corr_in_gold'] for r in wl)}")
    print("ok: step at or before E4B's first edit:", pct(sum(r["before_first_edit"] for r in ok)),
          "| error_type x tool:", dict(Counter((r["error_type"], r["tool"]) for r in ok).most_common(8)))
    if a.s2:
        inj = [r for r in ok if r.get("stepk") in ("own", "hinted")]
        print(f"S2 injected {len(inj)}: resolved {sum(r.get('s2_resolved', False) for r in inj)}; "
              f"continuation touched a reference-fix file {sum(bool(r.get('s2_touched_gold')) for r in inj)} "
              f"(S1 run had {sum(r['agent_touched_gold'] for r in inj)})")
        for s in ("own", "hinted", "none"):
            g = [r for r in ok if r.get("stepk") == s]
            print(f"  stepk {s} {len(g)}: correction in reference-fix file {sum(r['corr_in_gold'] for r in g)}, "
                  f"tools {dict(Counter(r['tool'] for r in g))}")
    if a.out:
        a.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
