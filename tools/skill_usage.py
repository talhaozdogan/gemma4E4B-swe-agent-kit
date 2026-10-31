#!/usr/bin/env python3
"""How the agent used its skills in a run (dev runs only: reads traces).

    python tools/skill_usage.py RUN_DIR [RUN_DIR ...] [--per-task]

RUN_DIR holds traces/ and results.jsonl (e.g. eval/results/<id>/<session>/dev-s0). Per run: skill calls per task,
verdicts, what followed each verdict (another edit, the same skill again, submit), submits whose last verdict was
not a pass, calls that failed (bad args, timeouts), and pytest run directly through run_command.
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

EDIT = {"edit_file", "write_file"}


def text_of(content):
    """The script output inside a tool observation (a JSON string with stdout/stderr, or plain text)."""
    try:
        d = json.loads(content)
    except (TypeError, ValueError):
        return content or ""
    if isinstance(d, dict):
        return "\n".join(str(d.get(k) or "") for k in ("stdout", "stderr", "error", "output", "result")) or content
    return content


def verdict(skill, text):
    if skill == "run-tests":
        m = re.findall(r"VERDICT: (PASS|FIX|CHECK|WRONG TARGET|UNKNOWN)", text)
        return m[-1] if m else ("NO TARGETS" if "NO TARGETS" in text else "ERROR")
    if skill == "check-patch":
        last = [l.strip() for l in text.splitlines() if l.strip() in ("OK", "FIX")]
        return last[-1] if last else "ERROR"
    return "called"


def events(trace):
    """(kind, detail) per tool call in order: ('skill', (name, verdict, not_run)), ('edit', path), ('pytest', None),
    ('submit', None), ('other', name)."""
    out = []
    for st in trace.get("steps", []):
        calls = st.get("tool_calls") or []
        obs = (st.get("observation") or {})
        content = obs.get("content") if isinstance(obs, dict) else str(obs)
        content = content if isinstance(content, str) else json.dumps(content)
        for c in calls:
            fn, a = c.get("function_name"), c.get("arguments") or {}
            if fn == "run_skill_script":
                name = a.get("skill_name", "?")
                t = text_of(content)
                out.append(("skill", (name, verdict(name, t), "NOT RUN:" in t)))
            elif fn in EDIT:
                out.append(("edit", a.get("filepath") or a.get("path")))
            elif fn == "run_command" and re.search(r"\bpytest\b", json.dumps(a)):
                out.append(("pytest", None))
            elif fn == "submit_patch":
                out.append(("submit", None))
            else:
                out.append(("other", fn))
    return out


def analyse(run_dir, per_task):
    res = {}
    if os.path.exists(os.path.join(run_dir, "results.jsonl")):
        for l in open(os.path.join(run_dir, "results.jsonl")):
            r = json.loads(l)
            res[r["instance_id"]] = r
    agg = Counter()
    verdicts = {"run-tests": Counter(), "check-patch": Counter()}
    after = Counter()
    rows = []
    for p in sorted(glob.glob(os.path.join(run_dir, "traces", "trace_*.json"))):
        iid = os.path.basename(p)[6:-5]
        ev = events(json.load(open(p)))
        agg["tasks"] += 1
        agg["resolved"] += bool(res.get(iid, {}).get("resolved"))
        n_rt = sum(1 for k, d in ev if k == "skill" and d[0] == "run-tests")
        n_cp = sum(1 for k, d in ev if k == "skill" and d[0] == "check-patch")
        agg["run-tests calls"] += n_rt
        agg["check-patch calls"] += n_cp
        agg["tasks with run-tests"] += n_rt > 0
        agg["tasks with check-patch"] += n_cp > 0
        agg["direct pytest calls"] += sum(1 for k, _ in ev if k == "pytest")
        agg["skill errors"] += sum(1 for k, d in ev if k == "skill" and d[1] == "ERROR")
        agg["NOT RUN notes"] += sum(1 for k, d in ev if k == "skill" and d[2])
        for i, (k, d) in enumerate(ev):
            if k != "skill" or d[0] not in verdicts:
                continue
            verdicts[d[0]][d[1]] += 1
            nxt = next((e for e in ev[i + 1:] if e[0] in ("edit", "submit", "skill")), ("end", None))
            label = nxt[0] if nxt[0] != "skill" else f"skill {nxt[1][0]}"
            after[(d[0], d[1], label)] += 1
        edits = [i for i, (k, _) in enumerate(ev) if k == "edit"]
        submit = next((i for i, (k, _) in enumerate(ev) if k == "submit"), None)
        last_edit = edits[-1] if edits else -1
        stop = submit if submit is not None else len(ev)
        rt_after = [d[1] for k, d in ev[last_edit + 1:stop] if k == "skill" and d[0] == "run-tests"]
        cp_after = [d[1] for k, d in ev[last_edit + 1:stop] if k == "skill" and d[0] == "check-patch"]
        if submit is not None:
            agg["submitted"] += 1
            if edits:
                agg["submits with run-tests after the last edit"] += bool(rt_after)
                agg["submits whose last run-tests verdict is FIX"] += bool(rt_after) and rt_after[-1] == "FIX"
                agg["submits whose last run-tests verdict is CHECK"] += bool(rt_after) and rt_after[-1] == "CHECK"
                agg["submits with check-patch after the last edit"] += bool(cp_after)
                agg["submits whose last check-patch is FIX"] += bool(cp_after) and cp_after[-1] == "FIX"
        rows.append((iid, bool(res.get(iid, {}).get("resolved")), res.get(iid, {}).get("ended_by"),
                     " ".join(("E" if k == "edit" else "S" if k == "submit" else "P" if k == "pytest" else
                               f"[{d[0][:2]}:{d[1]}{'*' if d[2] else ''}]") for k, d in ev
                              if k in ("edit", "submit", "pytest", "skill"))))
    print(f"== {run_dir}")
    for k, v in agg.items():
        print(f"  {k}: {v}")
    for s, c in verdicts.items():
        if c:
            print(f"  {s} verdicts: {dict(c)}")
    if after:
        print("  next action after a verdict (edit / submit / skill again / end):")
        for (s, v, nxt), n in sorted(after.items()):
            print(f"    {s} {v} -> {nxt}: {n}")
    if per_task:
        print("  per task (E edit, P pytest, S submit, [ru:VERDICT] run-tests, [ch:..] check-patch, * NOT RUN note):")
        for iid, ok, end, seq in rows:
            print(f"    {iid:15} {'RES' if ok else '   '} {str(end):10} {seq[:200]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--per-task", action="store_true")
    a = ap.parse_args()
    for r in a.runs:
        analyse(r, a.per_task)


if __name__ == "__main__":
    main()
