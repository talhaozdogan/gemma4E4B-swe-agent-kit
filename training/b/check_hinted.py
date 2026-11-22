#!/usr/bin/env python3
"""After the hinted re-run pilot (kaggle/dagger-rollout --hints-dataset): download student.tgz, safe extract to
data/b/<tag>/student/{hinted,plain}, print the paired comparison and gate H.

    .venv/bin/python -I training/b/check_hinted.py --kernel ozdogant/b-hinted --tag hinted1
    .venv/bin/python -I training/b/check_hinted.py --local data/b/hinted1/student     # already extracted

Gate H (pre-registered 2026-11-22): the hinted arm resolves >= 20% of the tasks it ran (all of them failed in S1)
AND more tasks are resolved only with the hint than only without it. Also printed: hint mentions in E4B's
thoughts (those turns are dropped from training rows), compactions per arm, and the training yield (tasks solved
in either arm)."""
import argparse
import json
import re
import subprocess
import sys
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / "training/b/judge.py").exists(), "run from the repo root"
sys.path[:0] = [str(ROOT / "training" / "b"), str(ROOT / "training" / "sft")]
import bcore  # noqa: E402
import convert  # noqa: E402

# words E4B would use for the injected "## Guidance for this task" section; "type hint(s)" is Python, not the hint
MENTION = re.compile(r"\bguidance\b|(?<!type )(?<!typing )\bhints?\b|\bthe (provided |given )?note\b|\bas (advised|instructed)\b",
                     re.I)


def jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def arm_stats(d: Path) -> dict:
    rows = {r["instance_id"]: r for r in jsonl(d / "results.jsonl")}
    tbs = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (d / "requests").glob("tools-*.json")}
    mention_runs, mention_turns, compactions, hinted_calls = set(), 0, 0, 0
    for f in (d / "requests").glob("*.jsonl"):
        for c in jsonl(f):
            if not tbs.get(c["tools_sha"]):
                compactions += 1
                continue
            hinted_calls += bool(c.get("hinted"))
            msg = convert.response_message(c["response"])
            if MENTION.search(bcore.thought_of(msg) or "") or MENTION.search(str(msg.get("content") or "")):
                mention_runs.add(f.stem)
                mention_turns += 1
    return {"rows": rows, "mention_runs": mention_runs, "mention_turns": mention_turns, "compactions": compactions,
            "hinted_calls": hinted_calls}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="ozdogant/b-hinted")
    ap.add_argument("--tag", default="hinted1")
    ap.add_argument("--local", type=Path, help="an extracted student dir (skips the download)")
    a = ap.parse_args()
    base = a.local
    if base is None:
        DL, DEST = ROOT / f"data/b/{a.tag}-dl", ROOT / f"data/b/{a.tag}"
        if not (DL / "student.tgz").exists():
            DL.mkdir(parents=True, exist_ok=True)
            subprocess.run([str(ROOT / ".venv/bin/kaggle"), "kernels", "output", a.kernel, "-p", str(DL),
                            "--page-size", "200", "--file-pattern", r"^student\.tgz$"], check=True)
        if not (DEST / "student").exists():
            with tarfile.open(DL / "student.tgz") as tf:
                bad = [m.name for m in tf.getmembers()
                       if not (m.name == "student" or m.name.startswith("student/")) or m.issym() or m.islnk()
                       or ".." in Path(m.name).parts]
                assert not bad, f"unexpected members: {bad[:5]}"
                DEST.mkdir(parents=True, exist_ok=True)
                tf.extractall(DEST, filter="data")
        base = DEST / "student"
    arms = {d.name: arm_stats(d) for d in sorted(base.iterdir()) if d.is_dir() and (d / "results.jsonl").exists()}
    for name, s in arms.items():
        ran = [r for r in s["rows"].values() if not r.get("skipped")]
        res = sum(bool(r.get("resolved")) for r in ran)
        print(f"{name}: resolved {res}/{len(ran)} ({res / max(1, len(ran)):.0%}) | ended_by "
              f"{dict(Counter(r.get('ended_by') for r in ran))} | hang left {sum(bool(r.get('hang')) for r in s['rows'].values())} "
              f"| compactions {s['compactions']} | hinted calls {s['hinted_calls']} | runs mentioning the hint "
              f"{len(s['mention_runs'])} ({s['mention_turns']} turns)")
    if not {"hinted", "plain"} <= set(arms):
        return 0
    h, p = arms["hinted"]["rows"], arms["plain"]["rows"]
    both_ran = [i for i in h if i in p and not h[i].get("skipped") and not p[i].get("skipped")
                and "sandbox_error" not in (h[i].get("ended_by"), p[i].get("ended_by"))]
    rh = {i for i in both_ran if h[i].get("resolved")}
    rp = {i for i in both_ran if p[i].get("resolved")}
    print(f"paired ({len(both_ran)} tasks ran in both arms, no sandbox error): both {len(rh & rp)} | hinted only "
          f"{len(rh - rp)} | plain only {len(rp - rh)} | neither {len(both_ran) - len(rh | rp)}")
    ran_h = [r for r in h.values() if not r.get("skipped")]
    rate = sum(bool(r.get("resolved")) for r in ran_h) / max(1, len(ran_h))
    ok = rate >= 0.20 and len(rh - rp) > len(rp - rh)
    solved = {i for i, r in h.items() if r.get("resolved")} | {i for i, r in p.items() if r.get("resolved")}
    print(f"training yield: {len(solved)} tasks solved in at least one arm "
          f"({len({i for i, r in h.items() if r.get('resolved')})} hinted runs, {len({i for i, r in p.items() if r.get('resolved')})} plain runs)")
    print(f"GATE H: hinted resolve rate {rate:.0%} (>= 20%) and hinted-only {len(rh - rp)} > plain-only {len(rp - rh)} ->",
          "PASS" if ok else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
