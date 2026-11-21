#!/usr/bin/env python3
"""After S2 (kaggle/b-replay): download b-replay.tgz, safe extract to data/b/s2/replay, print G3.

    .venv/bin/python -I training/b/check_s2.py [--kernel ozdogant/b-replay] [--tag -j2]

Run from the repo root. G3: replay divergence < 20% of the plans that reached the judged step, and >= 25 verified
corrections (injected and the task resolved)."""
import argparse
import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / "training/b/judge.py").exists(), "run from the repo root"


def jsonl(p: Path) -> list:
    return [json.loads(l) for l in p.read_text().splitlines() if l.strip()] if p.exists() else []


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", default="ozdogant/b-replay")
    ap.add_argument("--tag", default="", help="output dirs data/b/s2<tag>-dl and data/b/s2<tag>")
    a = ap.parse_args()
    DL, DEST = ROOT / f"data/b/s2{a.tag}-dl", ROOT / f"data/b/s2{a.tag}"
    if not (DL / "b-replay.tgz").exists():
        DL.mkdir(parents=True, exist_ok=True)
        subprocess.run([str(ROOT / ".venv/bin/kaggle"), "kernels", "output", a.kernel, "-p", str(DL),
                        "--page-size", "200", "--file-pattern", r"^b-replay\.tgz$"], check=True)
    if not (DEST / "replay").exists():
        with tarfile.open(DL / "b-replay.tgz") as tf:
            bad = [m.name for m in tf.getmembers()
                   if not (m.name == "replay" or m.name.startswith("replay/")) or m.issym() or m.islnk()
                   or ".." in Path(m.name).parts]
            assert not bad, f"unexpected members: {bad[:5]}"
            DEST.mkdir(parents=True, exist_ok=True)
            tf.extractall(DEST, filter="data")
    R = DEST / "replay"
    rows, rp, sk = jsonl(R / "results.jsonl"), jsonl(R / "replay.jsonl"), jsonl(R / "stepk.jsonl")
    prov = json.loads((R / "provenance.json").read_text())
    plan = json.loads((R / "plan.json").read_text())
    ran = [r for r in rows if not r.get("skipped")]
    status = Counter(x["status"] for x in rp)
    inj = {x["instance_id"]: x.get("source") for x in rp if x["status"] == "injected"}
    ver = [r for r in ran if r.get("resolved") and r["instance_id"] in inj]
    div = status["diverged"] / max(1, status["injected"] + status["diverged"])
    print(f"plan {len(plan)} | stepk rows {len(sk)} | results {len(rows)}, ran {len(ran)}, "
          f"resolved {sum(bool(r.get('resolved')) for r in ran)}, hang left {sum(bool(r.get('hang')) for r in rows)} | "
          f"ended_by {dict(Counter(r.get('ended_by') for r in ran))}")
    print(f"replay status {dict(status)} | injected sources {dict(Counter(inj.values()))}")
    print(f"verified {len(ver)} of {len(inj)} injected ({dict(Counter(inj[r['instance_id']] for r in ver))})")
    print(f"session {prov.get('session_h')} h | server restarts {len(prov.get('server_restarts', []))}")
    ok = div < 0.20 and len(ver) >= 25
    print(f"G3 divergence {div:.1%} (<20%) | verified {len(ver)} (>=25) ->", "PASS" if ok else "FAIL")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
