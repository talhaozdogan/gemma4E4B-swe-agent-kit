#!/usr/bin/env python3
"""Download a rollout kernel's student.tgz (kaggle/dagger-rollout), safe-extract it to data/b/<tag>/student and print
the run summary (resolved, endings, request logs, runs without LLM calls, hang rows).

    .venv/bin/python -I training/b/fetch_run.py --kernel ozdogant/b-rollout-px --tag p3x
    .venv/bin/python -I training/b/fetch_run.py --dataset ozdogant/b-colab-smoke --tag colab-smoke   # Colab runs

Run from the repo root. Training-pool runs only (the archive holds request logs and traces)."""
import argparse
import json
import subprocess
import tarfile
from collections import Counter
from pathlib import Path

ROOT = Path.cwd()
assert (ROOT / "training/b/judge.py").exists(), "run from the repo root"


def main() -> int:
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--kernel", help="a Kaggle rollout kernel (its output)")
    src.add_argument("--dataset", help="a private dataset a Colab run uploaded (kaggle/colab/build.py)")
    ap.add_argument("--tag", required=True)
    a = ap.parse_args()
    dl, dest = ROOT / f"data/b/{a.tag}-dl", ROOT / f"data/b/{a.tag}"
    if not (dl / "student.tgz").exists():
        dl.mkdir(parents=True, exist_ok=True)
        cmd = (["kernels", "output", a.kernel, "-p", str(dl), "--page-size", "200", "--file-pattern", r"^student\.tgz$"]
               if a.kernel else ["datasets", "download", a.dataset, "-p", str(dl), "--unzip"])
        subprocess.run([str(ROOT / ".venv/bin/kaggle"), *cmd], check=True)
    if not (dest / "student").exists():
        with tarfile.open(dl / "student.tgz") as tf:
            bad = [m.name for m in tf.getmembers()
                   if not (m.name == "student" or m.name.startswith("student/")) or m.issym() or m.islnk()
                   or ".." in Path(m.name).parts]
            assert not bad, f"unexpected members: {bad[:5]}"
            dest.mkdir(parents=True, exist_ok=True)
            tf.extractall(dest, filter="data")
    top = dest / "student"  # one run, or one dir per arm (hinted re-runs: student/hinted, student/plain)
    prov = json.loads((top / "provenance.json").read_text()) if (top / "provenance.json").exists() else {}
    arms = [top] if (top / "results.jsonl").exists() else sorted(d for d in top.iterdir() if (d / "results.jsonl").exists())
    for run in arms:
        rows = [json.loads(l) for l in (run / "results.jsonl").read_text().splitlines() if l.strip()]
        ran = [r for r in rows if not r.get("skipped")]
        res = sum(bool(r.get("resolved")) for r in ran)
        logs = {p.stem for p in (run / "requests").glob("*.jsonl")}
        print(f"{a.tag}/{run.name}: resolved {res}/{len(ran)} ran ({res / max(1, len(ran)):.0%}) | skipped {len(rows) - len(ran)} "
              f"(hang {sum(bool(r.get('hang')) for r in rows)}) | ended_by {dict(Counter(r.get('ended_by') for r in ran))}")
        print(f"request logs {len(logs)}; ran without a log {sum(r['instance_id'] not in logs for r in ran)}; "
              f"llm_calls==0 {sum(1 for r in ran if not r.get('llm_calls'))} | session {prov.get('session_h')} h | "
              f"server restarts {len(prov.get('server_restarts', []))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
