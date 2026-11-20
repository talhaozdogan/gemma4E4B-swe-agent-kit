#!/usr/bin/env python3
"""Stage judge verdicts (training/b/judge.py output) as a private Kaggle dataset for kaggle/b-replay.

    python training/b/stage_judge.py data/b/judge/<name> --slug b-judge-<name>
    .venv/bin/kaggle datasets create -p data/b/upload/<slug>

Copies the verdict JSON files (not the raw prompts; the notebook uses validation "ok" only) and refuses any dev/eval
task id."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "training" / "sft"))
from convert import forbidden_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("judge", type=Path)
    ap.add_argument("--slug", required=True)
    a = ap.parse_args()
    assert a.slug.startswith("b-judge-"), "slug must start with b-judge-"
    banned = forbidden_ids()
    out = ROOT / "data" / "b" / "upload" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    n = ok = 0
    for f in sorted(a.judge.glob("*.json")):
        v = json.loads(f.read_text())
        if f.name in ("provenance.json", "summary.json"):
            (out / f.name).write_text(json.dumps(v, indent=1))
            continue
        assert v.get("instance_id") not in banned, f"{f}: dev/eval task"
        (out / f.name).write_text(json.dumps({k: v.get(k) for k in ("instance_id", "verdict", "validation", "n_steps")}))
        n += 1
        ok += v.get("validation") == "ok"
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": a.slug, "id": f"ozdogant/{a.slug}", "licenses": [{"name": "CC-BY-4.0"}],
        "description": "Plan B hindsight verdicts (DeepSeek V4 Pro) on failed E4B runs of SWE-rebench training-pool "
                       "tasks (cc-by-4.0); no competition dev/eval task. Private."}, indent=1))
    print(f"staged {n} verdicts ({ok} ok) in {out}\nnext: .venv/bin/kaggle datasets create -p {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
