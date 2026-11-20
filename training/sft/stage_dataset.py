#!/usr/bin/env python3
"""Stage convert.py rows as a private Kaggle dataset for kaggle/trainer (`--mode train --data-dataset`).

    python training/sft/stage_dataset.py data/sft/<name>.jsonl [more.jsonl ...] --slug e4b-sft-<name>
    .venv/bin/kaggle datasets create -p data/sft/upload/<slug>      # private unless --public is passed (never)

Copies each rows file and its .card.json into data/sft/upload/<slug>/ and writes dataset-metadata.json. Refuses rows
without provenance, and any row whose instance_id is in eval/dev.txt, eval/eval.txt or eval/invalid.txt.
"""
import argparse
import json
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))
from convert import DEV_REPOS, forbidden_ids  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("rows", type=Path, nargs="+")
    ap.add_argument("--slug", required=True)
    ap.add_argument("--extra", type=Path, action="append", default=[],
                    help="plan B: keystep-states.json for the trainer gate (training/b/keystep_states.py)")
    a = ap.parse_args()
    assert a.slug.startswith("e4b-sft-"), "slug must start with e4b-sft-"
    banned = forbidden_ids()
    for x in a.extra:  # checked before anything is staged
        assert x.name == "keystep-states.json", x
        st = json.loads(x.read_text())
        assert not {s["instance_id"] for v in st.values() for s in v} & banned, f"{x}: dev/eval task"
    out = ROOT / "data" / "sft" / "upload" / a.slug
    out.mkdir(parents=True, exist_ok=True)
    total = 0
    for f in a.rows:
        for n, line in enumerate(f.read_text().splitlines()):
            r = json.loads(line)
            assert r["instance_id"] not in banned and r.get("repo") not in DEV_REPOS, f"{f}:{n}: dev/eval task"
            prov = r.get("provenance", {})
            assert prov.get("teacher") or prov.get("kind"), f"{f}:{n}: no provenance"  # teacher run or plan B E4B run
            total += 1
        shutil.copy(f, out / f.name)
        card = Path(str(f) + ".card.json")
        if card.exists():
            shutil.copy(card, out / card.name)
    for x in a.extra:
        shutil.copy(x, out / x.name)
    (out / "dataset-metadata.json").write_text(json.dumps({
        "title": a.slug, "id": f"ozdogant/{a.slug}", "licenses": [{"name": "CC-BY-4.0"}],
        "description": "E4B SFT rows (input_ids, labels) from open-weight teacher runs or E4B's own runs on SWE-rebench training-pool tasks "
                       "(cc-by-4.0); no competition dev/eval task. Private."}, indent=1))
    print(f"staged {total} rows in {out}\nnext: .venv/bin/kaggle datasets create -p {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
