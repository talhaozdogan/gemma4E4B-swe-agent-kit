#!/usr/bin/env python3
"""Plan B: the held-out key-step states for the trainer gate (serving_check.keystep_probe).

    python training/b/keystep_states.py --run <S1 student dir> --judge data/b/judge/<name> --out data/b/keystep-states.json

For each held-out task (data/b/heldout.txt; never trained) with a judge verdict that passed validation: the exact
request E4B sent at the judged step (messages, tools), the judged decision (correction) and E4B's original action
there (student). Also up to --train-states states from training tasks, to compare fit with generalisation."""
import argparse
import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "training" / "b"), str(ROOT / "training" / "sft")]
import bcore  # noqa: E402
import convert  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--judge", type=Path, required=True)
    ap.add_argument("--heldout", type=Path, default=ROOT / "data/b/heldout.txt")
    ap.add_argument("--train-states", type=int, default=20)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    held = {l.strip() for l in a.heldout.read_text().splitlines() if l.strip()}
    tools_by_sha = {p.stem[len("tools-"):]: json.loads(p.read_text()) for p in (a.run / "requests").glob("tools-*.json")}
    out = {"heldout": [], "train": []}
    for f in sorted(a.judge.glob("*.json")):
        v = json.loads(f.read_text())
        if not isinstance(v, dict) or v.get("validation") != "ok":
            continue
        iid = v["instance_id"]
        calls = sorted(map(json.loads, (a.run / "requests" / f"{iid}.jsonl").read_text().splitlines()), key=lambda c: c["t"])
        rec = convert.main_of(calls, tools_by_sha)[v["verdict"]["step"]]
        c = v["verdict"]["correction"]
        out["heldout" if iid in held else "train"].append({
            "instance_id": iid, "k": v["verdict"]["step"], "error_type": v["verdict"].get("error_type"),
            "messages": rec["messages"], "tools": tools_by_sha[rec["tools_sha"]],
            "correction": [c["name"], bcore.parse_args(c["arguments"])],
            "student": list(bcore.first_action(convert.response_message(rec["response"])) or ("", {}))})
    random.Random(0).shuffle(out["train"])
    out["train"] = out["train"][: a.train_states]
    a.out.write_text(json.dumps(out))
    print(f"held-out states {len(out['heldout'])} | train states {len(out['train'])} -> {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
