"""Summarise a pool-validity.csv (teacher-pilot or pool-validity kernel output) for the tasks from select.py and write
data/pool/select/valid.txt, the list for the paid teacher run.

    python3 -I training/pool/validity_report.py <pool-validity.csv> . [data/pool/select2]

Valid = both gold runs resolve, the empty patch fails, gold verification <= 120 s, and the deps environment built
(stricter than the notebook's `valid` column, which also counts a task whose environment failed but whose gold passed).
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

csv_path, root = Path(sys.argv[1]), Path(sys.argv[2])
sdir = root / (sys.argv[3] if len(sys.argv) > 3 else "data/pool/select")  # the select.py --out of this batch
sel = {r["instance_id"]: r for r in map(json.loads, open(sdir / "selected.jsonl"))}
rows = list(csv.DictReader(open(csv_path)))
T = lambda v: v == "True"
ids = {r["instance_id"] for r in rows}
print("rows", len(rows), "| selected", len(sel), "| in both", len(ids & set(sel)), "| csv not in sel", len(ids - set(sel)))


def why(r):
    if T(r["env_failed"]):
        return "env_failed"
    if not T(r["gold_resolved"]):
        return "gold_fails"
    if not T(r["gold2_resolved"]):
        return "flaky"
    if r["empty_resolved"] != "False":
        return "empty_passes" if T(r["empty_resolved"]) else "empty_missing"
    if max(float(r["gold_sec"] or 0), float(r["gold2_sec"] or 0)) > 120:
        return "slow"
    return "valid"


reasons = Counter(why(r) for r in rows)
print("outcome", dict(reasons.most_common()))
print("notebook valid", sum(T(r["valid"]) for r in rows), "| stricter (env built):", reasons["valid"],
      "| valid but env_failed:", sum(T(r["valid"]) and T(r["env_failed"]) for r in rows))
print("fallback_latest", sum(T(r["fallback_latest"]) for r in rows),
      "| valid among fallback", sum(T(r["valid"]) and T(r["fallback_latest"]) for r in rows))
valid = [r for r in rows if why(r) == "valid"]
for key in ("year", "source", "statement_kind", "gold_files", "difficulty"):
    tot = Counter(str(sel[r["instance_id"]][key]) for r in rows if r["instance_id"] in sel)
    ok = Counter(str(sel[r["instance_id"]][key]) for r in valid if r["instance_id"] in sel)
    print(key, {k: f"{ok[k]}/{n}" for k, n in sorted(tot.items())})
secs = sorted(max(float(r["gold_sec"] or 0), float(r["gold2_sec"] or 0)) for r in valid)
if secs:
    print("valid gold sec p50/p90/max", secs[len(secs) // 2], secs[int(len(secs) * 0.9)], secs[-1])
gl = sorted(sel[r["instance_id"]]["gold_lines"] for r in valid)
if gl:
    print("valid gold_lines p25/p50/p75", gl[len(gl) // 4], gl[len(gl) // 2], gl[3 * len(gl) // 4])
err = Counter((r["gold_error"] or f"exit {r['gold_exit']}")[:70] for r in rows if why(r) == "gold_fails")
print("gold_fails top causes:")
for e, n in err.most_common(8):
    print(f"  {n:3d}  {e}")
out = sdir / "valid.txt"
out.write_text("".join(r["instance_id"] + "\n" for r in valid))
print("wrote", out, len(valid))
