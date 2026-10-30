"""Offline localization benchmark for the localize skill (no model, no GPU). DEV TASKS ONLY.

For each task: rebuild the snapshot workspace (swegemma's own snapshot code), run the skill script on the
problem statement exactly as the agent would, and score the ranked files and functions against the gold patch:
file hit@1/3/5 (any gold file in the top k), function hit@5/10 (a ranked def/class range overlaps a gold hunk).

    python tools/loc_eval.py --data <competition data> --ids eval/dev.txt --script agent/skills/localize/scripts/localize.py --out loc.json
"""
import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

FILE_RE = re.compile(r"^\s+[-0-9.]+\s+(\S+\.py)$")
FUNC_RE = re.compile(r"^\s+[-0-9.]+\s+(\S+\.py):(\d+)-(\d+)\s")


def gold_hunks(patch: str) -> dict[str, list[tuple[int, int]]]:
    """Gold files and the old-file line ranges their hunks touch."""
    out, cur = {}, None
    for line in patch.splitlines():
        m = re.match(r"^\+\+\+ b/(\S+)", line)
        if m:
            cur = m.group(1)
            out.setdefault(cur, [])
            continue
        m = re.match(r"^@@ -(\d+)(?:,(\d+))? ", line)
        if m and cur:
            a, n = int(m.group(1)), int(m.group(2) or 1)
            out[cur].append((a, a + max(n, 1) - 1))
    return out


def make_query(issue: str, mode: str) -> str:
    """full: the whole issue. idents: what a careful agent would pass as a short query, i.e. backticked spans,
    dotted names, snake_case / CamelCase identifiers and quoted strings (error messages), deduplicated."""
    if mode == "full":
        return issue
    found = re.findall(r"`([^`\n]+)`", issue)
    found += re.findall(r"\b[A-Za-z_]+(?:\.[A-Za-z_]+)+\b", issue)
    found += re.findall(r"\b[a-z]+_[a-z0-9_]+\b", issue)
    found += re.findall(r"\b[A-Z][a-z]+[A-Z][A-Za-z]+\b", issue)
    found += re.findall(r"[\"']([^\"'\n]{8,80})[\"']", issue)
    seen, out = set(), []
    for f in found:
        if f not in seen:
            seen.add(f); out.append(f)
    return " ".join(out)[:1000]


def workspace(data: Path, task: dict, dest: Path) -> None:
    from swegemma.deduplication import extract_tar_archive, reconstruct_snapshot, resolve_task_snapshot_paths

    snap, base, patch = resolve_task_snapshot_paths(data / "snapshots", task["instance_id"], task["repo"])
    if base is not None:
        assert reconstruct_snapshot(base, patch, dest, fallback_path=snap if snap != base else None), task["instance_id"]
    else:
        extract_tar_archive(snap, dest)


def score(output: str, gold: dict) -> dict:
    files, funcs, section = [], [], None
    for line in output.splitlines():
        if line.startswith("TOP FILES"):
            section = "files"
        elif line.startswith("TOP FUNCTIONS"):
            section = "funcs"
        elif line.startswith("RELATED TESTS"):
            section = None
        elif section == "files" and (m := FILE_RE.match(line)):
            files.append(m.group(1))
        elif section == "funcs" and (m := FUNC_RE.match(line)):
            funcs.append((m.group(1), int(m.group(2)), int(m.group(3))))
    gset = set(gold)

    def func_hit(k):
        return any(f in gold and any(a <= hb and ha <= b for ha, hb in gold[f]) for f, a, b in funcs[:k])

    rank = next((r for r, f in enumerate(files, 1) if f in gset), None)
    return {"file_rank": rank, "hit1": bool(rank and rank <= 1), "hit3": bool(rank and rank <= 3),
            "hit5": bool(rank and rank <= 5), "fn_hit5": func_hit(5), "fn_hit10": func_hit(10),
            "n_gold": len(gset), "top3": files[:3]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--ids", type=Path, required=True)
    ap.add_argument("--script", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--query-mode", choices=["full", "idents"], default="full")
    args = ap.parse_args()
    ids = [l.strip() for l in args.ids.read_text().splitlines() if l.strip() and not l.startswith("#")]
    tasks = {t["instance_id"]: t for t in map(json.loads, open(args.data / "tasks.jsonl")) if t["instance_id"] in ids}
    rows = {}
    for iid in ids:
        t = tasks[iid]
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / "workspace"
            ws.mkdir()
            workspace(args.data, t, ws)
            query = make_query(t["problem_statement"], args.query_mode)
            cmd = [sys.executable, str(args.script.resolve()), "--repo", str(ws)]
            if "--query" in args.script.read_text():  # v2 takes the query as an argument, as the agent passes it
                cmd += ["--query", query]
            else:
                issue = Path(td) / "issue.txt"
                issue.write_text(query)
                cmd += ["--issue-file", str(issue)]
            p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
            rows[iid] = score(p.stdout, gold_hunks(t["patch"])) | {"exit": p.returncode, "lines": p.stdout.count("\n"),
                                                                   "query_chars": len(query)}
        print(iid, rows[iid], flush=True)
    n = len(rows)
    summary = {k: sum(r[k] for r in rows.values()) for k in ("hit1", "hit3", "hit5", "fn_hit5", "fn_hit10")}
    summary |= {"n": n, "errors": sum(r["exit"] != 0 for r in rows.values()),
                "max_output_lines": max(r["lines"] for r in rows.values())}
    args.out.write_text(json.dumps({"summary": summary, "per_task": rows}, indent=1))
    print("SUMMARY", summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
