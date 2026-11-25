"""Quality selection of training-pool tasks for teacher runs (the user asked for top-quality tasks only).

    python -I training/pool/select.py V1.parquet V2.parquet [--n 300] [--out data/pool/select]

Input: data/pool/candidates.jsonl (training/pool/statements.py: 2022+, gold 1-2 files and <= 60 lines, a test_patch,
our 4 dev/eval repos excluded, V1 test_score != 3 and difficulty < 2, V2 code A + intent complete, dev-format
statements, empty hints) and the SWE-rebench parquets it came from (HF nebius/SWE-rebench filtered,
nebius/SWE-rebench-V2 train; cc-by-4.0) for labels, gold patch, tests and licence.

Hard filters, each counted in the card (first failing reason only):
  licence     permissive and known (MIT, Apache-2.0, BSD, ISC, Unlicense, PostgreSQL, PSF); not custom/unknown
  year        created 2023 or later (dev: 2023-2026; fewer pre-cutoff PRs the teacher may have memorised)
  gold_nonpy  gold patch edits only .py files (dev: 129/129)
  spec        V1 issue_text_score <= 1 (well specified); V2 no test_alignment_issues, confidence >= 0.8
  tests       V1 test_score <= 1 (tests accept any valid fix); 1-10 FAIL_TO_PASS tests
  media       V1 has_media or has_git_commit_hash (screenshots or commit refs carry the spec)
  category    V2 documentation_enh, dev_ops_enh (not code fixes)
  thin        statement < 80 chars once "Fixes #N" refs and HTML comments are removed
  leak        statement holds >= 30% of the gold patch's added lines (>= 12 chars) verbatim, or a diff block
  implicit    the tests use a new public name (def/class/module added by the gold patch) that the statement never
              mentions: unsolvable without guessing (SWE-rebench V2's B2; its benchmark hands solvers that interface,
              ours does not)
Then one task per repo (newest first, then the clearest V1 statement or the most confident V2 label, then a hash),
repos in hash order, the first N. Writes <out>/selected.jsonl (features), <out>/ids.txt, <out>/card.json.
A later batch: --exclude <earlier ids.txt> (those tasks are skipped but count toward the cap) --per-repo K (at most K
tasks per repo across all batches, ranked as above) --out data/pool/select<k>.
Validity (gold resolves twice, empty fails, gold tests fast) is measured later on Kaggle, not here.
"""
import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
PERMISSIVE = re.compile(r"\b(MIT|Apache|BSD|ISC|Unlicense|PostgreSQL|PSF|Python Software Foundation)\b", re.I)
COPYLEFT = re.compile(r"GPL|MPL|EPL|CDDL|AGPL|LGPL|custom", re.I)
FIXES = re.compile(r"\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+(?:\S+/\S+)?#\d+", re.I)
DEF = re.compile(r"^[+-]\s*(?:async\s+)?(?:def|class)\s+([A-Za-z]\w*)", re.M)
NEWFILE = re.compile(r"^--- /dev/null\n\+\+\+ b/(\S+)", re.M)


def j(x):
    if isinstance(x, dict):
        return {k: j(v) for k, v in x.items()}
    return x.tolist() if hasattr(x, "tolist") else x


def h(s: str) -> int:
    return int(hashlib.sha256(s.encode()).hexdigest()[:12], 16)


def gold_files(p: str) -> list[str]:
    return re.findall(r"^\+\+\+ b/(\S+)", p, re.M)


def changed_lines(p: str) -> int:
    return sum(1 for l in p.splitlines() if l[:1] in "+-" and not l.startswith(("+++", "---")))


def thin(s: str) -> bool:
    return len(FIXES.sub("", re.sub(r"<!--.*?-->", "", s, flags=re.S)).strip()) < 80


def leak_share(patch: str, stmt: str) -> float:
    added = [l[1:].strip() for l in patch.splitlines()
             if l.startswith("+") and not l.startswith("+++") and len(l[1:].strip()) >= 12]
    return sum(a in stmt for a in added) / len(added) if added else 0.0


def implicit_names(patch: str, test_patch: str, stmt: str) -> list[str]:
    """New public names from the gold patch that the added test lines use and the statement never mentions."""
    added = {m.group(1) for m in DEF.finditer(patch) if m.group(0).startswith("+")}
    removed = {m.group(1) for m in DEF.finditer(patch) if m.group(0).startswith("-")}
    new = {n for n in added - removed if not n.startswith("_")}
    new |= {Path(f).stem for f in NEWFILE.findall(patch) if not Path(f).stem.startswith("_")}
    test_added = "\n".join(l[1:] for l in test_patch.splitlines() if l.startswith("+") and not l.startswith("+++"))
    return sorted(n for n in new if re.search(rf"\b{re.escape(n)}\b", test_added)
                  and not re.search(rf"\b{re.escape(n)}\b", stmt))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("v1", type=Path)
    ap.add_argument("v2", type=Path)
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "pool" / "select")
    ap.add_argument("--exclude", type=Path, action="append", default=[], help="ids.txt of earlier batches")
    ap.add_argument("--per-repo", type=int, default=1, help="cap per repo, earlier batches included")
    ap.add_argument("--min-year", type=int, default=2023, help="drop tasks created before this year (2023: fewer "
                    "PRs a teacher may have memorised; batch 4 relaxes it to 2022 for volume)")
    a = ap.parse_args()
    cand = {c["instance_id"]: c for c in map(json.loads, open(ROOT / "data" / "pool" / "candidates.jsonl"))}
    v1 = pd.read_parquet(a.v1)
    v1 = v1[v1.instance_id.isin(cand)]
    v2 = pd.read_parquet(a.v2, columns=["instance_id", "patch", "test_patch", "FAIL_TO_PASS", "license", "meta"])
    v2 = v2[v2.instance_id.isin(cand)]
    src = {}
    for r in v1.itertuples():
        m = j(r.meta)
        src[r.instance_id] = {"licence": r.license_name, "patch": r.patch, "test_patch": r.test_patch,
                              "f2p": len(r.FAIL_TO_PASS), "issue_text_score": m["llm_score"]["issue_text_score"],
                              "test_score": m["llm_score"]["test_score"], "difficulty": m["llm_score"]["difficulty_score"],
                              "validators": m.get("failed_lite_validators") or []}
    for r in v2.itertuples():
        m = j(r.meta)["llm_metadata"]
        src[r.instance_id] = {"licence": r.license, "patch": r.patch, "test_patch": r.test_patch, "f2p": len(r.FAIL_TO_PASS),
                              "confidence": m.get("confidence", 0), "align": m.get("test_alignment_issues") or [],
                              "categories": m.get("pr_categories") or [], "difficulty": m.get("difficulty")}
    assert set(src) == set(cand), (len(src), len(cand))

    drops, kept = Counter(), []
    for iid, c in sorted(cand.items()):
        s, st = src[iid], c["problem_statement"]
        v1row = c["source"] == "swe-rebench-v1"
        lic = s["licence"] if isinstance(s["licence"], str) else ""
        reason = None
        if not PERMISSIVE.search(lic) or COPYLEFT.search(lic):
            reason = "licence"
        elif int(c["created_at"][:4]) < a.min_year:
            reason = "year"
        elif any(not f.endswith(".py") for f in gold_files(s["patch"])):
            reason = "gold_nonpy"
        elif (v1row and s["issue_text_score"] > 1) or (not v1row and (s["align"] or s["confidence"] < 0.8)):
            reason = "spec"
        elif (v1row and s["test_score"] > 1) or not 1 <= s["f2p"] <= 10:
            reason = "tests"
        elif v1row and {"has_media", "has_git_commit_hash"} & set(s["validators"]):
            reason = "media"
        elif not v1row and {"documentation_enh", "dev_ops_enh"} & set(s["categories"]):
            reason = "category"
        elif thin(st):
            reason = "thin"
        elif leak_share(s["patch"], st) >= 0.3 or re.search(r"```diff|^@@ .* @@", st, re.M):
            reason = "leak"
        elif implicit_names(s["patch"], s["test_patch"], st):
            reason = "implicit"
        if reason:
            drops[reason] += 1
            continue
        kept.append({"instance_id": iid, "repo": c["repo"], "source": c["source"], "created_at": c["created_at"],
                     "year": int(c["created_at"][:4]), "statement_kind": c["statement_kind"],
                     "statement_chars": len(st), "gold_files": len(gold_files(s["patch"])),
                     "gold_lines": changed_lines(s["patch"]), "f2p": s["f2p"], "difficulty": s["difficulty"],
                     "licence": lic, "categories": s.get("categories", []),
                     "clarity": -s["issue_text_score"] if v1row else s["confidence"]})

    excluded = {l.strip() for f in a.exclude for l in f.read_text().splitlines() if l.strip()}
    by_repo = {}
    for k in kept:
        by_repo.setdefault(k["repo"], []).append(k)
    best = []
    for v in by_repo.values():
        v = sorted(v, key=lambda k: (-k["year"], -k["clarity"], h(k["instance_id"])))
        room = a.per_repo - sum(k["instance_id"] in excluded for k in v)
        best += [k for k in v if k["instance_id"] not in excluded][: max(room, 0)]
    best.sort(key=lambda k: (h(k["repo"]), -k["year"], -k["clarity"], h(k["instance_id"])))
    sel = best[: a.n]

    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "selected.jsonl").write_text("".join(json.dumps(k) + "\n" for k in sel))
    (a.out / "ids.txt").write_text("".join(k["instance_id"] + "\n" for k in sel))

    def dist(rows, key):
        return dict(sorted(Counter(r[key] if not isinstance(r[key], list) else tuple(r[key]) for r in rows).items(),
                           key=lambda kv: str(kv[0])))

    def q(rows, key):
        x = sorted(r[key] for r in rows)
        return [x[int(len(x) * p)] for p in (0.1, 0.25, 0.5, 0.75, 0.9)] if x else []

    card = {"candidates": len(cand), "drops": dict(drops.most_common()), "kept": len(kept), "repos_kept": len(by_repo),
            "selected": len(sel), "per_repo": a.per_repo, "excluded": len(excluded),
            "selected_repos": len({k["repo"] for k in sel}),
            "selected_by": {k: dist(sel, k) for k in ("year", "source", "statement_kind", "gold_files", "difficulty")},
            "selected_quantiles": {k: q(sel, k) for k in ("gold_lines", "f2p", "statement_chars")},
            "kept_by_year": dist(kept, "year"),
            "inputs": {"candidates_sha256": hashlib.sha256((ROOT / "data/pool/candidates.jsonl").read_bytes()).hexdigest()[:16],
                       "v1": a.v1.name, "v2": a.v2.name,
                       "exclude": [f.name for f in a.exclude]}}
    (a.out / "card.json").write_text(json.dumps(card, indent=1))
    print(json.dumps(card, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
