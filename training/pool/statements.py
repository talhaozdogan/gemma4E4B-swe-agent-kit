"""Training-pool candidates with competition-style statements (training/PLAN.md 6b).

python -I training/pool/statements.py V1.parquet PR_DIR V2.parquet OUT.jsonl

V1 = HF nebius/SWE-rebench filtered, V2 = HF nebius/SWE-rebench-V2 train (both cc-by-4.0); PR_DIR holds one JSON per
V1 task from training/pool/fetch_pr.sh (GitHub API: title, body, merged_at, base sha).

Statement = PR title + "\\n\\n" + raw body, the dev format (128/129 dev statements; CRLF kept, as in 91/129).
Thin statements (< 80 chars once "Fixes #N" and HTML comments are removed) are 30% of the pool vs 12% of dev; the
pool's PRs always link an issue (99% vs dev 15%), so for a thin PR the linked issue holds the spec. A thin task keeps
its PR text with probability KEEP_THIN (pool thin share then ~= dev's) and otherwise uses the issue text in the same
title + blank line + body format. Hints are always empty (the harness would add a "## Hints" section).
"""
import glob
import hashlib
import json
import re
import sys

import pandas as pd

EXCL = {'tiangolo/fastapi', 'fastapi/fastapi', 'Textualize/rich', 'psf/requests', 'encode/httpx'}
KEEP_THIN = 0.35
BOT = re.compile(r'\[bot\]|dependabot|pre-commit|renovate', re.I)
FIXES = re.compile(r'\b(?:fix(?:es|ed)?|close[sd]?|resolve[sd]?)\s+(?:\S+/\S+)?#\d+', re.I)


def patch_size(p):
    files = re.findall(r'^\+\+\+ b/(\S+)', p, re.M)
    return len(files), sum(1 for l in p.splitlines() if l[:1] in '+-' and not l.startswith(('+++', '---')))


def base_filter(df, year):
    st = df.patch.map(patch_size)
    return (~df.repo.isin(EXCL) & st.map(lambda x: 1 <= x[0] <= 2 and x[1] <= 60) & (df.test_patch.str.len() > 0)
            & (year >= 2022))


def thin(s):
    return len(FIXES.sub('', re.sub(r'<!--.*?-->', '', s, flags=re.S)).strip()) < 80


def title_body(title, body):
    return title.strip() + ('\n\n' + body if body and body.strip() else '')


def split_first(s):  # "title\nbody" (V1 issue text, V2 pr_description / problem_statement) -> dev format
    t, _, b = s.partition('\n')
    return title_body(t, b)


def keep_thin(iid):
    return int(hashlib.sha256(iid.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF < KEEP_THIN


def gold_files(p):
    return re.findall(r'^\+\+\+ b/(\S+)', p, re.M)


def main(v1_path, pr_dir, v2_path, out):
    rows = []
    v1 = pd.read_parquet(v1_path)
    v1 = v1[base_filter(v1, pd.to_datetime(v1.created_at).dt.year)]
    sc = lambda s: v1.meta.map(lambda m: (m.get('llm_score') or {}).get(s))
    v1 = v1[(sc('test_score') != 3) & ~(sc('difficulty_score') >= 2)]
    prs = {p['iid']: p for p in (json.load(open(f)) for f in glob.glob(f'{pr_dir}/*.json')) if not p.get('error')}
    for r in v1.itertuples():
        p = prs.get(r.instance_id)
        if not p or p.get('base') != r.base_commit:
            continue
        rows.append(dict(instance_id=r.instance_id, source='swe-rebench-v1', repo=r.repo, base_commit=r.base_commit,
                         created_at=str(r.created_at), pr_number=p['number'],
                         pr=title_body(p['title'], p.get('body') or ''), issue=split_first(r.problem_statement),
                         patch=r.patch))
    v2 = pd.read_parquet(v2_path)
    v2 = v2[v2.language == 'python']
    v2 = v2[base_filter(v2, pd.to_datetime(v2.created_at, format='mixed').dt.year)]
    lm = v2.meta.map(lambda m: m.get('llm_metadata') or {})
    v2 = v2[lm.map(lambda x: x.get('code') == 'A' and x.get('intent_completeness') == 'complete')
            & ~v2.meta.map(lambda m: bool(BOT.search(str(m.get('pr_author')))))]
    seen = {(r['repo'], r['base_commit']) for r in rows}
    n_dup = 0
    for r in v2.itertuples():
        if (r.repo, r.base_commit) in seen:  # V2 has labels: replace the V1 copy
            rows = [x for x in rows if (x['repo'], x['base_commit']) != (r.repo, r.base_commit)]
            n_dup += 1
        rows.append(dict(instance_id=r.instance_id, source='swe-rebench-v2', repo=r.repo, base_commit=r.base_commit,
                         created_at=str(r.created_at), pr_number=int(r.instance_id.rsplit('-', 1)[1]),
                         pr=split_first(r.pr_description), issue=split_first(r.problem_statement), patch=r.patch))
    by_repo = {}
    with open(out, 'w') as f:
        for x in sorted(rows, key=lambda x: hashlib.sha256(x['instance_id'].encode()).hexdigest()):
            x['thin_pr'] = thin(x['pr'])
            use_pr = not x['thin_pr'] or keep_thin(x['instance_id'])
            x['statement_kind'] = 'pr' if use_pr else 'issue'
            x['problem_statement'] = x['pr'] if use_pr else x['issue']
            x['hints_text'] = ''
            x['repo_rank'] = by_repo[x['repo']] = by_repo.get(x['repo'], 0) + 1  # cap at build time (e.g. <= 10)
            x['gold_files'] = gold_files(x.pop('patch'))
            f.write(json.dumps(x) + '\n')
    df = pd.DataFrame(rows)
    print(f"rows {len(df)} (v1 {sum(df.source == 'swe-rebench-v1')}, v2 {sum(df.source == 'swe-rebench-v2')}, "
          f"v1/v2 duplicates replaced {n_dup}), repos {df.repo.nunique()}, capped<=10 {sum(df.repo_rank <= 10)}")
    print('thin PR share', round(df.thin_pr.mean(), 3), '| statement kinds', df.statement_kind.value_counts().to_dict(),
          '| thin in final statements', round((df.thin_pr & (df.statement_kind == 'pr')).mean(), 3))


if __name__ == '__main__':
    main(*sys.argv[1:5])
