#!/usr/bin/env python3
"""E023 'alternative' Step 2: offline code-nav benchmark (no model). Kaggle CPU kernel ozdogant/e023-step2-codenav.

    .venv/bin/python -I kaggle/e023-step2/build.py && .venv/bin/kaggle kernels push -p kaggle/e023-step2

Tasks: every valid pool task in the pool env packs (split 50/50 into tuning and held-out halves, stratified by repo)
and the 31 dev tasks (eval/dev.txt; the 87 eval tasks are never loaded). Gold: the gold patch's non-test .py files and
the innermost function/method/class around each changed line. Methods: code-nav with its default weights, code-nav with
weights tuned on the tuning half only (random search on nav.features), the localize skill, and grep. Recall@1/3/5 at
file and symbol level, by statement kind (full report vs thin PR description). Stop rule (pre-registered): on the
held-out half, tuned code-nav beats localize and grep on Top-5 file recall AND reaches >= 50% Top-5 symbol recall.
Output: step2-report.json, step2-tasks.jsonl (per task), printed summary. Every task is isolated: errors are counted.
"""
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
E = ROOT / "experiments/E023-alternative"
SRC = {"nav.py": (E / "src/nav.py").read_text(), "alt_state.py": (E / "src/alt_state.py").read_text(),
       "localize.py": (ROOT / "agent/skills/localize/scripts/localize.py").read_text()}
DEV = [l.split()[0] for l in (ROOT / "eval/dev.txt").read_text().splitlines() if l.strip()]
PACKS = ["pool-env-pack-s1", "pool-env-pack-s2", "pool-env-pack-x-s1", "pool-env-pack-x-s2", "pool-env-pack-y-s1",
         "pool-env-pack-y-s2", "pool-env-pack-y-s3", "pool-env-pack-z-s1", "pool-env-pack-z-s2", "pool-env-pack-z-s3"]

code = r'''import glob, hashlib, json, os, random, re, shutil, subprocess, sys, tarfile, tempfile, time, traceback
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
T0 = time.time()
W = Path('/kaggle/working'); (W / 'code').mkdir(parents=True, exist_ok=True)
SRC = ''' + repr(SRC) + r'''
DEV_IDS = ''' + repr(DEV) + r'''
for n, s in SRC.items(): (W / 'code' / n).write_text(s)
sys.path.insert(0, str(W / 'code'))
import nav
REPORT = {'step': 2, 'experiment': 'E023-alternative', 'errors': []}
def save(): (W / 'step2-report.json').write_text(json.dumps(REPORT, indent=1, default=str))
save()
TESTY = re.compile(r"(^|/)(tests?|testing)/|(^|/)test_[^/]*\.py$|_test\.py$|(^|/)conftest\.py$")
THIN = re.compile(r"(?i)^\s*(fix|fixes|feat|feature|add|adds|update|support|allow|bump|refactor|chore|docs?|enh|bug|"
                  r"improve|make|use|remove|handle)\b[\w ]*[:(]|this pr\b|pull request|^\s*(closes|fixes|resolves) #")
# 1. tasks and snapshots
SN = Path('/tmp/snaps'); SN.mkdir(exist_ok=True)  # outside /kaggle/working: not in the output
tasks = {}
for pk in sorted(glob.glob('/kaggle/input/**/pool-data.tar', recursive=True)):
    try:
        info = json.loads((Path(pk).parent / 'pack.json').read_text())
        valid = set(info.get('valid_ids') or [])
        with tarfile.open(pk) as tf:
            members = tf.getmembers()
            tj = next(m for m in members if m.name.endswith('tasks.jsonl'))
            for l in tf.extractfile(tj).read().decode().splitlines():
                x = json.loads(l)
                if x['instance_id'] in valid and x['instance_id'] not in tasks:
                    tasks[x['instance_id']] = dict(x, split='pool', pack=Path(pk).parent.name)
            for m in members:
                if m.isfile() and m.name.endswith('.tgz') and '/snapshots/' in m.name:
                    iid = Path(m.name).name[:-4]
                    if iid in tasks and not (SN / f'{iid}.tgz').exists():
                        with tf.extractfile(m) as fsrc, open(SN / f'{iid}.tgz', 'wb') as fdst:
                            shutil.copyfileobj(fsrc, fdst)
        print('pack', Path(pk).parent.name, 'valid', len(valid), '| tasks so far', len(tasks), flush=True)
    except Exception as e:
        REPORT['errors'].append({'pack': pk, 'error': f'{type(e).__name__}: {e}'[:300]})
comp = sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl', recursive=True))
if comp:
    for l in open(comp[0]):
        x = json.loads(l)
        if x['instance_id'] in DEV_IDS:  # dev split only; eval tasks are skipped unread
            src = Path(comp[0]).parent / 'snapshots' / f"{x['instance_id']}.tgz"
            if src.exists():
                tasks[x['instance_id']] = dict(x, split='dev', pack='competition')
                if not (SN / src.name).exists():
                    os.symlink(src, SN / src.name)
pool_ids = sorted(i for i, t in tasks.items() if t['split'] == 'pool' and (SN / f'{i}.tgz').exists())
by_repo = defaultdict(list)
for i in pool_ids:
    by_repo[tasks[i]['repo']].append(i)
half = {}
for r_i, repo in enumerate(sorted(by_repo, key=lambda r: hashlib.sha1(r.encode()).hexdigest())):
    for j, i in enumerate(sorted(by_repo[repo])):  # stratified by repo: alternate within each repo
        half[i] = 'tuning' if (j + r_i) % 2 == 0 else 'heldout'
for i in tasks:
    if tasks[i]['split'] == 'dev':
        half[i] = 'dev'
REPORT['tasks'] = {k: sum(1 for v in half.values() if v == k) for k in ('tuning', 'heldout', 'dev')}
print('tasks', REPORT['tasks'], f'| setup {time.time() - T0:.0f} s', flush=True); save()

def gold_sets(patch, repo):
    files, lines, f, old = [], {}, None, 0
    for l in (patch or '').splitlines():
        if l.startswith('--- '):
            continue
        if l.startswith('+++ '):
            f = l[6:] if l.startswith('+++ b/') else None
            if f and (not f.endswith('.py') or TESTY.search(f)):
                f = None
            if f and f not in files:
                files.append(f); lines[f] = set()
        elif l.startswith('@@'):
            m = re.match(r'@@ -(\d+)', l); old = int(m.group(1)) if m else 0
        elif f:
            if l.startswith('-'):
                lines[f].add(old); old += 1
            elif l.startswith('+'):
                lines[f].add(max(1, old))
            else:
                old += 1
    syms = []
    for f in files:
        src, tree = nav.parse_file(repo, f)
        if tree is None:
            continue
        ss = nav.symbols_of(src, tree)
        for ln in lines[f]:
            inner = [s for s in ss if s['start'] <= ln <= s['end']]
            if inner:
                s = min(inner, key=lambda s: s['end'] - s['start'])
                syms.append((f, s['start'], s['end'], s['qual']))
    return {'files': files, 'lines': {k: sorted(v) for k, v in lines.items()}, 'symbols': sorted(set(syms))}

def sym_hit(pred, gold):  # pred: (file, start, end, kind)
    f, a, b, kind = pred
    starts = {s[1] for s in gold['symbols'] if s[0] == f}
    return a in starts or (kind != 'class' and any(a <= ln <= b for ln in gold['lines'].get(f, [])))

def run_localize(repo, statement):
    p = Path(tempfile.mkstemp(suffix='.txt')[1]); p.write_text(statement)
    try:
        r = subprocess.run([sys.executable, str(W / 'code/localize.py'), '--repo', repo, '--issue-file', str(p),
                            '--top-files', '5', '--top-funcs', '5'], capture_output=True, text=True, timeout=300)
        out = r.stdout
    finally:
        p.unlink()
    files, syms, sec = [], [], None
    for l in out.splitlines():
        if l.startswith('TOP FILES'): sec = 'f'; continue
        if l.startswith('TOP FUNCTIONS'): sec = 's'; continue
        if l.startswith('RELATED TESTS'): sec = None; continue
        m = re.match(r'\s+[-\d.]+\s+(\S+)$', l)
        if sec == 'f' and m:
            files.append(m.group(1))
        m = re.match(r'\s+[-\d.]+\s+(\S+):(\d+)-(\d+)\s+(class|def|async def) (\w+)', l)
        if sec == 's' and m:
            syms.append((m.group(1), int(m.group(2)), int(m.group(3)), 'class' if m.group(4) == 'class' else 'def'))
    return files[:5], syms[:5]

def grep_rank(idx, statement):
    sys.path.insert(0, str(W / 'code'))
    import localize
    ids = localize.code_identifiers(statement) or {t for t in re.findall(r'[A-Za-z_]\w{3,}', statement)}
    pats = [re.compile(r'\b' + re.escape(t) + r'\b') for t in list(ids)[:40]]
    fs, ss = {}, []
    for rel, f in idx['files'].items():
        for s in f['symbols']:
            c = sum(len(p.findall(s['body'])) for p in pats)
            if c:
                ss.append((c, rel, s['start'], s['end'], s['kind']))
                fs[rel] = fs.get(rel, 0) + c
    ss.sort(key=lambda x: (-x[0], x[4] == 'class', x[1], x[2]))
    return [f for f, _ in sorted(fs.items(), key=lambda x: -x[1])[:5]], [(r, a, b, k) for _, r, a, b, k in ss[:5]]

def evaluate(iid):
    t = tasks[iid]; td = tempfile.mkdtemp(dir='/tmp'); t0 = time.time()
    try:
        with tarfile.open(SN / f'{iid}.tgz') as tf:
            tf.extractall(td, filter='data')
        tops = [p for p in Path(td).iterdir()]
        repo = str(tops[0]) if len(tops) == 1 and tops[0].is_dir() else td
        gold = gold_sets(t['patch'], repo)
        if not gold['files']:
            return {'iid': iid, 'skip': 'no non-test .py file in the gold patch'}
        idx = nav.build_index(repo)
        feats = nav.features(idx, t['problem_statement'])
        ranked, fscores = nav.rank(idx, t['problem_statement'])
        lf, ls = run_localize(repo, t['problem_statement'])
        gf, gs = grep_rank(idx, t['problem_statement'])
        cn = nav.search(repo, t['problem_statement'])  # code-nav's search mode: the localize ranker (user, 2026-11-26)
        cn_syms = [(x['file'], x['start'], x['end'], x['kind']) for x in cn['syms']]
        fid_files = cn['files'] == lf
        fid_syms = len(cn_syms) == len(ls) and all(c[0] == l[0] and c[1] <= l[1] <= c[2] for c, l in zip(cn_syms, ls))
        files = sorted({s['file'] for s in feats})
        fi = {f: i for i, f in enumerate(files)}
        return {'iid': iid, 'half': half[iid], 'repo': t['repo'], 'thin': bool(THIN.search(t['problem_statement'][:600])),
                'gold_files': gold['files'], 'gold_symbols': gold['symbols'], 'gold_lines': gold['lines'],
                'nav_files': [f for f, _ in sorted(fscores.items(), key=lambda x: -x[1])[:5]],
                'nav_syms': [(r['file'], r['start'], r['end'], r['kind']) for r in ranked[:5]],
                'loc_files': lf, 'loc_syms': ls, 'grep_files': gf, 'grep_syms': gs,
                'cn_files': cn['files'], 'cn_syms': cn_syms, 'fid_files': fid_files, 'fid_syms': fid_syms,
                'feat_files': files, 'feat': [[fi[s['file']], s['start'], s['end'], int(s['kind'] == 'class')] + s['f'] for s in feats],
                'n_files': len(idx['files']), 'seconds': round(time.time() - t0, 1)}
    except Exception as e:
        return {'iid': iid, 'error': f'{type(e).__name__}: {e}'[:400], 'trace': traceback.format_exc()[-1200:]}
    finally:
        shutil.rmtree(td, ignore_errors=True)

ids = sorted(half)
res = []
import multiprocessing
with ProcessPoolExecutor(4, mp_context=multiprocessing.get_context('fork')) as ex, open(W / 'step2-tasks.jsonl', 'w') as out:
    for k, r in enumerate(ex.map(evaluate, ids, chunksize=1), 1):
        res.append(r)
        out.write(json.dumps({x: v for x, v in r.items() if x != 'feat'}) + '\n'); out.flush()
        if k % 25 == 0 or k == len(ids):
            print(f'{k}/{len(ids)} tasks, {(time.time() - T0) / 60:.0f} min, errors {sum(1 for x in res if "error" in x)}', flush=True)
REPORT['errors'] += [{'iid': r['iid'], 'error': r['error']} for r in res if 'error' in r]
REPORT['skipped'] = [{'iid': r['iid'], 'why': r['skip']} for r in res if 'skip' in r]
ok = [r for r in res if 'nav_files' in r]
save()
'''

metrics = r'''# 2. recall: default code-nav, tuned code-nav (tuning half only), localize, grep
import numpy as np
def recall(rows, fkey, skey):
    out = {}
    for k in (1, 3, 5):
        out[f'file@{k}'] = round(sum(any(f in r['gold_files'] for f in r[fkey][:k]) for r in rows) / max(1, len(rows)), 3)
        rs = [r for r in rows if r['gold_symbols']]
        gold = lambda r: {'symbols': [tuple(s) for s in r['gold_symbols']], 'lines': r['gold_lines']}
        out[f'symbol@{k}'] = round(sum(any(sym_hit(tuple(p), gold(r)) for p in r[skey][:k]) for r in rs) / max(1, len(rs)), 3)
    out['n'] = len(rows); out['n_with_symbols'] = sum(1 for r in rows if r['gold_symbols'])
    return out
FEAT = list(nav.FEATURES)
def rank_with(r, w):
    if not r['feat']:
        return [], []
    a = np.array(r['feat'], dtype=float)
    sc = a[:, 4:] @ np.array(w)
    order = np.lexsort((a[:, 1], a[:, 3], -sc))
    syms = [(r['feat_files'][int(a[i, 0])], int(a[i, 1]), int(a[i, 2]), 'class' if a[i, 3] else 'def') for i in order[:5] if sc[i] > 0]
    best = {}
    for i in order:
        if sc[i] <= 0: break
        f = r['feat_files'][int(a[i, 0])]
        best.setdefault(f, sc[i])
    return [f for f, _ in sorted(best.items(), key=lambda x: -x[1])[:5]], syms
def with_weights(rows, w):
    out = []
    for r in rows:
        f, s = rank_with(r, w)
        out.append(dict(r, tf=f, ts=s))
    return out
def objective(rows, w):
    m = recall(with_weights(rows, w), 'tf', 'ts')
    return m['file@5'] + m['symbol@5']
tune = [r for r in ok if r['half'] == 'tuning']
default_w = [nav.DEFAULT_W[k] for k in FEAT]
grid = [0, 0.5, 1, 2, 3, 5, 8]
rng = random.Random(0)
cands = [default_w] + [[rng.choice(grid) for _ in FEAT] for _ in range(400)]
t1 = time.time(); best_w, best_o = default_w, -1
for i, w in enumerate(cands):
    if not any(w): continue
    o = objective(tune, w)
    if o > best_o:
        best_w, best_o = w, o
    if i % 100 == 0:
        print(f'tuning {i}/{len(cands)}: best {best_o:.3f} {dict(zip(FEAT, best_w))}', flush=True)
REPORT['tuned_weights'] = dict(zip(FEAT, best_w)); REPORT['default_weights'] = dict(zip(FEAT, default_w))
REPORT['tuning_objective'] = {'default': round(objective(tune, default_w), 3), 'tuned': round(best_o, 3), 'seconds': round(time.time() - t1)}
table = {}
for part in ('tuning', 'heldout', 'dev'):
    rows = [r for r in ok if r['half'] == part]
    for strat, sub in (('all', rows), ('full', [r for r in rows if not r['thin']]), ('thin', [r for r in rows if r['thin']])):
        if not sub: continue
        tw = with_weights(sub, best_w)
        table[f'{part}/{strat}'] = {'code-nav (localize ranker)': recall(sub, 'cn_files', 'cn_syms'),
                                    'code-nav v1 default': recall(sub, 'nav_files', 'nav_syms'),
                                    'code-nav v1 tuned': recall(tw, 'tf', 'ts'),
                                    'localize': recall(sub, 'loc_files', 'loc_syms'),
                                    'grep': recall(sub, 'grep_files', 'grep_syms')}
REPORT['recall'] = table
h = table.get('heldout/all', {})
if h:
    nav_t, loc, gr = h['code-nav (localize ranker)'], h['localize'], h['grep']
    REPORT['stop_rule'] = {
        'beats_localize_file@5': nav_t['file@5'] > loc['file@5'], 'beats_grep_file@5': nav_t['file@5'] > gr['file@5'],
        'symbol@5_ge_50pct': nav_t['symbol@5'] >= 0.5,
        'values': {'code-nav (localize ranker)': nav_t, 'localize': loc, 'grep': gr},
        'note': 'code-nav search now IS the localize ranker (user decision), so beats_localize cannot hold; the fidelity rates show it matches'}
    REPORT['fidelity'] = {part: {'files_identical': round(sum(r['fid_files'] for r in ok if r['half'] == part) / max(1, sum(1 for r in ok if r['half'] == part)), 3),
                                 'functions_identical': round(sum(r['fid_syms'] for r in ok if r['half'] == part) / max(1, sum(1 for r in ok if r['half'] == part)), 3)}
                          for part in ('tuning', 'heldout', 'dev')}
    REPORT['stop_rule']['PASS'] = all(v for k, v in REPORT['stop_rule'].items() if k not in ('values', 'note'))
REPORT['minutes'] = round((time.time() - T0) / 60, 1)
save()
print('\n=== Step 2 recall (file@k / symbol@k) ===')
for part, d in table.items():
    print(f'\n[{part}] n={next(iter(d.values()))["n"]}')
    for meth, m in d.items():
        print(f"  {meth:18} file@1 {m['file@1']:.2f} @3 {m['file@3']:.2f} @5 {m['file@5']:.2f} | symbol@1 {m['symbol@1']:.2f} @3 {m['symbol@3']:.2f} @5 {m['symbol@5']:.2f}")
print('\ntuned weights (code-nav v1, reference only)', REPORT['tuned_weights'])
print('FIDELITY (code-nav search vs the localize skill output)', json.dumps(REPORT.get('fidelity')))
print('STOP RULE', json.dumps({k: v for k, v in REPORT.get('stop_rule', {}).items() if k != 'values'}))
print('errors', len(REPORT['errors']), '| skipped', len(REPORT['skipped']), f"| {REPORT['minutes']} min")
'''

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source":
                 "# E023 alternative: Step 2 v2, offline code-nav benchmark (search = the localize ranker)\nNo model. Pool tasks (tuning / held-out halves, "
                 "stratified by repo) and the 31 dev tasks; the 87 eval tasks are never loaded. Built by "
                 "`kaggle/e023-step2/build.py`."},
                {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": code},
                {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None, "source": metrics}]}
(HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
meta = {"id": "ozdogant/e023-step2-codenav", "title": "e023 step2 codenav", "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": [], "competition_sources": ["gemma-4-developer-agent"],
        "kernel_sources": [f"ozdogant/{p}" for p in PACKS], "model_sources": [],
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
(HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
compile(code, "<step2>", "exec")
compile(metrics, "<metrics>", "exec")
print("wrote", HERE, "| dev ids", len(DEV), "| packs", len(PACKS))
