"""Build the training-pool validity notebook (CPU, internet on, no GPU quota):
`python kaggle/pool-validity/build.py [N] [MIN_YEAR] [SEED] [FALLBACK] [SOURCE] [BUILD_REQ] [IDS]` (defaults 50 2016 0 0 v1 0).
IDS (SOURCE pool only) = a file of instance ids (training/pool/select.py ids.txt): exactly those tasks, in that
order; N, MIN_YEAR and SEED are then ignored.
BUILD_REQ 1 = scorer_env SCORER_BUILD_REQUIRES (repo build backends in the deps env, editable install redone).
SOURCE v2 = SWE-rebench-V2 Python rows with clean labels (code A, intent complete); their statement is the raw PR
title + body (`pr_description`), like the competition's, and hints are empty (training/PLAN.md 6b).
SOURCE pool = N tasks (one per repo, seed SEED) sampled locally from data/pool/candidates.jsonl (training/pool/
statements.py: V1+V2 after label filters and dedupe); their dev-format statements are embedded in the notebook.

Samples N tasks (one per repo, created in MIN_YEAR or later) from SWE-rebench's filtered split with the training/PLAN.md
section 6 filters (our 4 dev/eval repos excluded; gold patch 1-2 files and <= 60 changed lines; test_patch present),
converts them to the competition layout (tasks.jsonl + snapshots/<id>.tgz from a depth-1 fetch of base_commit),
builds scorer-like environments with tools/scorer_env.py (Python 3.13, deps as of the task date; DEFAULT_RECIPE plus
SWE-rebench's pip_packages as extra_requirements; FALLBACK=1 retries a failed install with the newest versions), and runs tools/calibrate.py gold and empty. Valid = the deps env built, gold
resolves twice and empty does not, gold verification <= 120 s. Output: pool-validity.csv, the converted tasks.jsonl, deps meta, logs. Nothing here is training
data; it measures whether the conversion works before any teacher spend."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
ARGS = sys.argv[1:] + ["50", "2016", "0", "0", "v1", "0"][len(sys.argv) - 1:]
BUILD_REQ = int(ARGS[5])
IDS = ARGS[6] if len(ARGS) > 6 else ""
N, MIN_YEAR, SEED, FALLBACK = [int(x) for x in ARGS[:4]]
SOURCE = ARGS[4]
assert SOURCE in ("v1", "v2", "pool"), SOURCE
POOL_SEL = []
if SOURCE == "pool":
    import random
    cands = [json.loads(l) for l in open(ROOT / "data" / "pool" / "candidates.jsonl")]
    if IDS:  # an explicit, already selected list, taken whole (the per-repo cap is the selector's job)
        by_id = {c["instance_id"]: c for c in cands}
        ids = [l.split()[0] for l in Path(IDS).read_text().splitlines() if l.strip()]
        assert len(set(ids)) == len(ids) and all(i in by_id for i in ids), "unknown or duplicate ids"
        cands, N, MIN_YEAR = [by_id[i] for i in ids], len(ids), 0
    else:
        random.Random(SEED).shuffle(cands)
    seen = set()
    for c in cands:
        if (IDS or c["repo"] not in seen) and int(c["created_at"][:4]) >= MIN_YEAR and len(POOL_SEL) < N:
            seen.add(c["repo"])
            POOL_SEL.append({k: c[k] for k in ("source", "instance_id", "problem_statement", "statement_kind")})
CALIBRATE = (ROOT / "tools" / "calibrate.py").read_text()
SCORER_ENV = (ROOT / "tools" / "scorer_env.py").read_text()
CAL = (ROOT / "kaggle" / "calibration" / "build.py").read_text()
install = CAL.split("install = r'''", 1)[1].split("'''", 1)[0]

convert = f"N, MIN_YEAR, SEED, SOURCE = {N}, {MIN_YEAR}, {SEED}, {SOURCE!r}\nPOOL_SEL = {POOL_SEL!r}\n" + r'''import json, random, re, tarfile, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
URLS = {'v1': 'https://huggingface.co/api/datasets/nebius/SWE-rebench/parquet/default/filtered/0.parquet',
        'v2': 'https://huggingface.co/api/datasets/nebius/SWE-rebench-V2/parquet/default/train/0.parquet'}
def load(src):
    PARQUET = Path(f'/tmp/rebench-{src}.parquet')
    if not PARQUET.exists(): urllib.request.urlretrieve(URLS[src], PARQUET)
    df = pd.read_parquet(PARQUET)
    df['src_ds'] = src
    if src == 'v2':
        df = df[df.language == 'python'].copy(); df['src_ds'] = src
        df['created_at'] = pd.to_datetime(df.created_at, unit='ms') if pd.api.types.is_numeric_dtype(df.created_at) else pd.to_datetime(df.created_at, format='mixed')
        if SOURCE == 'v2':
            lm = df.meta.map(lambda m: (m or {}).get('llm_metadata') or {})
            df = df[lm.map(lambda x: x.get('code') == 'A' and x.get('intent_completeness') == 'complete')]
    return df
if SOURCE == 'pool':  # selection, filters and statements come from data/pool/candidates.jsonl (embedded above)
    STMT = {(x['source'], x['instance_id']): x['problem_statement'] for x in POOL_SEL}
    parts = []
    for src in ('v1', 'v2'):
        d = load(src); want = {i for s_, i in STMT if s_ == f'swe-rebench-{src}'}
        parts.append(d[d.instance_id.isin(want)][['instance_id', 'repo', 'base_commit', 'patch', 'test_patch', 'created_at', 'install_config', 'src_ds']])
    df = pd.concat(parts, ignore_index=True)
    df['created_at'] = df.created_at.map(lambda v: pd.Timestamp(v).tz_localize(None) if pd.Timestamp(v).tzinfo else pd.Timestamp(v))
    df['pool_statement'] = [STMT[(f'swe-rebench-{s_}', i)] for s_, i in zip(df.src_ds, df.instance_id)]
else:
    df = load(SOURCE)
EXCL = {'tiangolo/fastapi', 'fastapi/fastapi', 'Textualize/rich', 'psf/requests', 'encode/httpx'}
def pstats(p):
    files = re.findall(r'^\+\+\+ b/(\S+)', p, re.M)
    return len(files), sum(1 for l in p.splitlines() if l[:1] in '+-' and not l.startswith(('+++', '---')))
st = df.patch.map(pstats)
keep = (~df.repo.isin(EXCL) & st.map(lambda x: 1 <= x[0] <= 2 and x[1] <= 60) & (df.test_patch.str.len() > 0)
        & (pd.to_datetime(df.created_at).dt.year >= MIN_YEAR))
sel = df[keep] if SOURCE == 'pool' else df[keep].sample(frac=1, random_state=SEED).drop_duplicates('repo').head(N)
print('selectable', int(keep.sum()), 'sampled', len(sel))
POOL = Path('/kaggle/working/pool'); (POOL / 'snapshots').mkdir(parents=True, exist_ok=True)
if not (POOL / 'wheels').exists(): os.symlink(DATA / 'wheels', POOL / 'wheels')
def iso(v):
    t = pd.Timestamp(v)
    return (t.tz_convert(None) if t.tzinfo else t).strftime('%Y-%m-%dT%H:%M:%SZ')
def pip_packages_v2(cfg):  # V2: install is a list of shell commands
    out = []
    for cmd in list(cfg.get('install') if cfg.get('install') is not None else []):
        for part in re.split(r'&&|;', str(cmd)):
            w = part.split()
            if w[:2] != ['pip', 'install'] and w[:4] != ['python', '-m', 'pip', 'install']:
                continue
            w = w[w.index('install') + 1:]; i = 0
            while i < len(w):
                x = w[i]
                if x in ('-r', '--requirement') and i + 1 < len(w): out.append(f'-r {w[i + 1]}'); i += 2; continue
                if x in ('-e', '--editable') and i + 1 < len(w): x = w[i + 1]; i += 1
                m = re.match(r'^\.(\[[A-Za-z0-9_,.-]+\])$', x)
                if m: out.append('.' + m.group(1))
                elif not x.startswith(('-', '.', '/')) and '/' not in x: out.append(x.strip('"\''))
                i += 1
    return out
def pip_packages(cfg, src):
    if src == 'v2': return pip_packages_v2(cfg)
    pk = cfg.get('pip_packages')
    items = [pk] if isinstance(pk, str) else list(pk) if pk is not None else []
    out = [w for x in items for w in str(x).split() if w and not w.startswith('-')]
    m = re.search(r'(?:^|\s)(?:-e\s+)?\.(\[[A-Za-z0-9_,.-]+\])', str(cfg.get('install') or ''))
    return out + (['.' + m.group(1)] if m else [])  # '.[extras]' = the workspace with those extras
def convert_one(r):
    iid = re.sub(r'[^A-Za-z0-9_.-]', '_', r.instance_id)
    out = POOL / 'snapshots' / f'{iid}.tgz'
    try:
        with tempfile.TemporaryDirectory() as td:
            ws = Path(td) / 'ws'; ws.mkdir()
            g = lambda *a: subprocess.run(['git', '-C', str(ws), *a], check=True, capture_output=True, text=True, timeout=600)
            g('init', '-q'); g('remote', 'add', 'origin', f'https://github.com/{r.repo}.git')
            g('fetch', '-q', '--depth', '1', 'origin', r.base_commit); g('checkout', '-q', 'FETCH_HEAD')
            with tarfile.open(out, 'w:gz') as tf: tf.add(ws, arcname='.')
        cfg = r.install_config if isinstance(r.install_config, dict) else {}
        return {'instance_id': iid, 'repo': r.repo, 'base_commit': r.base_commit, 'patch': r.patch,
                'test_patch': r.test_patch,
                # v2: the raw PR title + body like the competition's statements, and no hints (the harness would add a Hints section)
                'problem_statement': r.pool_statement if SOURCE == 'pool' else r.pr_description if SOURCE == 'v2' else r.problem_statement,
                'hints_text': '' if SOURCE in ('v2', 'pool') else (r.hints_text or ''),
                'created_at': iso(r.created_at), 'extra_requirements': pip_packages(cfg, r.src_ds),
                'source': {'v1': 'nebius/SWE-rebench filtered', 'v2': 'nebius/SWE-rebench-V2 train'}[r.src_ds] + ' (cc-by-4.0)',
                'source_instance_id': r.instance_id,
                'rebench_python': str(cfg.get('python') or cfg.get('base_image_name')), 'rebench_install': str(cfg.get('install'))[:200]}
    except Exception as e:
        print('CONVERT FAILED', r.instance_id, str(e)[:300]); return None
with ThreadPoolExecutor(8) as ex: rows = [x for x in ex.map(convert_one, sel.itertuples()) if x]
(POOL / 'tasks.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in rows))
print('converted', len(rows), 'of', len(sel))'''

envs = "\n".join([
    "Path('/kaggle/working/calibrate.py').write_text(" + repr(CALIBRATE) + ")",
    "Path('/kaggle/working/scorer_env.py').write_text(" + repr(SCORER_ENV) + ")",
    "sys.path.insert(0, '/kaggle/working')",
    f"os.environ['SCORER_FALLBACK_LATEST'] = '{FALLBACK}'",
    f"os.environ['SCORER_BUILD_REQUIRES'] = '{BUILD_REQ}'",
    "import scorer_env, time",
    "t0 = time.time(); scorer_env.build_base(DATA); print(f'scorer base ready in {time.time() - t0:.0f} s')",
    "t0 = time.time(); status = scorer_env.prepare(POOL)",
    "print(f'deps environments ({time.time() - t0:.0f} s):', status)",
    "failed_envs = sorted(d.parent.name for d in scorer_env.DEPS_CACHE.glob('*/failed.json'))",
    "print('deps envs failed:', len(failed_envs), failed_envs)",
    "fallback_envs = sorted(d.parent.name for d in scorer_env.DEPS_CACHE.glob('*/meta.json') if json.load(open(d)).get('fallback_latest'))",
    "print('deps envs on the newest-versions fallback:', len(fallback_envs), fallback_envs)",
    "M = Path('/kaggle/working/deps-meta'); M.mkdir(exist_ok=True)",
    "for d in scorer_env.DEPS_CACHE.glob('*/*.json'): shutil.copy(d, M / f'{d.parent.name}.{d.name}')",
])

run = r'''OUT = Path('/kaggle/working/cal')
procs = {}
for mode in ['gold', 'empty', 'gold2']:  # gold twice: a task whose gold run flips is flaky, not valid
    log = open(f'/kaggle/working/{mode}.log', 'w')
    procs[mode] = subprocess.Popen([sys.executable, '/kaggle/working/calibrate.py', '--mode', mode.rstrip('2'), '--data', str(POOL),
                                    '--out', str(OUT / mode), '--concurrency', '2', '--skip-canaries'],
                                   stdout=log, stderr=subprocess.STDOUT)
t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(120)
    done = {m: sum(1 for _ in open(OUT / m / 'task_results.jsonl')) if (OUT / m / 'task_results.jsonl').exists() else 0 for m in procs}
    print(f'{(time.time() - t0) / 60:.0f} min', done, flush=True)
print({m: p.returncode for m, p in procs.items()})
for m in procs: print(m, open(f'/kaggle/working/{m}.log').read()[-1500:])'''

summarize = r'''import csv
from collections import Counter
def load(m):
    p = OUT / m / 'task_results.jsonl'
    return {r['instance_id']: r for r in map(json.loads, open(p))} if p.exists() else {}
gold, empty, gold2 = load('gold'), load('empty'), load('gold2')
SLOW_SEC = 120  # gold verification slower than this: the agent's tests would eat its 4-minute budget
tasks = [json.loads(l) for l in open(POOL / 'tasks.jsonl')]
rows = []
for t in tasks:
    g, e, g2 = gold.get(t['instance_id'], {}), empty.get(t['instance_id'], {}), gold2.get(t['instance_id'], {})
    key = scorer_env.deps_key(t['repo'], t['created_at'])
    env_failed, fallback = key in failed_envs, key in fallback_envs
    rows.append({'instance_id': t['instance_id'], 'repo': t['repo'], 'year': t['created_at'][:4],
                 'rebench_python': t['rebench_python'], 'env_failed': env_failed, 'fallback_latest': fallback,
                 'gold_resolved': g.get('resolved'), 'empty_resolved': e.get('resolved'),
                 'gold_exit': g.get('test_exit_code'), 'gold_sec': round(g.get('duration_seconds') or 0, 1),
                 'gold_error': (g.get('error') or '')[:200],
                 'gold2_resolved': g2.get('resolved'), 'gold2_sec': round(g2.get('duration_seconds') or 0, 1),
                 'flaky': bool(g.get('resolved')) != bool(g2.get('resolved')),
                 'slow': max(g.get('duration_seconds') or 0, g2.get('duration_seconds') or 0) > SLOW_SEC,
                 'valid': not env_failed and bool(g.get('resolved')) and bool(g2.get('resolved')) and e.get('resolved') is False
                          and max(g.get('duration_seconds') or 0, g2.get('duration_seconds') or 0) <= SLOW_SEC})
with open('/kaggle/working/pool-validity.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('VALID', sum(r['valid'] for r in rows), '/', len(rows), '| env failed', sum(r['env_failed'] for r in rows),
      '| gold resolved', sum(bool(r['gold_resolved']) for r in rows), '| empty resolved', sum(bool(r['empty_resolved']) for r in rows),
      '| flaky', sum(r['flaky'] for r in rows), '| slow (>', SLOW_SEC, 's)', sum(r['slow'] for r in rows))
for key in ('year', 'rebench_python', 'fallback_latest'):
    print(key, {k: f"{sum(r['valid'] for r in rows if r[key] == k)}/{n}" for k, n in sorted(Counter(r[key] for r in rows).items())})'''

if __name__ == "__main__":  # imported by kaggle/teacher-pilot/build.py for its cells, without writing anything
    cells = ["# Training-pool validity: SWE-rebench -> competition layout, gold/empty in scorer-like sandboxes\n"
             "Built by `kaggle/pool-validity/build.py`. Measures conversion validity only; no training data.",
             install, convert, envs, run, summarize]
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                     **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
    (HERE / "pool-validity.ipynb").write_text(json.dumps(nb, indent=1))
    meta = json.loads((ROOT / "kaggle" / "calibration" / "kernel-metadata.json").read_text())
    meta.update({"id": "ozdogant/pool-validity", "title": "pool validity", "code_file": "pool-validity.ipynb"})
    (HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
    print("wrote", HERE, "N =", N)
