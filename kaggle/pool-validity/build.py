"""Build the training-pool validity notebook (CPU, internet on, no GPU quota):
`python kaggle/pool-validity/build.py [N] [MIN_YEAR] [SEED] [FALLBACK]` (defaults 50 2016 0 0).

Samples N tasks (one per repo, created in MIN_YEAR or later) from SWE-rebench's filtered split with the training/PLAN.md
section 6 filters (our 4 dev/eval repos excluded; gold patch 1-2 files and <= 60 changed lines; test_patch present),
converts them to the competition layout (tasks.jsonl + snapshots/<id>.tgz from a depth-1 fetch of base_commit),
builds scorer-like environments with tools/scorer_env.py (Python 3.13, deps as of the task date; DEFAULT_RECIPE plus
SWE-rebench's pip_packages as extra_requirements; FALLBACK=1 retries a failed install with the newest versions), and runs tools/calibrate.py gold and empty. Valid = gold resolves
and empty does not. Output: pool-validity.csv, the converted tasks.jsonl, deps meta, logs. Nothing here is training
data; it measures whether the conversion works before any teacher spend."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
N, MIN_YEAR, SEED, FALLBACK = [int(x) for x in (sys.argv[1:] + ["50", "2016", "0", "0"][len(sys.argv) - 1:])]
CALIBRATE = (ROOT / "tools" / "calibrate.py").read_text()
SCORER_ENV = (ROOT / "tools" / "scorer_env.py").read_text()
CAL = (ROOT / "kaggle" / "calibration" / "build.py").read_text()
install = CAL.split("install = r'''", 1)[1].split("'''", 1)[0]

convert = f"N, MIN_YEAR, SEED = {N}, {MIN_YEAR}, {SEED}\n" + r'''import json, random, re, tarfile, tempfile, time, urllib.request
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
PARQUET = Path('/tmp/rebench-filtered.parquet')
urllib.request.urlretrieve('https://huggingface.co/api/datasets/nebius/SWE-rebench/parquet/default/filtered/0.parquet', PARQUET)
df = pd.read_parquet(PARQUET)
EXCL = {'tiangolo/fastapi', 'fastapi/fastapi', 'Textualize/rich', 'psf/requests', 'encode/httpx'}
def pstats(p):
    files = re.findall(r'^\+\+\+ b/(\S+)', p, re.M)
    return len(files), sum(1 for l in p.splitlines() if l[:1] in '+-' and not l.startswith(('+++', '---')))
st = df.patch.map(pstats)
keep = (~df.repo.isin(EXCL) & st.map(lambda x: 1 <= x[0] <= 2 and x[1] <= 60) & (df.test_patch.str.len() > 0)
        & (pd.to_datetime(df.created_at).dt.year >= MIN_YEAR))
sel = df[keep].sample(frac=1, random_state=SEED).drop_duplicates('repo').head(N)
print('selectable', int(keep.sum()), 'sampled', len(sel))
POOL = Path('/kaggle/working/pool'); (POOL / 'snapshots').mkdir(parents=True, exist_ok=True)
if not (POOL / 'wheels').exists(): os.symlink(DATA / 'wheels', POOL / 'wheels')
def iso(v):
    t = pd.Timestamp(v)
    return (t.tz_convert(None) if t.tzinfo else t).strftime('%Y-%m-%dT%H:%M:%SZ')
def pip_packages(cfg):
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
                'test_patch': r.test_patch, 'problem_statement': r.problem_statement, 'hints_text': r.hints_text or '',
                'created_at': iso(r.created_at), 'extra_requirements': pip_packages(cfg),
                'source': 'nebius/SWE-rebench filtered (cc-by-4.0)', 'source_instance_id': r.instance_id,
                'rebench_python': str(cfg.get('python')), 'rebench_install': str(cfg.get('install'))[:200]}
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
for mode in ['gold', 'empty']:
    log = open(f'/kaggle/working/{mode}.log', 'w')
    procs[mode] = subprocess.Popen([sys.executable, '/kaggle/working/calibrate.py', '--mode', mode, '--data', str(POOL),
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
gold, empty = load('gold'), load('empty')
tasks = [json.loads(l) for l in open(POOL / 'tasks.jsonl')]
rows = []
for t in tasks:
    g, e = gold.get(t['instance_id'], {}), empty.get(t['instance_id'], {})
    key = scorer_env.deps_key(t['repo'], t['created_at'])
    env_failed, fallback = key in failed_envs, key in fallback_envs
    rows.append({'instance_id': t['instance_id'], 'repo': t['repo'], 'year': t['created_at'][:4],
                 'rebench_python': t['rebench_python'], 'env_failed': env_failed, 'fallback_latest': fallback,
                 'gold_resolved': g.get('resolved'), 'empty_resolved': e.get('resolved'),
                 'gold_exit': g.get('test_exit_code'), 'gold_sec': round(g.get('duration_seconds') or 0, 1),
                 'gold_error': (g.get('error') or '')[:200],
                 'valid': bool(g.get('resolved')) and e.get('resolved') is False})
with open('/kaggle/working/pool-validity.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print('VALID', sum(r['valid'] for r in rows), '/', len(rows), '| env failed', sum(r['env_failed'] for r in rows),
      '| gold resolved', sum(bool(r['gold_resolved']) for r in rows), '| empty resolved', sum(bool(r['empty_resolved']) for r in rows))
for key in ('year', 'rebench_python', 'fallback_latest'):
    print(key, {k: f"{sum(r['valid'] for r in rows if r[key] == k)}/{n}" for k, n in sorted(Counter(r[key] for r in rows).items())})'''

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
