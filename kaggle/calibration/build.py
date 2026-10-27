"""Build the gold/empty calibration notebook (CPU, internet on). Embeds tools/calibrate.py and
tools/scorer_env.py verbatim.

Sandboxes are scorer-like (tools/scorer_env.py): a Python 3.13 base with the Dockerfile's packages, per-task
venvs set up through swegemma's own Docker path; each task's dependencies are its repo's declared and test
requirements resolved from PyPI as of the task's month (built once per repo-month before the runs). Internet is
needed for the base and the deps environments. History: v1 Kaggle image as is, v2 + test modules, v3 per-task
overlays (removed), v4 scorer_env with the public wheels, v5 scorer_env with as-of-date dependencies, v6 cutoff
= month's latest task date, source-built compiled packages exempted."""
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
CALIBRATE = (ROOT / "tools" / "calibrate.py").read_text()
SCORER_ENV = (ROOT / "tools" / "scorer_env.py").read_text()

install = r'''import glob, os, shutil, subprocess, sys, importlib
from pathlib import Path
# Same offline install as the official Getting Started notebook.
WHEELHOUSE_DIR = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse', recursive=True))[0])
for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
    try: os.unlink(pth)
    except OSError: pass
tmp_whl = Path('/tmp/wheelhouse'); tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower(): continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp_whl / name).exists(): os.symlink(w, tmp_whl / name)
wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
print(f'Installing {len(wheels)} wheels from {WHEELHOUSE_DIR}')
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
DATA = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl', recursive=True))[0]).parent
print('data:', DATA, 'cpus:', os.cpu_count())
Path('/kaggle/working/pip-freeze.txt').write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
print('python', sys.version.split()[0])'''

write_tool = "\n".join([
    "Path('/kaggle/working/calibrate.py').write_text(" + repr(CALIBRATE) + ")",
    "Path('/kaggle/working/scorer_env.py').write_text(" + repr(SCORER_ENV) + ")",
    "sys.path.insert(0, '/kaggle/working')",
    "import scorer_env",
    "import time; t0 = time.time(); scorer_env.build_base(DATA)",
    "print(f'scorer base ready in {time.time() - t0:.0f} s')",
    "t0 = time.time(); status = scorer_env.prepare(DATA)",
    "print(f'deps environments ({time.time() - t0:.0f} s):', status)",
    "for d in sorted(scorer_env.DEPS_CACHE.glob('*/failed.json')): print('FAILED', d.parent.name, d.read_text()[-1500:])",
    "print(scorer_env.run_env())",
    "print(open(scorer_env.BASE / 'pip-freeze.txt').read())",
])

run = r'''import time
OUT = Path('/kaggle/working/cal')
procs = {}
for mode in ['gold', 'empty']:
    log = open(f'/kaggle/working/{mode}.log', 'w')
    procs[mode] = subprocess.Popen([sys.executable, '/kaggle/working/calibrate.py', '--mode', mode, '--data', str(DATA),
                                    '--out', str(OUT / mode), '--concurrency', '2'], stdout=log, stderr=subprocess.STDOUT)
t0 = time.time()
while any(p.poll() is None for p in procs.values()):
    time.sleep(300)
    done = {m: sum(1 for _ in open(OUT / m / 'task_results.jsonl')) if (OUT / m / 'task_results.jsonl').exists() else 0 for m in procs}
    print(f'{(time.time() - t0) / 60:.0f} min', done, flush=True)
print({m: p.returncode for m, p in procs.items()})
for m in procs: print(m, open(f'/kaggle/working/{m}.log').read()[-1500:])'''

summarize = r'''import csv, json
def load(m):
    p = OUT / m / 'task_results.jsonl'
    return {r['instance_id']: r for r in map(json.loads, open(p))} if p.exists() else {}
gold, empty = load('gold'), load('empty')
tasks = [json.loads(l) for l in open(DATA / 'tasks.jsonl')]
rows = []
for t in tasks:
    g, e = gold.get(t['instance_id'], {}), empty.get(t['instance_id'], {})
    valid = bool(g.get('resolved')) and e.get('resolved') is False
    rows.append({'instance_id': t['instance_id'], 'repo': t['repo'],
                 'gold_resolved': g.get('resolved'), 'empty_resolved': e.get('resolved'),
                 'gold_exit': g.get('test_exit_code'), 'empty_exit': e.get('test_exit_code'),
                 'gold_sec': round(g.get('duration_seconds') or 0, 1), 'empty_sec': round(e.get('duration_seconds') or 0, 1),
                 'gold_error': (g.get('error') or '')[:200], 'empty_error': (e.get('error') or '')[:200], 'valid': valid})
with open('/kaggle/working/calibration.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
from collections import Counter
print('valid', sum(r['valid'] for r in rows), '/', len(rows))
print('gold resolved', sum(bool(r['gold_resolved']) for r in rows), '| empty resolved', sum(bool(r['empty_resolved']) for r in rows))
print('valid by repo', Counter(r['repo'] for r in rows if r['valid']), 'of', Counter(r['repo'] for r in rows))
for r in rows:
    if not r['valid']: print('INVALID', r['instance_id'], r['gold_resolved'], r['empty_resolved'], r['gold_error'][:100])'''

cells = ["# Gold / empty calibration (official Evaluator, Phase 2 unchanged)\nSee `tools/calibrate.py` in the repo.",
         install, write_tool, run, summarize]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "calibration.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/gemma4-gold-empty-calibration", "title": "gemma4 gold empty calibration",
    "code_file": "calibration.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"],
    "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [], "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}, indent=2))
print("wrote", HERE)
