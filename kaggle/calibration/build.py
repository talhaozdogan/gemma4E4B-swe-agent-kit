"""Build the gold/empty calibration notebook (CPU). Embeds tools/calibrate.py verbatim.

v2 (Oct 27): internet on, only to pip-install TEST_DEPS (--no-deps, pinned). v1 showed 34 fastapi tasks failing
gold only on these test-only modules, which neither the Kaggle image nor the competition wheels provide.
Every eval notebook must install the same TEST_DEPS so its environment matches the calibration."""
import json
from pathlib import Path

HERE = Path(__file__).parent
TEST_DEPS = ["inline-snapshot==0.36.1", "dirty-equals==0.11", "executing==2.3.0"]
CALIBRATE = (HERE.parent.parent / "tools" / "calibrate.py").read_text()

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
# Subprocess sandbox venvs inherit host site-packages; add the build backends the scorer image pre-installs
# (docker/Dockerfile.sandbox) from the competition wheels so `pip install -e /workspace` can build.
backends = [str(w) for w in (DATA / 'wheels').glob('*.whl')
            if w.name.split('-')[0].lower() in {'hatchling', 'pdm_backend', 'poetry_core', 'flit_core', 'editables', 'wheel'}]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', *backends], check=False)
# Test-only modules the fastapi test suite imports (see build.py docstring).
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', *TEST_DEPS], check=True)
Path('/kaggle/working/pip-freeze.txt').write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
print('python', sys.version.split()[0])'''

write_tool = "Path('/kaggle/working/calibrate.py').write_text(" + repr(CALIBRATE) + ")\nprint('calibrate.py written')"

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
         f"TEST_DEPS = {TEST_DEPS!r}\n" + install, write_tool, run, summarize]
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
