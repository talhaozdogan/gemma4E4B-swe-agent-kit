#!/usr/bin/env python3
"""Colab cells for Notebook 1 of the verifier suite (nb1_ablations.py), built like colab_build.py from the b-rethink
cells (guard, Kaggle inputs, wheelhouse install with vLLM 0.19.1, the exact QAT weights), with one run cell that
uploads a checkpoint to the output dataset after each experiment (a dropped Colab session loses at most one).

    .venv/bin/python -I kaggle/colab/verifier-zs/nb1_build.py
    .venv/bin/python -I kaggle/colab/runner.py nb1-zeroshot-ablations     (the runner notebook, opened in Colab)

Writes kaggle/colab/verifier-zs/nb1-cells.json (-> private dataset ozdogant/b-r2-colab-cells as
nb1-zeroshot-ablations.json) and data/verifier/nb1-in-upload/ (-> private dataset ozdogant/verifier-nb1-in: bench.jsonl,
baseline-v2-think1024.jsonl, verifier_zs.py, vmetrics.py, nb1_ablations.py). Output: private dataset
ozdogant/verifier-nb1-out (verifier-nb1-out.tgz: calls-*.jsonl, report-*.json, choice-1c.json, summary.txt, run.log)."""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UP = ROOT / "data/verifier/nb1-in-upload"

SOURCES = ("SOURCES = {'datasets': ['metric/gemma-4-developer-agent-wheelhouse', 'ozdogant/verifier-nb1-in'], "
           "'kernels': [], 'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': False}")

RUN_CELL = r'''# Notebook 1: 1A pairwise V2 thinking 2,560 | 1B listwise V2 thinking 2,560 | 1C the stronger format + checklist
import glob, json, re, shutil, subprocess, sys, tarfile, threading, time
from pathlib import Path
THINK = 2560
FORMAT_1C = 'auto'  # 'auto' = the rule fixed in nb1_ablations.py; 'pair' or 'list' to force it
RESUME = False      # True after a dropped session: continue from the last checkpoint in the output dataset
IN_DIR = Path(sorted(glob.glob('/content/kaggle/input/**/verifier-nb1-in/**/nb1_ablations.py', recursive=True) or
                     glob.glob('/content/kaggle/input/**/nb1_ablations.py', recursive=True))[0]).parent
OUT = W / 'verifier-nb1-out'
OUT.mkdir(parents=True, exist_ok=True)
USER = os.environ.get('KAGGLE_USERNAME') or 'ozdogant'
if RESUME:
    _d = W / '_resume'
    shutil.rmtree(_d, ignore_errors=True)
    _r = subprocess.run([KG, 'datasets', 'download', f'{USER}/{DATASET}', '-p', str(_d), '--unzip'], capture_output=True, text=True)
    if _r.returncode == 0 and (_d / 'verifier-nb1-out.tgz').exists():
        with tarfile.open(_d / 'verifier-nb1-out.tgz') as tf:
            tf.extractall(W, filter='data')
        print('resuming with', sorted(p.name for p in OUT.iterdir()), flush=True)
    else:
        print('nothing to resume from: starting fresh', flush=True)
_lock = threading.Lock()
def upload(note):
    with _lock:
        with tarfile.open(W / 'verifier-nb1-out.tgz', 'w:gz') as tf:
            tf.add(OUT, arcname='verifier-nb1-out')
        up = W / '_upload'
        shutil.rmtree(up, ignore_errors=True)
        up.mkdir()
        shutil.copy(W / 'verifier-nb1-out.tgz', up / 'verifier-nb1-out.tgz')
        (up / 'dataset-metadata.json').write_text(json.dumps({'title': DATASET, 'id': f'{USER}/{DATASET}',
                                                              'licenses': [{'name': 'CC-BY-4.0'}]}))
        for attempt in range(3):
            exists = subprocess.run([KG, 'datasets', 'status', f'{USER}/{DATASET}'], capture_output=True, text=True).returncode == 0
            cmd = [KG, 'datasets', 'version', '-p', str(up), '-m', note] if exists else [KG, 'datasets', 'create', '-p', str(up)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                print(f'uploaded ({note}) to private dataset {USER}/{DATASET}', flush=True)
                return True
            print(f'upload attempt {attempt + 1} failed:', (r.stdout + r.stderr)[-400:], flush=True)
            time.sleep(60)
        print(f'UPLOAD FAILED ({note}): the files are in {W}/verifier-nb1-out.tgz', flush=True)
        return False
cmd = [sys.executable, str(IN_DIR / 'nb1_ablations.py'), '--bench', str(IN_DIR / 'bench.jsonl'),
       '--baseline', str(IN_DIR / 'baseline-v2-think1024.jsonl'), '--model', str(MODEL_PATH), '--think', str(THINK),
       '--format-1c', FORMAT_1C, '--out', str(OUT)] + (['--resume'] if RESUME else [])
print('$', ' '.join(cmd), flush=True)
t = time.time()
NOISE = re.compile(r'^(\(\w+[^)]*\)\s*)?(INFO|DEBUG) \d\d-\d\d ')
threads = []
with open(OUT / 'run.log', 'a') as log:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(IN_DIR))
    for line in p.stdout:
        log.write(line)
        log.flush()
        if not NOISE.search(line):
            print(line, end='', flush=True)
        if line.startswith('CHECKPOINT '):
            th = threading.Thread(target=upload, args=('checkpoint ' + line.split()[1].strip(),))
            th.start()
            threads.append(th)
    rc = p.wait()
for th in threads:
    th.join()
print(f'nb1 rc {rc} | {time.time() - t:.0f} s', flush=True)
upload('final' if rc == 0 else f'stopped (rc {rc})')
if rc != 0:
    print('Notebook 1 FAILED: run.log is in the uploaded verifier-nb1-out.tgz; set RESUME = True to continue', flush=True)'''


def main() -> int:
    c = json.loads((ROOT / "kaggle/colab/b-rethink/cells.json").read_text())
    assert len(c) == 6 and c[1].startswith("SOURCES = ") and "def _fetch" in c[1] and "WHEELHOUSE_DIR" in c[2]
    assert "MODEL_PATH = Path(" in c[2] and "KG = shutil.which('kaggle')" in c[1]
    lines = c[1].split("\n")
    assert lines[0].startswith("SOURCES = ") and lines[1].startswith("DATASET = ") and lines[2].startswith("OUTPUTS = ")
    cell1 = "\n".join([SOURCES, "DATASET = 'verifier-nb1-out'", "OUTPUTS = ['verifier-nb1-out.tgz']"] + lines[3:])
    cells = [c[0], cell1, c[2], RUN_CELL]
    for s in cells:
        compile(s, "<cell>", "exec")
    (HERE / "nb1-cells.json").write_text(json.dumps(cells))
    if UP.exists():
        shutil.rmtree(UP)
    UP.mkdir(parents=True)
    shutil.copy(ROOT / "data/verifier/zs-bench/bench.jsonl", UP / "bench.jsonl")
    shutil.copy(ROOT / "data/verifier/zs-out-1/pairs-v2-think1024.jsonl", UP / "baseline-v2-think1024.jsonl")
    for f in ("verifier_zs.py", "vmetrics.py", "nb1_ablations.py"):
        shutil.copy(HERE / f, UP / f)
    (UP / "dataset-metadata.json").write_text(json.dumps({"title": "verifier-nb1-in", "id": "ozdogant/verifier-nb1-in",
                                                         "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
    print(f"wrote {HERE / 'nb1-cells.json'} ({len(cells)} cells) and {UP}: {sorted(p.name for p in UP.iterdir())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
