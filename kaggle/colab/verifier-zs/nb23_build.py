#!/usr/bin/env python3
"""Colab cells for Notebooks 2 and 3 of the verifier suite: LoRA verifier training (train_lora.py, answer letter only,
r16, half-epoch adapters) then every adapter scored in vLLM 0.19.1 on the QAT weights (nb23_eval.py).

    .venv/bin/python -I kaggle/colab/verifier-zs/nb23_build.py

Writes kaggle/colab/verifier-zs/nb23-cells.json (-> private dataset ozdogant/b-r2-colab-cells as
nb23-verifier-lora.json): guard, inputs (wheelhouse, ozdogant/verifier-nb23-in, the QAT model), dependencies, and the
run cell. In a runtime that already ran Notebook 1, only the run cell is needed: the short cell in nb23-paste.py
downloads the newest cells and runs the last one (it reuses W, KG and MODEL_PATH from that runtime).
Output: private dataset ozdogant/verifier-<run>-out (verifier-<run>-out.tgz: train/ adapters + log, eval/ calls,
reports, summary.txt; run.log). The trainer's resumable checkpoint (ckpt.pt, optimizer state) is not uploaded.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]

SOURCES = ("SOURCES = {'datasets': ['metric/gemma-4-developer-agent-wheelhouse', 'ozdogant/verifier-nb23-in'], "
           "'kernels': [], 'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': False}")

RUN_CELL = r'''# Notebooks 2 / 3: LoRA verifier, pairwise V2, thinking off, loss on the answer letter only; adapters every half
# epoch, each scored in vLLM 0.19.1 on the QAT weights (four numbers + temperature-0 repeat check)
RUN = globals().get('NB_RUN', 'nb2')  # 'nb2' = E4B winners vs E4B losers | 'nb3' = teacher winners vs the same losers
RESUME = globals().get('NB_RESUME', False)  # True after a dropped session: adapters and scored checkpoints come back
EPOCHS = 2                                  # adapters at 0.5, 1, 1.5, 2 epochs
LR, RANK, ALPHA, GRAD_ACCUM = 1e-4, 16, 16, 8  # LoRA v2's trainer settings
THINK_EVAL = 0                              # scoring with thinking off (the trained format)
import glob, json, os, re, shutil, subprocess, sys, tarfile, threading, time
from pathlib import Path
assert RUN in ('nb2', 'nb3'), RUN
W = Path('/content/kaggle/working'); W.mkdir(parents=True, exist_ok=True)
KG = globals().get('KG') or shutil.which('kaggle') or str(Path(sys.executable).parent / 'kaggle')
if 'MODEL_PATH' not in globals():
    MODEL_PATH = Path(sorted(glob.glob('/content/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct/**/config.json', recursive=True))[0]).parent
USER = os.environ.get('KAGGLE_USERNAME') or 'ozdogant'
_hits = glob.glob('/content/kaggle/input/**/verifier-nb23-in/**/nb23_eval.py', recursive=True)
IN_DIR = Path(sorted(_hits)[0]).parent if _hits else Path('/content/kaggle/input/verifier-nb23-in')
if not _hits:  # a runtime that ran Notebook 1: fetch this notebook's inputs
    _r = subprocess.run([KG, 'datasets', 'download', f'{USER}/verifier-nb23-in', '-p', str(IN_DIR), '--unzip'], capture_output=True, text=True)
    assert _r.returncode == 0, (_r.stdout + _r.stderr)[-1500:]
ROWS = IN_DIR / f'rows-{RUN}.jsonl'
assert ROWS.exists(), sorted(p.name for p in IN_DIR.iterdir())
DS = f'verifier-{RUN}-out'
OUT = W / DS
if RESUME:
    _d = W / f'_resume-{RUN}'
    shutil.rmtree(_d, ignore_errors=True)
    _r = subprocess.run([KG, 'datasets', 'download', f'{USER}/{DS}', '-p', str(_d), '--unzip'], capture_output=True, text=True)
    if _r.returncode == 0 and (_d / f'{DS}.tgz').exists():
        shutil.rmtree(OUT, ignore_errors=True)
        with tarfile.open(_d / f'{DS}.tgz') as tf:
            tf.extractall(W, filter='data')
        print('resuming with', sorted(str(p.relative_to(OUT)) for p in OUT.glob('*/*')), flush=True)
    else:
        print('nothing to resume from: starting fresh', flush=True)
elif OUT.exists():
    OUT.rename(W / f'{DS}-prev-{int(time.time())}')
TRAIN, EVAL = OUT / 'train', OUT / 'eval'
TRAIN.mkdir(parents=True, exist_ok=True); EVAL.mkdir(parents=True, exist_ok=True)
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
_lock = threading.Lock()
def _skip(ti):  # the optimizer checkpoint and the trainer's final copy of the last adapter stay local
    return None if ti.name.endswith('/ckpt.pt') or re.search(r'/train/adapter(/|$)', ti.name) else ti
def upload(note):
    with _lock:
        with tarfile.open(W / f'{DS}.tgz', 'w:gz') as tf:
            tf.add(OUT, arcname=DS, filter=_skip)
        up = W / f'_upload-{RUN}'
        shutil.rmtree(up, ignore_errors=True); up.mkdir()
        shutil.copy(W / f'{DS}.tgz', up / f'{DS}.tgz')
        (up / 'dataset-metadata.json').write_text(json.dumps({'title': DS, 'id': f'{USER}/{DS}', 'licenses': [{'name': 'CC-BY-4.0'}]}))
        for attempt in range(3):
            exists = subprocess.run([KG, 'datasets', 'status', f'{USER}/{DS}'], capture_output=True, text=True).returncode == 0
            cmd = [KG, 'datasets', 'version', '-p', str(up), '-m', note] if exists else [KG, 'datasets', 'create', '-p', str(up)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode == 0:
                print(f'uploaded ({note}) to private dataset {USER}/{DS}', flush=True)
                return True
            print(f'upload attempt {attempt + 1} failed:', (r.stdout + r.stderr)[-400:], flush=True)
            time.sleep(60)
        print(f'UPLOAD FAILED ({note}): the files are in {W}/{DS}.tgz', flush=True)
        return False
NOISE = re.compile(r'^(\(\w+[^)]*\)\s*)?(INFO|DEBUG) \d\d-\d\d ')
def run(cmd, on_line=None):
    print('$', ' '.join(cmd), flush=True)
    with open(OUT / 'run.log', 'a') as log:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in p.stdout:
            log.write(line); log.flush()
            if not NOISE.search(line):
                print(line, end='', flush=True)
            if on_line:
                on_line(line)
        return p.wait()
T0 = time.time()
# ---- 1. training (skipped when a resumed run already finished it)
if not (TRAIN / 'report.json').exists():
    seen = {p.name for p in TRAIN.glob('adapter-e*')}
    stop = threading.Event()
    def watch():  # upload after every new adapter
        while not stop.wait(30):
            for p in sorted(TRAIN.glob('adapter-e*')):
                if p.name not in seen and (p / 'training_meta.json').exists():
                    seen.add(p.name); upload(f'{p.name} saved')
    th = threading.Thread(target=watch, daemon=True); th.start()
    for dev in ('single', 'auto'):  # one L4: per-layer embeddings on the CPU; fallback: accelerate's CPU offload
        rc = run([sys.executable, str(IN_DIR / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(TRAIN),
                  '--device', dev, '--data', str(ROWS), '--epochs', str(EPOCHS), '--order', 'shuffle', '--lr', str(LR),
                  '--rank', str(RANK), '--alpha', str(ALPHA), '--grad-accum', str(GRAD_ACCUM), '--half-epochs',
                  '--save-every', '0', '--ckpt-every', '5', '--resume', '--logit-chunk', '1024']
                 + (['--gpu-mem-gib', '11'] if dev == 'auto' else []))
        if rc == 0:
            break
        print(f'TRAINING with --device {dev} stopped (rc {rc}); the next placement resumes from the last checkpoint', flush=True)
    stop.set(); th.join()
    assert rc == 0, 'training failed on both placements: see the log above'
    upload('training finished')
_log = [json.loads(l) for l in open(TRAIN / 'train_log.jsonl') if l.strip()]
_steps = [r for r in _log if 'loss' in r]
print(f'TRAINING done ({(time.time() - T0) / 60:.0f} min so far): {len(_steps)} steps; checkpoints',
      [r for r in _log if 'epoch' in r], flush=True)
for k in range(0, len(_steps), max(1, len(_steps) // 8)):
    w = _steps[k:k + max(1, len(_steps) // 8)]
    print(f'   steps {w[0]["step"]}-{w[-1]["step"]}: mean loss {sum(r["loss"] for r in w) / len(w):.4f}, '
          f'grad norm {sum(r["grad_norm"] for r in w) / len(w):.3f}, {sum(r["s"] for r in w) / len(w):.1f} s/step', flush=True)
# ---- 2. every adapter scored in vLLM on the QAT weights (resumes per checkpoint)
_ths = []
def on_line(line):
    if line.startswith('CHECKPOINT '):
        t = threading.Thread(target=upload, args=('scored ' + line.split()[1].strip(),)); t.start(); _ths.append(t)
rc = run([sys.executable, str(IN_DIR / 'nb23_eval.py'), '--bench', str(IN_DIR / 'bench.jsonl'), '--model', str(MODEL_PATH),
          '--adapters', str(TRAIN), '--out', str(EVAL), '--baseline0', str(IN_DIR / 'baseline-v2-think0.jsonl'),
          '--think', str(THINK_EVAL), '--resume'], on_line)
for t in _ths:
    t.join()
print(f'{RUN} rc {rc} | {(time.time() - T0) / 60:.0f} min', flush=True)
upload('final' if rc == 0 else f'scoring stopped (rc {rc})')
if rc != 0:
    print(f'{RUN} scoring FAILED: run.log is in the upload; set NB_RESUME = True and run again to continue', flush=True)'''

PASTE = '''NB_RUN = 'nb2'      # 'nb2' = E4B winners vs E4B losers | 'nb3' = teacher winners vs the same E4B losers
NB_RESUME = False   # True only after a dropped session (continues from the output dataset)
import json, subprocess
_r = subprocess.run([KG, 'datasets', 'download', 'ozdogant/b-r2-colab-cells', '-p', '/content/cells', '--unzip', '--force'],
                    capture_output=True, text=True)
assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]
get_ipython().run_cell(json.load(open('/content/cells/nb23-verifier-lora.json'))[-1])
'''


def main() -> int:
    c = json.loads((ROOT / "kaggle/colab/b-rethink/cells.json").read_text())
    assert len(c) == 6 and c[1].startswith("SOURCES = ") and "def _fetch" in c[1] and "WHEELHOUSE_DIR" in c[2]
    assert "MODEL_PATH = Path(" in c[2] and "KG = shutil.which('kaggle')" in c[1]
    lines = c[1].split("\n")
    assert lines[0].startswith("SOURCES = ") and lines[1].startswith("DATASET = ") and lines[2].startswith("OUTPUTS = ")
    cell1 = "\n".join([SOURCES, "DATASET = 'verifier-nb2-out'", "OUTPUTS = ['verifier-nb2-out.tgz']"] + lines[3:])
    cells = [c[0], cell1, c[2], RUN_CELL]
    for s in cells + [PASTE]:
        compile(s, "<cell>", "exec")
    (HERE / "nb23-cells.json").write_text(json.dumps(cells))
    (HERE / "nb23-paste.py").write_text(PASTE)
    print(f"wrote {HERE / 'nb23-cells.json'} ({len(cells)} cells) and {HERE / 'nb23-paste.py'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
