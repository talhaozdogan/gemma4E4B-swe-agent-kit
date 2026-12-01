#!/usr/bin/env python3
"""Colab cells for Notebook 4 (user 2026-12-01): the Notebook 2 recipe (rank-16 LoRA, pairwise V2 thinking off, loss on
the answer letter only) trained on Nebius OpenHands same-issue pairs (nb4_rows.py), adapters at 0.25 / 0.5 / 1 epoch,
an optional phase 2 (0.5 epoch on the 262 Notebook 2 rows, starting from the last phase-1 adapter), then every adapter
scored in vLLM 0.19.1 on the QAT weights (nb23_eval.py: four numbers, temperature-0 repeat check).

    .venv/bin/python -I kaggle/colab/verifier-zs/nb4_build.py

Writes kaggle/colab/verifier-zs/nb4-cells.json (-> ozdogant/b-r2-colab-cells as nb4-lora-nebius.json: guard, inputs,
dependencies, run cell; a runtime that ran Notebooks 1-2 needs only the run cell, see nb4-paste.py) and stages
data/verifier/nb4-in-upload/ (-> ozdogant/verifier-nb4-in). Output: ozdogant/verifier-nb4-out (verifier-nb4-out.tgz).
"""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
UP = ROOT / "data/verifier/nb4-in-upload"

SOURCES = ("SOURCES = {'datasets': ['metric/gemma-4-developer-agent-wheelhouse', 'ozdogant/verifier-nb4-in'], "
           "'kernels': [], 'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': False}")

RUN_CELL = r'''# Notebook 4: rank-16 LoRA verifier on Nebius OpenHands same-issue pairs (pairwise V2, thinking off, answer letter
# only), adapters at 0.25 / 0.5 / 1 epoch, optional phase 2 on the Notebook 2 rows; every adapter scored in vLLM 0.19.1
N_PAIRS = int(globals().get('NB4_PAIRS', 240))        # the first N pairs of the ranked file (2 rows each)
MAX_ROW_TOKENS = int(globals().get('NB4_MAX_ROW_TOKENS', 16000))  # e.g. 8000: only pairs whose two rows fit (eval range)
PHASE2 = bool(globals().get('NB4_PHASE2', False))      # + 0.5 epoch on the 262 Notebook 2 rows from the last adapter
RESUME = bool(globals().get('NB4_RESUME', False))      # True after a dropped session
EPOCHS, SAVE_FRACTIONS = 1, '0.25,0.5'
MAX_TRAIN_HOURS = float(globals().get('NB4_MAX_TRAIN_HOURS', 3.2))  # phase 1 stops after the step that passes this
LR, RANK, ALPHA, GRAD_ACCUM = 1e-4, 16, 16, 8          # Notebook 2's settings
import glob, gzip, json, math, os, re, shutil, subprocess, sys, tarfile, threading, time
from pathlib import Path
W = Path('/content/kaggle/working'); W.mkdir(parents=True, exist_ok=True)
KG = globals().get('KG') or shutil.which('kaggle') or str(Path(sys.executable).parent / 'kaggle')
if 'MODEL_PATH' not in globals():
    MODEL_PATH = Path(sorted(glob.glob('/content/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct/**/config.json', recursive=True))[0]).parent
USER = os.environ.get('KAGGLE_USERNAME') or 'ozdogant'
_hits = glob.glob('/content/kaggle/input/**/verifier-nb4-in/**/rows-nb4.jsonl*', recursive=True)
IN_DIR = Path(sorted(_hits)[0]).parent if _hits else Path('/content/kaggle/input/verifier-nb4-in')
if not _hits:
    _r = subprocess.run([KG, 'datasets', 'download', f'{USER}/verifier-nb4-in', '-p', str(IN_DIR), '--unzip'], capture_output=True, text=True)
    assert _r.returncode == 0, (_r.stdout + _r.stderr)[-1500:]
DS = 'verifier-nb4-out'
OUT = W / DS
if RESUME:
    _d = W / '_resume-nb4'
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
TRAIN, TRAIN2, EVAL = OUT / 'train', OUT / 'phase2', OUT / 'eval'
for d in (TRAIN, EVAL):
    d.mkdir(parents=True, exist_ok=True)
# the first N_PAIRS pairs in rank order (rows come A then B per pair) whose two rows are both <= MAX_ROW_TOKENS
ROWS = W / f'nb4-rows-{N_PAIRS}-{MAX_ROW_TOKENS}.jsonl'
_pairs, _cur = [], []
ROWS_SRC = next(IN_DIR / x for x in ('rows-nb4.jsonl.gz', 'rows-nb4.jsonl') if (IN_DIR / x).exists())  # Kaggle unpacks .gz
with (gzip.open if ROWS_SRC.suffix == '.gz' else open)(ROWS_SRC, 'rt') as fi:
    for line in fi:
        _cur.append(line)
        if len(_cur) == 2:
            if all(json.loads(x)['n_tokens'] <= MAX_ROW_TOKENS for x in _cur):
                _pairs.append(_cur)
            _cur = []
            if len(_pairs) == N_PAIRS:
                break
assert len(_pairs) == N_PAIRS, f'only {len(_pairs)} pairs with both rows <= {MAX_ROW_TOKENS} tokens'
with open(ROWS, 'w') as fo:
    for pr in _pairs:
        fo.writelines(pr)
n = 2 * N_PAIRS
_lens = [json.loads(l)['n_tokens'] for l in open(ROWS)]
_tok = sum(_lens)
def _row_s(t):  # s per row on one L4: the trainer smoke's length curve, scaled to Notebook 2's measured 2,304 s
    pts = [(0, 0.0), (4096, 6.7), (8192, 16.7), (16384, 46.0)]
    for (x0, y0), (x1, y1) in zip(pts, pts[1:]):
        if t <= x1:
            return 0.889 * (y0 + (y1 - y0) * (t - x0) / (x1 - x0))
    return 0.889 * 46.0 * t / 16384
_est = EPOCHS * sum(map(_row_s, _lens)) / 3600
print(f'Notebook 4: {N_PAIRS} pairs = {n} rows, {_tok:,} tokens (median row {sorted(_lens)[len(_lens) // 2]}); estimate {_est:.1f} h '
      f'training, limit {MAX_TRAIN_HOURS} h; phase 2 {PHASE2}', flush=True)
if _est > MAX_TRAIN_HOURS:
    print(f'NOTE: the estimate is above the limit: training stops near {MAX_TRAIN_HOURS / _est:.2f} epoch', flush=True)
(OUT / 'config.json').write_text(json.dumps({'n_pairs': N_PAIRS, 'max_row_tokens': MAX_ROW_TOKENS, 'rows': n, 'tokens': _tok,
                                             'estimate_h': round(_est, 2), 'epochs': EPOCHS, 'save_fractions': SAVE_FRACTIONS,
                                             'max_train_hours': MAX_TRAIN_HOURS, 'phase2': PHASE2, 'lr': LR, 'rank': RANK, 'alpha': ALPHA,
                                             'grad_accum': GRAD_ACCUM}, indent=1))
print(subprocess.run(['nvidia-smi', '--query-gpu=name,memory.used,memory.total', '--format=csv'], capture_output=True, text=True).stdout, flush=True)
_lock = threading.Lock()
def _skip(ti):  # optimizer checkpoints and the trainer's final copies stay local
    return None if ti.name.endswith('/ckpt.pt') or re.search(r'/(train|phase2)/adapter(/|$)', ti.name) else ti
def upload(note):
    with _lock:
        with tarfile.open(W / f'{DS}.tgz', 'w:gz') as tf:
            tf.add(OUT, arcname=DS, filter=_skip)
        up = W / '_upload-nb4'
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
def train(out, data, extra, label):
    """train_lora.py with an upload after every new adapter; --device single, falling back to accelerate's offload."""
    if (out / 'report.json').exists():
        print(f'{label}: already trained (resume)', flush=True)
        return
    out.mkdir(parents=True, exist_ok=True)
    seen = {p.name for p in out.glob('adapter-e*')}
    stop = threading.Event()
    def watch():
        while not stop.wait(30):
            for p in sorted(out.glob('adapter-e*')):
                if p.name not in seen and (p / 'training_meta.json').exists():
                    seen.add(p.name); upload(f'{label} {p.name} saved')
    th = threading.Thread(target=watch, daemon=True); th.start()
    for dev in ('single', 'auto'):
        rc = run([sys.executable, str(IN_DIR / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(out), '--device', dev,
                  '--data', str(data), '--order', 'shuffle', '--lr', str(LR), '--rank', str(RANK), '--alpha', str(ALPHA),
                  '--grad-accum', str(GRAD_ACCUM), '--save-every', '0', '--ckpt-every', '5', '--resume', '--logit-chunk', '1024']
                 + extra + (['--gpu-mem-gib', '11'] if dev == 'auto' else []))
        if rc == 0:
            break
        print(f'TRAINING ({label}) with --device {dev} stopped (rc {rc}); the next placement resumes from the last checkpoint', flush=True)
    stop.set(); th.join()
    assert rc == 0, f'{label} training failed on both placements: see the log above'
    upload(f'{label} finished')
    _log = [json.loads(l) for l in open(out / 'train_log.jsonl') if l.strip()]
    _steps = [r for r in _log if 'loss' in r]
    print(f'TRAINING {label} done: {len(_steps)} steps; checkpoints', [r for r in _log if 'epoch' in r], flush=True)
    for k in range(0, len(_steps), max(1, len(_steps) // 8)):
        w = _steps[k:k + max(1, len(_steps) // 8)]
        print(f'   steps {w[0]["step"]}-{w[-1]["step"]}: mean loss {sum(r["loss"] for r in w) / len(w):.4f}, '
              f'grad norm {sum(r["grad_norm"] for r in w) / len(w):.3f}, {sum(r["s"] for r in w) / len(w):.1f} s/step', flush=True)
T0 = time.time()
# ---- 1. phase 1: Nebius pairs
train(TRAIN, ROWS, ['--epochs', str(EPOCHS), '--save-fractions', SAVE_FRACTIONS,
                    '--deadline', str(T0 + MAX_TRAIN_HOURS * 3600)], 'phase 1')
# ---- 2. optional phase 2: 0.5 epoch on the 262 Notebook 2 rows, from the last phase-1 adapter
if PHASE2:
    last = max(TRAIN.glob('adapter-e*'), key=lambda p: float(p.name[len('adapter-e'):]))
    nb2 = IN_DIR / 'rows-nb2.jsonl'
    half = math.ceil(math.ceil(sum(1 for _ in open(nb2)) / GRAD_ACCUM) / 2)
    print(f'phase 2 from {last.name}: {half} steps (0.5 epoch of {nb2.name})', flush=True)
    train(TRAIN2, nb2, ['--epochs', '1', '--save-fractions', '0.5', '--max-steps', str(half), '--init-from', str(last)], 'phase 2')
# ---- 3. every adapter scored in vLLM on the QAT weights (resumes per checkpoint)
_ths = []
def on_line(line):
    if line.startswith('CHECKPOINT '):
        t = threading.Thread(target=upload, args=('scored ' + line.split()[1].strip(),)); t.start(); _ths.append(t)
rc = run([sys.executable, str(IN_DIR / 'nb23_eval.py'), '--bench', str(IN_DIR / 'bench.jsonl'), '--model', str(MODEL_PATH),
          '--adapters', str(TRAIN)] + (['--adapters', str(TRAIN2)] if PHASE2 else []) +
         ['--out', str(EVAL), '--baseline0', str(IN_DIR / 'baseline-v2-think0.jsonl'), '--think', '0', '--resume'], on_line)
for t in _ths:
    t.join()
print(f'nb4 rc {rc} | {(time.time() - T0) / 3600:.2f} h', flush=True)
upload('final' if rc == 0 else f'scoring stopped (rc {rc})')
if rc != 0:
    print('nb4 scoring FAILED: run.log is in the upload; set NB4_RESUME = True and run again to continue', flush=True)'''

PASTE = '''NB4_PAIRS = 240             # first N ranked Nebius pairs (2 rows each); ~3.0 h of training (it prints the estimate)
NB4_MAX_ROW_TOKENS = 16000  # 8000 = only pairs whose two prompts are <= 8,000 tokens (the benchmark's range); ~490 fit 3 h
NB4_PHASE2 = False          # True: + 0.5 epoch on the 262 Notebook 2 rows, from the last phase-1 adapter
NB4_MAX_TRAIN_HOURS = 3.2   # phase 1 stops after the step that passes this
NB4_RESUME = False          # True only after a dropped session
import json, subprocess
_r = subprocess.run([KG, 'datasets', 'download', 'ozdogant/b-r2-colab-cells', '-p', '/content/cells', '--unzip', '--force'],
                    capture_output=True, text=True)
assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]
get_ipython().run_cell(json.load(open('/content/cells/nb4-lora-nebius.json'))[-1])
'''


def main() -> int:
    c = json.loads((ROOT / "kaggle/colab/b-rethink/cells.json").read_text())
    assert len(c) == 6 and c[1].startswith("SOURCES = ") and "WHEELHOUSE_DIR" in c[2] and "MODEL_PATH = Path(" in c[2]
    lines = c[1].split("\n")
    assert lines[0].startswith("SOURCES = ") and lines[1].startswith("DATASET = ") and lines[2].startswith("OUTPUTS = ")
    cell1 = "\n".join([SOURCES, "DATASET = 'verifier-nb4-out'", "OUTPUTS = ['verifier-nb4-out.tgz']"] + lines[3:])
    cells = [c[0], cell1, c[2], RUN_CELL]
    for s in cells + [PASTE]:
        compile(s, "<cell>", "exec")
    (HERE / "nb4-cells.json").write_text(json.dumps(cells))
    (HERE / "nb4-paste.py").write_text(PASTE)
    UP.mkdir(parents=True, exist_ok=True)
    for src, dst in ((ROOT / "data/verifier/zs-bench/bench.jsonl", "bench.jsonl"),
                     (ROOT / "data/verifier/zs-out-1/pairs-v2-think0.jsonl", "baseline-v2-think0.jsonl"),
                     (ROOT / "data/verifier/nb23-in-upload/rows-nb2.jsonl", "rows-nb2.jsonl"),
                     (ROOT / "training/sft/train_lora.py", "train_lora.py")):
        shutil.copy(src, UP / dst)
    for f in ("nb23_eval.py", "verifier_zs.py", "vmetrics.py"):
        shutil.copy(HERE / f, UP / f)
    (UP / "dataset-metadata.json").write_text(json.dumps({"title": "verifier-nb4-in", "id": "ozdogant/verifier-nb4-in",
                                                         "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
    print(f"wrote {HERE / 'nb4-cells.json'} and {HERE / 'nb4-paste.py'}; staged {UP}: {sorted(p.name for p in UP.iterdir())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
