#!/usr/bin/env python3
"""Colab notebook for LoRA v2 on one L4 (lab notebook 2026-11-26): `python kaggle/colab/trainer_build.py --name b-v2
--data-dataset ozdogant/e4b-sft-b-v2 --from kaggle/colab/b-r3c/cells.json`.

Cells: the Colab rollout notebook's input, dependency and upload cells (kaggle/colab/build.py output), then
  write   train_lora.py, convert.py, serving_check.py, agent_eval.py, scorer_env.py, bcore.py and the E019 bundle
  train   resume from this run's last upload if there is one; smoke (random tokens at the longest row's length) with
          --device single, falling back to --device auto; then train_lora.py (epochs, held-out loss per epoch,
          resumable checkpoints), uploading adapters + checkpoint to the private output dataset after every epoch so a
          lost session loses at most one epoch
  gate    the serving gate of kaggle/trainer/build.py (vLLM loads and applies the adapter in the bundle, a ~28k-token
          prompt, the behaviour probe; parity for the last epoch) on the epoch-2 and epoch-3 adapters
  upload  everything (adapters, logs, reports) to the output dataset
Output: private dataset ozdogant/trainer-<name>-out (trainer-run.tgz, report.json)."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--name", required=True)
ap.add_argument("--data-dataset", required=True, help="OWNER/SLUG with convert.py rows; *-val.jsonl = held-out rows")
ap.add_argument("--from", dest="src", type=Path, required=True, help="a Colab rollout notebook's cells.json")
ap.add_argument("--bundle", default="E019-verify-tests")
ap.add_argument("--epochs", type=int, default=3)
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=16)
ap.add_argument("--grad-accum", type=int, default=8)
ap.add_argument("--gate-epochs", default="2,3")
a = ap.parse_args()

c = json.loads(a.src.read_text())
assert len(c) == 7 and c[1].startswith("SOURCES = ") and "WHEELHOUSE_DIR" in c[2], "unexpected cell layout"
DATASET = f"trainer-{a.name}-out"
lines = c[1].split("\n")
cell1 = "\n".join([f"SOURCES = {{'datasets': ['metric/gemma-4-developer-agent-wheelhouse', {a.data_dataset!r}], "
                   "'kernels': [], 'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': False}",
                   f"DATASET = {DATASET!r}", "OUTPUTS = ['trainer-run.tgz', 'report.json']"] + lines[3:])
data_line = re.search(r"^DATA = .*tasks\.jsonl.*$", c[2], re.M)
cell2 = c[2].replace(data_line.group(0), "DATA = None  # training: no tasks or sandboxes needed")

FILES = {n: (ROOT / p).read_text() for n, p in {
    "train_lora.py": "training/sft/train_lora.py", "convert.py": "training/sft/convert.py",
    "serving_check.py": "tools/serving_check.py", "agent_eval.py": "tools/agent_eval.py",
    "scorer_env.py": "tools/scorer_env.py", "bcore.py": "training/b/bcore.py"}.items()}
BUNDLE = ROOT / "experiments" / a.bundle / "bundle"
BUNDLE_FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}
kt = (ROOT / "kaggle/trainer/build.py").read_text()
tools_src = kt[kt.index("TOOLS = [\n"):kt.index("print('files written;")]  # TOOLS, EDIT, conversation()

write = "\n".join([
    "FILES = " + repr(FILES), "BUNDLE_FILES = " + repr(BUNDLE_FILES),
    r'''for n, src in FILES.items(): (W / n).write_text(src)
sys.path.insert(0, str(W))
BUNDLE = W / 'bundle'
for rel, src in BUNDLE_FILES.items():
    (BUNDLE / rel).parent.mkdir(parents=True, exist_ok=True); (BUNDLE / rel).write_text(src)
REPORT = {'run': ''' + repr(a.name) + r'''}
def save_report():
    (W / 'report.json').write_text(json.dumps(REPORT, indent=1, default=str))
import convert, train_lora, serving_check
assert train_lora.TARGET_REGEX == serving_check.TARGET_REGEX
convert.MODEL_DIR = MODEL_PATH''', tools_src.rstrip(),
    "print('files written; bundle', len(BUNDLE_FILES), 'files')"])

train = r'''import glob, hashlib, json, shutil, subprocess, sys, tarfile, threading, time
from pathlib import Path
OUT = W / 'train-run'
ROWDIR = Path(sorted(glob.glob('/content/kaggle/input/**/''' + a.data_dataset.split("/")[-1] + r'''', recursive=True))[0])
DATA_FILES = sorted(str(p) for p in ROWDIR.rglob('*.jsonl') if not p.name.endswith('-val.jsonl'))
VAL_FILES = sorted(str(p) for p in ROWDIR.rglob('*-val.jsonl'))
print('rows', DATA_FILES, '| held-out', VAL_FILES)
assert DATA_FILES and VAL_FILES
user = os.environ.get('KAGGLE_USERNAME') or 'ozdogant'
def upload(note):  # adapters + checkpoint + logs so far -> the private output dataset (a lost session resumes from it)
    up = W / '_upload'; shutil.rmtree(up, ignore_errors=True); up.mkdir()
    with tarfile.open(up / 'trainer-run.tgz', 'w:gz') as tf:
        tf.add(OUT, arcname='train-run')
    save_report(); shutil.copy(W / 'report.json', up / 'report.json')
    (up / 'dataset-metadata.json').write_text(json.dumps({'title': DATASET, 'id': f'{user}/{DATASET}',
                                                          'licenses': [{'name': 'CC-BY-4.0'}]}))
    have = subprocess.run([KG, 'datasets', 'status', f'{user}/{DATASET}'], capture_output=True, text=True).returncode == 0
    cmd = [KG, 'datasets', 'version', '-p', str(up), '-m', note] if have else [KG, 'datasets', 'create', '-p', str(up)]
    r = subprocess.run(cmd, capture_output=True, text=True)
    print(f'upload ({note}):', 'ok' if r.returncode == 0 else (r.stdout + r.stderr)[-600:], flush=True)
# a previous session of this run: continue from the furthest checkpoint (this folder, a folder the input cell moved
# aside when it was re-run, or the last upload)
def ckpt_step(d):
    try:
        return json.loads((d / 'ckpt.json').read_text())['step']
    except Exception:
        return -1
prev = W / '_prev'; shutil.rmtree(prev, ignore_errors=True)
r = subprocess.run([KG, 'datasets', 'download', f'{user}/{DATASET}', '-p', str(prev), '--unzip'], capture_output=True, text=True)
if r.returncode == 0 and (prev / 'trainer-run.tgz').exists():
    with tarfile.open(prev / 'trainer-run.tgz') as tf:
        tf.extractall(prev, filter='data')
cands = [d for d in [OUT, prev / 'train-run'] + sorted(W.parent.glob('working-prev-*/train-run')) if ckpt_step(d) >= 0]
best = max(cands, key=ckpt_step, default=None)
if best is not None and best != OUT:
    shutil.rmtree(OUT, ignore_errors=True); shutil.copytree(best, OUT)
print('resuming at step', ckpt_step(OUT), 'from', best, flush=True) if best is not None else print('starting fresh', flush=True)
if (OUT / 'device.txt').exists():
    shutil.copy(OUT / 'device.txt', W / 'device.txt')
def run(cmd, log_name):
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    with open(W / log_name, 'a') as lf:
        for line in p.stdout:
            print(line, end='', flush=True); lf.write(line)
    return p.wait()
longest = max(json.loads(l)['n_tokens'] for f in DATA_FILES for l in open(f) if l.strip())
DEVICE = None
for dev in ('single', 'auto'):  # smoke at the longest row's length before spending hours
    if (OUT / 'ckpt.pt').exists() and (W / 'device.txt').exists():
        DEVICE = (W / 'device.txt').read_text().strip(); break
    sm = W / f'smoke-{dev}'; shutil.rmtree(sm, ignore_errors=True)
    rc = run([sys.executable, str(W / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(sm), '--device', dev,
              '--smoke-lengths', f'4096,12288,{longest + 64}', '--smoke-steps', '1', '--init', 'random',
              '--check-numerics', '--logit-chunk', '1024'] + (['--gpu-mem-gib', '11'] if dev == 'auto' else []),
             f'smoke-{dev}.log')
    rep = json.loads((sm / 'report.json').read_text()) if (sm / 'report.json').exists() else {}
    ok = rc == 0 and rep.get('smoke') and all(x.get('ok') for x in rep['smoke'])
    REPORT[f'smoke_{dev}'] = {'returncode': rc, 'smoke': rep.get('smoke'), 'numerics': rep.get('numerics')}
    save_report(); print('SMOKE', dev, 'ok' if ok else 'FAILED', json.dumps(rep.get('smoke'), default=str)[:1500], flush=True)
    if ok:
        DEVICE = dev; (W / 'device.txt').write_text(dev); break
assert DEVICE, 'smoke failed on both placements; see the smoke logs above'
OUT.mkdir(exist_ok=True); shutil.copy(W / 'device.txt', OUT / 'device.txt')
cmd = [sys.executable, str(W / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(OUT), '--device', DEVICE,
       '--epochs', ''' + repr(str(a.epochs)) + r''', '--order', 'shuffle', '--lr', ''' + repr(str(a.lr)) + r''',
       '--rank', ''' + repr(str(a.rank)) + r''', '--alpha', ''' + repr(str(a.alpha)) + r''',
       '--grad-accum', ''' + repr(str(a.grad_accum)) + r''', '--save-every', '0', '--ckpt-every', '5', '--resume',
       '--parity-rows', '4', '--logit-chunk', '1024'] + (['--gpu-mem-gib', '11'] if DEVICE == 'auto' else []) + \
      [x for f in DATA_FILES for x in ('--data', f)] + [x for f in VAL_FILES for x in ('--val-data', f)]
done = {p.name for p in OUT.glob('adapter-e*')}
stop = threading.Event()
def watch():  # upload after every new epoch adapter
    while not stop.wait(60):
        now = {p.name for p in OUT.glob('adapter-e*') if (p / 'adapter_model.safetensors').exists()}
        for n in sorted(now - done):
            time.sleep(20); done.add(n); upload(f'{n} done')
threading.Thread(target=watch, daemon=True).start()
t = time.time()
rc = run(cmd, 'train.log')
stop.set()
REPORT['train'] = {'returncode': rc, 'seconds': round(time.time() - t), 'device': DEVICE}
if (OUT / 'report.json').exists():
    REPORT['train']['report'] = json.loads((OUT / 'report.json').read_text())
REPORT['epochs'] = [json.loads(l) for l in open(OUT / 'train_log.jsonl') if '"epoch"' in l]
REPORT['adapter_sha256'] = {p.name: hashlib.sha256((p / 'adapter_model.safetensors').read_bytes()).hexdigest()
                            for p in sorted(OUT.glob('adapter-e*'))}
upload('training finished' if rc == 0 else f'training stopped rc={rc}')
print('EPOCHS', json.dumps(REPORT['epochs']), flush=True)
assert rc == 0, 'training failed: re-run this cell to resume from the last checkpoint' '''

gate = r'''# Serving gate per epoch adapter: vLLM loads and applies it in the bundle; long prompt; behaviour probe; parity
import agent_eval as ae, tarfile
from tokenizers import Tokenizer
import transformers
snap = W / 'snap.tgz'  # a ~28k-token prompt needs Python source: an installed package stands in for a dev snapshot
with tarfile.open(snap, 'w:gz') as tf:
    tf.add(Path(transformers.__file__).parent / 'generation', arcname='generation')
rows = [json.loads(l) for f in DATA_FILES for l in open(f) if l.strip()]
tk0 = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
special = {n: tk0.token_to_id(n) for n in ('<|tool_response>', '<tool_response|>', '<turn|>')}
REPORT['gate'] = {}
last = max(int(p.name.split('-e')[1]) for p in OUT.glob('adapter-e*'))
for e in ''' + repr([int(x) for x in a.gate_epochs.split(",")]) + r''':
    ad = OUT / f'adapter-e{e}'
    if not ad.exists():
        continue
    g = REPORT['gate'][f'e{e}'] = {}
    GB = W / f'bundle-e{e}'
    shutil.rmtree(GB, ignore_errors=True); shutil.copytree(BUNDLE, GB)
    shutil.copytree(ad, GB / 'adapters/main_lora', ignore=shutil.ignore_patterns('training_meta.json'))
    ay = GB / 'agent.yaml'; txt = ay.read_text(); assert txt.count('model: gemma-4-e4b-it-qat-w4a16-ct\n') == 1
    ay.write_text(txt.replace('model: gemma-4-e4b-it-qat-w4a16-ct\n', 'model: gemma-4-e4b-it-qat-w4a16-ct\nadapter: main_lora\n'))
    server, _, _ = ae.vllm_server(GB, MODEL_PATH)
    try:
        t = time.time(); server.start(); g['startup_s'] = round(time.time() - t)
        g.update(serving_check.checks('http://127.0.0.1:8000', 'main_lora', server.log_path, snap,
                                      (BUNDLE / 'prompts/system.md').read_text()))
        base_id = next(m for m in g['served'] if m != 'main_lora')
        try:
            g['behavior'] = serving_check.behavior_probe('http://127.0.0.1:8000', base_id, 'main_lora', rows,
                                                         lambda ids: tk0.decode(ids, skip_special_tokens=False), special)
        except Exception as ex:
            g['behavior'] = {'error': f'{type(ex).__name__}: {ex}'[:600], 'ok': None}
    except Exception as ex:
        g['error'] = f'{type(ex).__name__}: {ex}'[-2000:]
    finally:
        shutil.copy(server.log_path, W / f'vllm-gate-e{e}.log'); server.stop()
    if e == last and (OUT / 'parity_hf.json').exists():  # parity: the trainer's HF loss is for the final weights
        server, _, _ = ae.vllm_server(GB, MODEL_PATH, gpu_memory_utilization=0.70)
        try:
            server.start()
            g['parity'] = serving_check.parity('http://127.0.0.1:8000', 'main_lora', base_id, rows,
                                               json.loads((OUT / 'parity_hf.json').read_text()))
        except Exception as ex:
            g['parity'] = {'error': f'{type(ex).__name__}: {ex}'[:600]}
        finally:
            server.stop()
    g['PASS'] = bool(g.get('PASS') and (g.get('behavior') or {}).get('ok') is not False
                     and not (g.get('parity') or {}).get('gross_mismatch'))
    save_report()
    print(f'GATE e{e}', json.dumps({k: v for k, v in g.items() if k not in ('cmd', 'kv_cache_log')}, default=str)[:3000], flush=True)
for p in W.glob('vllm-gate-e*.log'): shutil.copy(p, OUT / p.name)
upload('gate done')
print('summary:', json.dumps({'epochs': REPORT.get('epochs'), 'gate': {k: v.get('PASS') for k, v in REPORT['gate'].items()}}))'''

cells = [c[0], cell1, cell2, write, train, gate]
for s in cells:
    compile(s, "<cell>", "exec")
out = ROOT / "kaggle/colab" / f"trainer-{a.name}"
out.mkdir(parents=True, exist_ok=True)
(out / "cells.json").write_text(json.dumps(cells))
print(f"wrote {out / 'cells.json'}: {len(cells)} cells, {sum(map(len, cells)) // 1000} kB | output dataset {DATASET}")
