#!/usr/bin/env python3
"""Colab cell: does serving with --enable-lora slow down the BASE model's requests? (user 2026-12-01)

    .venv/bin/python -I kaggle/colab/verifier-zs/lora_speed_build.py

Two vLLM 0.19.1 servers on the exact QAT E4B, each started the way our evals start the scorer's server
(tools/agent_eval.vllm_server: the Getting Started VllmServer for a bundle):
  A  the E031 bundle as submitted (no adapter -> no --enable-lora)
  B  the same bundle with the Notebook 2 adapter (adapter-e0.5, rank 16) in adapters/main_lora (-> --enable-lora
     --max-lora-rank 16 --lora-modules main_lora=...); requests name the BASE model.
Load: rounds of CONCURRENCY requests sent together, each a distinct 2,000-token prompt (Python source text) with 512
generated tokens forced (ignore_eos, temperature 0), 1 warm-up round then ROUNDS measured rounds; the same prompts on
both servers. Reported: per-round wall time and generated tokens/s (all requests), per-request tokens/s, the
slowdown of B against A, and its projection onto E031's estimated p99 of 11.0 h (model calls are 94.0% of E030's
measured task time: 7.57 of 8.05 h over 75 tasks).
Writes kaggle/colab/verifier-zs/lora-speed-cells.json (-> ozdogant/b-r2-colab-cells as lora-speed-check.json; one
cell, for a runtime that already has W, KG, MODEL_PATH and vLLM). Output: private dataset ozdogant/lora-speed-out.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BUNDLE = ROOT / "experiments/E031-step4-freeze/bundle"

CELL = r'''# LoRA serving overhead on BASE-model requests: server A (E031 as submitted) vs server B (same + --enable-lora, rank 16,
# Notebook 2 adapter loaded); same prompts, base model named in every request
CONCURRENCY, ROUNDS, PROMPT_TOKENS, OUT_TOKENS = 4, 5, 2000, 512
P99_H, MODEL_SHARE = 11.0, 0.940  # E031 estimate; share of E030 task time spent in model calls (measured)
import glob, json, os, shutil, statistics, subprocess, sys, tarfile, threading, time, urllib.request, importlib.util
from pathlib import Path
W = Path('/content/kaggle/working')
KG = globals().get('KG') or shutil.which('kaggle')
if 'MODEL_PATH' not in globals():
    MODEL_PATH = Path(sorted(glob.glob('/content/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct/**/config.json', recursive=True))[0]).parent
USER = os.environ.get('KAGGLE_USERNAME') or 'ozdogant'
SP = W / 'lora-speed'
shutil.rmtree(SP, ignore_errors=True); SP.mkdir(parents=True)
(SP / 'agent_eval.py').write_text(AGENT_EVAL)
sys.path.insert(0, str(SP))
import agent_eval as ae
# the Notebook 2 adapter: from this runtime, else from its output dataset
ad = W / 'verifier-nb2-out/train/adapter-e0.5'
if not (ad / 'adapter_model.safetensors').exists():
    d = W / '_nb2dl'; shutil.rmtree(d, ignore_errors=True)
    r = subprocess.run([KG, 'datasets', 'download', f'{USER}/verifier-nb2-out', '-p', str(d), '--unzip'], capture_output=True, text=True)
    assert r.returncode == 0, (r.stdout + r.stderr)[-1000:]
    with tarfile.open(d / 'verifier-nb2-out.tgz') as tf:
        tf.extractall(d, filter='data')
    ad = d / 'verifier-nb2-out/train/adapter-e0.5'
assert json.loads((ad / 'adapter_config.json').read_text())['r'] == 16
def bundle(path, with_adapter):
    for rel, src in BUNDLE_FILES.items():
        (path / rel).parent.mkdir(parents=True, exist_ok=True); (path / rel).write_text(src)
    if with_adapter:
        # an adapter in adapters/ is enough for VllmServer to add --enable-lora --max-lora-rank 16 --lora-modules main_lora=...
        # (no agent routes to it: every request in this check names the base model)
        shutil.copytree(ad, path / 'adapters/main_lora', ignore=shutil.ignore_patterns('training_meta.json'))
    return path
# prompts: distinct 2,000-token windows of Python source (no shared prefix between requests)
from tokenizers import Tokenizer
tk = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
srcdir = Path(importlib.util.find_spec('transformers').submodule_search_locations[0])
text = '\n'.join(p.read_text(errors='replace') for p in sorted(srcdir.rglob('*.py'))[:400])
ids = tk.encode(text, add_special_tokens=False).ids
need = CONCURRENCY * (ROUNDS + 1)
assert len(ids) >= need * PROMPT_TOKENS, len(ids)
PROMPTS = [[2] + ids[k * PROMPT_TOKENS:(k + 1) * PROMPT_TOKENS - 1] for k in range(need)]
def post(url, body, timeout=900):
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
def one_round(model, prompts):
    res = [None] * len(prompts)
    def go(k):
        t = time.time()
        out = post('http://127.0.0.1:8000/v1/completions', {'model': model, 'prompt': prompts[k], 'max_tokens': OUT_TOKENS,
                                                            'temperature': 0.0, 'ignore_eos': True})
        res[k] = {'s': time.time() - t, 'out': out['usage']['completion_tokens'], 'in': out['usage']['prompt_tokens']}
    t0 = time.time()
    ths = [threading.Thread(target=go, args=(k,)) for k in range(len(prompts))]
    [t.start() for t in ths]; [t.join() for t in ths]
    wall = time.time() - t0
    return {'wall_s': round(wall, 2), 'gen_tokens': sum(r['out'] for r in res), 'tok_s': round(sum(r['out'] for r in res) / wall, 1),
            'per_request_tok_s': [round(r['out'] / r['s'], 1) for r in res], 'prompt_tokens': [r['in'] for r in res]}
REPORT = {'config': {'concurrency': CONCURRENCY, 'rounds': ROUNDS, 'prompt_tokens': PROMPT_TOKENS, 'out_tokens': OUT_TOKENS}}
for name, with_adapter in (('A_no_lora', False), ('B_enable_lora', True)):
    b = bundle(SP / f'bundle-{name}', with_adapter)
    server, model, adapters = ae.vllm_server(b, MODEL_PATH)
    rep = REPORT[name] = {}
    try:
        t = time.time(); server.start(); rep['startup_s'] = round(time.time() - t)
        served = [m['id'] for m in json.loads(urllib.request.urlopen('http://127.0.0.1:8000/v1/models', timeout=30).read())['data']]
        base_id = next(m for m in served if m != 'main_lora')
        rep.update(served=served, base_request_model=base_id)
        lg = Path(server.log_path).read_text(errors='replace') if Path(server.log_path).exists() else ''
        rep['log_enable_lora'] = "'enable_lora': True" in lg or 'enable_lora=True' in lg
        assert ('main_lora' in served) == with_adapter, served
        one_round(base_id, PROMPTS[:CONCURRENCY])  # warm-up
        rep['rounds'] = [one_round(base_id, PROMPTS[CONCURRENCY * (k + 1):CONCURRENCY * (k + 2)]) for k in range(ROUNDS)]
        assert all(r['gen_tokens'] == CONCURRENCY * OUT_TOKENS for r in rep['rounds']), 'generation stopped early'
        rep['median_tok_s'] = statistics.median(r['tok_s'] for r in rep['rounds'])
        rep['median_wall_s'] = statistics.median(r['wall_s'] for r in rep['rounds'])
        rep['median_per_request_tok_s'] = statistics.median(x for r in rep['rounds'] for x in r['per_request_tok_s'])
        print(name, json.dumps({k: rep[k] for k in ('startup_s', 'base_request_model', 'median_tok_s', 'median_wall_s', 'median_per_request_tok_s')}), flush=True)
        print('   rounds tok/s', [r['tok_s'] for r in rep['rounds']], flush=True)
    finally:
        shutil.copy(server.log_path, SP / f'vllm-{name}.log')
        server.stop(); print('cleanup', ae.kill_vllm(server), flush=True)
a, b = REPORT['A_no_lora']['median_tok_s'], REPORT['B_enable_lora']['median_tok_s']
slow = (a - b) / a
REPORT['slowdown'] = {'tok_s_A': a, 'tok_s_B': b, 'slowdown_pct': round(100 * slow, 2),
                      'wall_ratio_B_over_A': round(REPORT['B_enable_lora']['median_wall_s'] / REPORT['A_no_lora']['median_wall_s'], 4),
                      'p99_projection_h': round(P99_H * (1 + MODEL_SHARE * max(slow, 0) / max(1e-9, 1 - max(slow, 0))), 2)}
print('RESULT', json.dumps(REPORT['slowdown']), flush=True)
(SP / 'report.json').write_text(json.dumps(REPORT, indent=1))
up = W / '_upload-lora-speed'; shutil.rmtree(up, ignore_errors=True); up.mkdir()
for p in SP.glob('*'):
    if p.is_file() and p.name != 'agent_eval.py':
        shutil.copy(p, up / p.name)
(up / 'dataset-metadata.json').write_text(json.dumps({'title': 'lora-speed-out', 'id': f'{USER}/lora-speed-out', 'licenses': [{'name': 'CC-BY-4.0'}]}))
have = subprocess.run([KG, 'datasets', 'status', f'{USER}/lora-speed-out'], capture_output=True, text=True).returncode == 0
r = subprocess.run([KG, 'datasets', 'version', '-p', str(up), '-m', 'speed check'] if have else [KG, 'datasets', 'create', '-p', str(up)], capture_output=True, text=True)
print('upload:', 'ok' if r.returncode == 0 else (r.stdout + r.stderr)[-500:], flush=True)'''


def main() -> int:
    files = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts}
    cell = "\n".join(["AGENT_EVAL = " + repr((ROOT / "tools/agent_eval.py").read_text()),
                      "BUNDLE_FILES = " + repr(files), CELL])
    compile(cell, "<cell>", "exec")
    (HERE / "lora-speed-cells.json").write_text(json.dumps([cell]))
    print(f"wrote {HERE / 'lora-speed-cells.json'} ({len(cell) // 1000} kB, bundle {len(files)} files)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
