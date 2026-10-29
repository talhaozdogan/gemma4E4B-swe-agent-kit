"""Build the E001 baseline notebook (Kaggle 4xL4, offline; scorer_env comes prebuilt from kaggle/scorer-env-pack,
since this competition refuses internet on L4 sessions). One session, in order,
stopping at the first failed step:
  1. Serving check: untrained rank-16 LoRA on the text model's attention + MLP, served by the competition vLLM with
     the scorer's LoRA flags (tools/serving_check.py).
  2. Stock E4B (E001 bundle) on dev (31), one task at a time, patches and traces kept (tools/agent_eval.py).
  3. The same on eval (87), scores only: no patches or traces leave the session.
Run 2 (Oct 29) skips step 1, which passed in run 1 (eval/results/E001-stock-e4b-run1-invalid/serving); run 1's
steps 2-3 were void (sandbox git bug). Set STEP1 = True to include it again.
Embeds tools/scorer_env.py, tools/agent_eval.py, tools/serving_check.py, the E001 bundle (zip sha checked against
the submitted one) and eval/dev.txt, eval/eval.txt verbatim."""
import json
from pathlib import Path

HERE = Path(__file__).parent
STEP1 = False
ROOT = HERE.parent.parent
BUNDLE = ROOT / "experiments" / "E001-stock-e4b" / "bundle"
EXPECTED = "ea6450c6b2658fb70b32d3e977fdddf0cd90fdc2ea4237c81b419b2ccfc01d8e"
TOOLS = {n: (ROOT / "tools" / n).read_text() for n in ("scorer_env.py", "agent_eval.py", "serving_check.py")}
SPLITS = {n: (ROOT / "eval" / n).read_text() for n in ("dev.txt", "eval.txt")}
BUNDLE_FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*")) if p.is_file()}

setup = r'''import glob, hashlib, importlib, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
T0 = time.time()
DEADLINE = T0 + 11 * 3600 + 20 * 60  # no new task starts after 11 h 20 min (Kaggle stops sessions at 12 h)
W = Path('/kaggle/working')
gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout
print(gpus)
assert gpus.count('L4') == 4, 'need 4x L4 (the scorer machine); wrong accelerator, stopping before any work'

# Environment of the official Getting Started notebook
for k, v in {'TRANSFORMERS_NO_TF': '1', 'TRANSFORMERS_NO_FLAX': '1', 'TRANSFORMERS_OFFLINE': '1',
             'VLLM_NO_USAGE_STATS': '1', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
             'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1', 'NCCL_DEBUG': 'WARN', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
             'LITELLM_TELEMETRY': 'False', 'LITELLM_LOG': 'WARNING', 'OPENAI_API_KEY': 'EMPTY', 'LOCAL_API_KEY': 'EMPTY',
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OTEL_SDK_DISABLED': 'true',
             'OTEL_PYTHON_DISABLED': 'true'}.items():
    os.environ.setdefault(k, v)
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
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
(W / 'pip-freeze.txt').write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
DATA = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl', recursive=True))[0]).parent
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct/*/config.json', recursive=True))[0]).parent
print('data', DATA, '| model', MODEL_PATH, '| wheels', len(wheels), f'| setup {time.time() - T0:.0f} s')'''

write = "\n".join([
    "TOOLS = " + repr(TOOLS),
    "SPLITS = " + repr(SPLITS),
    "BUNDLE_FILES = " + repr(BUNDLE_FILES),
    f"EXPECTED_SHA = {EXPECTED!r}",
    r'''for n, src in TOOLS.items(): (W / n).write_text(src)
for n, src in SPLITS.items(): (W / n).write_text(src)
BUNDLE = W / 'bundle-E001'
for rel, src in BUNDLE_FILES.items():
    (BUNDLE / rel).parent.mkdir(parents=True, exist_ok=True); (BUNDLE / rel).write_text(src)
buf = io.BytesIO()
with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as zf:
    for path in sorted(BUNDLE.rglob('*')):
        if path.is_file():
            info = zipfile.ZipInfo(path.relative_to(BUNDLE).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
            info.external_attr = 0o644 << 16
            zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_STORED)
sha = hashlib.sha256(buf.getvalue()).hexdigest()
assert sha == EXPECTED_SHA, f'bundle sha {sha} != submitted E001 {EXPECTED_SHA}'
print('E001 bundle sha matches the submitted zip', sha[:12])
sys.path.insert(0, str(W))
ids = sorted({l.strip() for n in SPLITS for l in (W / n).read_text().splitlines() if l.strip() and not l.startswith('#')})
# scorer_env base + deps envs come prebuilt from the scorer-env-pack kernel (GPU sessions have no internet here)
import tarfile, scorer_env
pack = Path(sorted(glob.glob('/kaggle/input/**/scorer-env.tar.gz', recursive=True))[0])
pack_info = json.loads((pack.parent / 'pack.json').read_text())
assert pack_info['scorer_env_sha'] == scorer_env.run_env()['scorer_env_sha'], 'pack built from a different scorer_env.py'
t = time.time()
with tarfile.open(pack) as tf:
    tf.extractall('/', filter='fully_trusted')
status = scorer_env.prepare(DATA, ids)  # offline: every repo-month env must already exist
assert all(v == 'ok' for v in status.values()) and (scorer_env.BASE / '.ready').exists(), status
print(f'scorer_env pack {pack_info["built"]} extracted in {time.time() - t:.0f} s:', len(status), 'deps envs ok,',
      'sandbox python', pack_info['sandbox_python'])''',
])

step1 = r'''# STEP 1: serving check
import agent_eval as ae, serving_check as sc
from swegemma.models import load_tasks
from swegemma.deduplication import resolve_task_snapshot_paths
OUT1 = W / 'serving'; OUT1.mkdir(exist_ok=True)
PROBE = W / 'bundle-probe'
shutil.rmtree(PROBE, ignore_errors=True); shutil.copytree(BUNDLE, PROBE)
report = {'adapter': sc.make_probe_adapter(MODEL_PATH, PROBE / 'adapters' / 'probe_lora')}
print(json.dumps(report['adapter'], indent=1))
server = None
for variant in ('regex', 'list'):
    if variant == 'list':  # same weights; target_modules as the usual list of leaf names
        cfg = json.loads((PROBE / 'adapters/probe_lora/adapter_config.json').read_text())
        cfg['target_modules'] = sorted(report['adapter']['by_proj'])
        (PROBE / 'adapters/probe_lora/adapter_config.json').write_text(json.dumps(cfg, indent=2))
    s, _, _ = ae.vllm_server(PROBE, MODEL_PATH)
    report[f'cmd_{variant}'] = s.build_cmd()
    t = time.time()
    try:
        s.start(); server = s; report['startup_s'] = round(time.time() - t); report['target_modules_form'] = variant
        break
    except Exception as e:
        report[f'start_error_{variant}'] = f'{type(e).__name__}: {e}'[-4000:]
    finally:
        shutil.copy(s.log_path, OUT1 / f'vllm-probe-{variant}.log')
if server is not None:
    task = next(t for t in load_tasks(DATA / 'tasks.jsonl') if t.instance_id == 'rich_3061')
    snap = resolve_task_snapshot_paths(DATA / 'snapshots', task.instance_id, task.repo)[0]
    try:
        report.update(sc.checks('http://127.0.0.1:8000', 'probe_lora', server.log_path, snap,
                                (BUNDLE / 'prompts/system.md').read_text()))
    except Exception as e:
        report['checks_error'] = f'{type(e).__name__}: {e}'[-2000:]
    shutil.copy(server.log_path, OUT1 / 'vllm-probe.log')
    server.stop(); time.sleep(20)
report.setdefault('PASS', False)
(OUT1 / 'serving_check.json').write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({k: v for k, v in report.items() if k not in ('adapter',)}, indent=1, default=str)[:6000])
print(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv'], capture_output=True, text=True).stdout)
assert report['PASS'], 'STEP 1 FAILED (serving check); stopping before the baseline runs'
print(f'STEP 1 PASSED at {(time.time() - T0) / 60:.0f} min')'''

serve = r'''# Baseline server: the E001 bundle as the scorer would serve it (no adapters, so no LoRA flags)
import agent_eval as ae
server, startup_s, cmd = ae.serve(BUNDLE, MODEL_PATH)
from importlib.metadata import version
SERVER_INFO = W / 'server_info.json'
SERVER_INFO.write_text(json.dumps({'vllm_cmd': cmd, 'startup_s': round(startup_s), 'vllm_version': version('vllm'),
                                   'log': server.log_path}, indent=1))
print(SERVER_INFO.read_text())

def run_split(split, ids_file, keep_text):
    out = W / 'E001-stock-e4b' / f'{split}-s0'
    log = W / f'run-{split}.log'
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(BUNDLE), '--data', str(DATA),
            '--model-path', str(MODEL_PATH), '--ids', str(W / ids_file), '--split', split, '--out', str(out),
            '--deadline', str(DEADLINE), '--server-info', str(SERVER_INFO)] + (['--keep-text'] if keep_text else [])
    p = subprocess.Popen(argv, stdout=open(log, 'w'), stderr=subprocess.STDOUT, cwd=str(W),
                         env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    t = time.time()
    while p.poll() is None:
        time.sleep(300)
        tr = [json.loads(l) for l in open(out / 'task_results.jsonl')] if (out / 'task_results.jsonl').exists() else []
        errs = {}
        for r in tr:  # aggregate only: no task ids in the log
            e = (r.get('error') or 'none').split(':')[0][:40]
            errs[e] = errs.get(e, 0) + 1
        print(f'HEALTH {split}: {len(tr)} done, resolved {sum(bool(r.get("resolved")) for r in tr)}, '
              f'patch>0 {sum(1 for r in tr if (r.get("agent_patch_size") or 0) > 0)}, '
              f'llm {sum(r.get("total_llm_calls") or 0 for r in tr)}, endings {errs}, '
              f'{(time.time() - t) / 60:.0f} min, session {(time.time() - T0) / 3600:.2f} h', flush=True)
        for l in open(log).read().splitlines()[-200:]:
            if 'FATAL' in l or 'Traceback' in l or 'check_git' in l: print('LOG', l[:300], flush=True)
    print(open(log).read()[-2500:])
    assert p.returncode == 0, f'{split} run exited {p.returncode}'
    rows = [json.loads(l) for l in open(out / 'results.jsonl')]
    ran = [r for r in rows if not r.get('skipped')]
    print(f'{split}: resolved {sum(r["resolved"] for r in rows)}/{len(rows)}, ran {len(ran)}, '
          f'mean {sum(r["duration_min"] for r in ran) / max(1, len(ran)):.2f} min/task')
    print(json.load(open(out / 'drops.json'))['totals'])
    return out, rows, ran'''

step2 = r'''# STEP 2: stock E4B on dev (31 tasks)
out_dev, rows, ran = run_split('dev', 'dev.txt', keep_text=True)
no_llm = sum(1 for r in ran if not r.get('llm_calls'))
assert ran and no_llm <= len(ran) // 2, f'STEP 2 FAILED: {no_llm}/{len(ran)} dev tasks made no LLM call (serving or harness broken)'
from collections import Counter
print('ended_by', Counter(r['ended_by'] for r in ran))
print(f'STEP 2 DONE at {(time.time() - T0) / 60:.0f} min')'''

step3 = r'''# STEP 3: stock E4B on eval (87 tasks), scores only
out_eval, rows, ran = run_split('eval', 'eval.txt', keep_text=False)
print(f'STEP 3 DONE at {(time.time() - T0) / 60:.0f} min')'''

finish = r'''shutil.copy(server.log_path, W / 'vllm-baseline.log')
server.stop()
for d in [W / 'bundle-probe' / 'adapters']:
    shutil.rmtree(d, ignore_errors=True)  # 50+ MB of random weights, not needed after step 1
print(f'session {(time.time() - T0) / 3600:.2f} h')'''

cells = ["# E001 stock E4B baseline: serving check, dev, eval\nBuilt by `kaggle/e001-baseline/build.py`; see the repo.",
         setup, write, *([step1] if STEP1 else []), serve, step2, step3, finish]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "e001-baseline.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/e001-stock-e4b-baseline", "title": "E001 stock E4B baseline",
    "code_file": "e001-baseline.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"],
    "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": ["ozdogant/scorer-env-pack"],
    "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaL4",
}, indent=2))
print("wrote", HERE)
