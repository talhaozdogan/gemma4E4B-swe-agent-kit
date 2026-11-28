"""Build an A/B session notebook: `python kaggle/ab-run/build.py ARM [ARM ...] [--concurrency N] [--time-scale X] [--hours H]
[--splits dev,eval] [--name NAME]`. Each ARM is an experiment id with experiments/<id>/bundle.

Kaggle 4xL4, offline, scorer_env from the scorer-env-pack kernel, Getting Started serving config. For each split,
each arm runs in turn (dev keeps traces, eval keeps scores only); arms share the vLLM server when their serving
commands match. Concurrency 1 reproduces the scorer (E001 baseline settings; timings valid for /budget-check).
Concurrency > 1 is for screening only: put the parent in the same session as a control arm. agent_eval disables
the /workspace link at every concurrency (at > 1 it sent file tools into other sandboxes; at 1 it broke every
read_file); skill scripts must find the repo via $PWD.
--hours stops starting new tasks after H hours so the session ends cleanly and its output is saved (quota).
Writes kaggle/ab-run/<name>/ (notebook + kernel-metadata.json, kernel ozdogant/<name lowercased>).
LoRA arms: experiments/<id>/adapter-source.json = {"adapter": "main_lora", "kernel": "ozdogant/trainer-<name>",
"path": "train-run/adapter", "sha256": "<adapter_model.safetensors sha256>"}; the bundle's text files are embedded as
usual (adapters/ is skipped), the trainer kernel is attached via kernel_sources and the notebook copies the adapter
from its output into bundle-<id>/adapters/<adapter>/ after checking the sha256 (binary files cannot be embedded)."""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("arms", nargs="+")
ap.add_argument("--concurrency", type=int, default=1)
ap.add_argument("--time-scale", type=float, default=1.0, help="concurrency > 1: scale every arm's max_time_minutes")
ap.add_argument("--hours", type=float, default=11 + 20 / 60)
ap.add_argument("--splits", default="dev,eval")
ap.add_argument("--name")
A = ap.parse_args()
NAME = A.name or A.arms[0]
ROOT = Path(__file__).resolve().parent.parent.parent
HERE = ROOT / "kaggle" / "ab-run" / NAME
HERE.mkdir(parents=True, exist_ok=True)
STEP1 = False
for arm in A.arms:
    assert (ROOT / "experiments" / arm / "bundle").is_dir(), arm
import subprocess  # noqa: E402
# scorer_env.py must be the version the scorer-env-pack kernel was built from (the notebook asserts its git blob sha);
# later edits (training-pool flags, unknown-repo recipes) leave the competition repos unchanged but change the sha.
PACK_SCORER_ENV_REF = "dd1d160"
TOOLS = {n: (ROOT / "tools" / n).read_text() for n in ("agent_eval.py", "serving_check.py")}
TOOLS["scorer_env.py"] = subprocess.run(["git", "show", f"{PACK_SCORER_ENV_REF}:tools/scorer_env.py"], cwd=ROOT,
                                        capture_output=True, text=True, check=True).stdout
SPLITS = {n: (ROOT / "eval" / n).read_text() for n in ("dev.txt", "eval.txt")}
ARMS = {arm: {str(p.relative_to(ROOT / "experiments" / arm / "bundle")): p.read_text()
               for p in sorted((ROOT / "experiments" / arm / "bundle").rglob("*"))
               if p.is_file() and "adapters" not in p.relative_to(ROOT / "experiments" / arm / "bundle").parts
               and "__pycache__" not in p.parts} for arm in A.arms}
# Bundles whose skills keep their own wall-clock gates (E023's alt_state.py reads ALT_TIME_SCALE, 1.0 as shipped):
# at a time scale they get the same scale as the harness cap, in this notebook's copy only (the env is set too).
_ALT = 'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "1.0"))'
for arm, files in ARMS.items():
    for rel in [r for r in files if r.endswith("scripts/alt_state.py")]:
        assert files[rel].count(_ALT) == 1, (arm, rel)
        if A.time_scale != 1.0:
            files[rel] = files[rel].replace(_ALT, f'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "{A.time_scale}"))')
            print(f"{arm}: {rel} TIME_SCALE default -> {A.time_scale}")
ADAPTERS = {arm: json.loads((ROOT / "experiments" / arm / "adapter-source.json").read_text())
            for arm in A.arms if (ROOT / "experiments" / arm / "adapter-source.json").exists()}
for arm, src in ADAPTERS.items():
    assert {"adapter", "kernel", "path", "sha256"} <= set(src), src
    assert f"adapter: {src['adapter']}" in ARMS[arm]["agent.yaml"], f"{arm}: agent.yaml does not declare the adapter"

setup = f"HOURS = {A.hours!r}\nCONCURRENCY = {A.concurrency!r}\nTIME_SCALE = {A.time_scale!r}\nSPLIT_ORDER = {A.splits.split(',')!r}\n" + r'''import glob, hashlib, importlib, io, json, os, shutil, subprocess, sys, time, zipfile
from pathlib import Path
T0 = time.time()
DEADLINE = T0 + HOURS * 3600  # no new task starts after this (Kaggle stops sessions at 12 h; quota may stop sooner)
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
    "ARMS = " + repr(ARMS),
    "ADAPTERS = " + repr(ADAPTERS),
    r'''for n, src in TOOLS.items(): (W / n).write_text(src)
for n, src in SPLITS.items(): (W / n).write_text(src)
BUNDLES = {}
for arm, files in ARMS.items():
    b = BUNDLES[arm] = W / f'bundle-{arm}'
    for rel, src in files.items():
        (b / rel).parent.mkdir(parents=True, exist_ok=True); (b / rel).write_text(src)
    if arm in ADAPTERS:  # the trainer kernel's output, attached via kernel_sources
        src = ADAPTERS[arm]
        hits = [Path(f).parent for f in glob.glob(f"/kaggle/input/**/{src['path']}/adapter_model.safetensors", recursive=True)
                if hashlib.sha256(Path(f).read_bytes()).hexdigest() == src['sha256']]
        assert hits, f"{arm}: adapter {src['path']} with sha256 {src['sha256'][:12]} not found in /kaggle/input"
        dst = b / 'adapters' / src['adapter']; dst.mkdir(parents=True, exist_ok=True)
        for n in ('adapter_config.json', 'adapter_model.safetensors'): shutil.copy(hits[0] / n, dst / n)
        print(arm, 'adapter', src['adapter'], 'from', hits[0], src['sha256'][:12])
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as zf:
        for path in sorted(b.rglob('*')):
            if path.is_file():
                info = zipfile.ZipInfo(path.relative_to(b).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_STORED)
    sha = hashlib.sha256(buf.getvalue()).hexdigest()
    (W / f'bundle_sha256-{arm}.txt').write_text(sha)
    print(arm, 'bundle sha256', sha)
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

serve = r'''# Server: shared across arms whose serving command matches (LoRA flags come from each bundle's adapters/)
import agent_eval as ae
from importlib.metadata import version
server, server_cmd = None, None

def ensure_server(arm):
    global server, server_cmd, server_info
    cmd = ae.vllm_server(BUNDLES[arm], MODEL_PATH)[0].build_cmd()
    if server is not None and cmd == server_cmd:
        # every arm needs its own server_info file (agent_eval --server-info), also when it reuses the server
        (W / f'server_info-{arm}.json').write_text(json.dumps({**server_info, 'reused': True}, indent=1))
        return
    if server is not None:
        shutil.copy(server.log_path, W / f'vllm-before-{arm}.log'); server.stop(); time.sleep(20)
    server, startup_s, server_cmd = ae.serve(BUNDLES[arm], MODEL_PATH)
    server_info = {'vllm_cmd': server_cmd, 'startup_s': round(startup_s), 'vllm_version': version('vllm'),
                   'log': server.log_path, 'started_for': arm}
    (W / f'server_info-{arm}.json').write_text(json.dumps(server_info, indent=1))
    print(arm, 'server up in', round(startup_s), 's', flush=True)

def run_split(arm, split, ids_file, keep_text):
    ensure_server(arm)
    out = W / arm / f'{split}-s0'
    log = W / f'run-{arm}-{split}.log'
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(BUNDLES[arm]), '--data', str(DATA),
            '--model-path', str(MODEL_PATH), '--ids', str(W / ids_file), '--split', split, '--out', str(out),
            '--deadline', str(DEADLINE), '--server-info', str(W / f'server_info-{arm}.json'),
            '--concurrency', str(CONCURRENCY), '--time-scale', str(TIME_SCALE)] + (['--keep-text'] if keep_text else [])
    p = subprocess.Popen(argv, stdout=open(log, 'w'), stderr=subprocess.STDOUT, cwd=str(W),
                         env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'ALT_TIME_SCALE': str(TIME_SCALE)})
    t = time.time()
    while p.poll() is None:
        time.sleep(300)
        tr = [json.loads(l) for l in open(out / 'task_results.jsonl')] if (out / 'task_results.jsonl').exists() else []
        errs = {}
        for r in tr:  # aggregate only: no task ids in the log
            e = (r.get('error') or 'none').split(':')[0][:40]
            errs[e] = errs.get(e, 0) + 1
        print(f'HEALTH {arm} {split}: {len(tr)} done, resolved {sum(bool(r.get("resolved")) for r in tr)}, '
              f'patch>0 {sum(1 for r in tr if (r.get("agent_patch_size") or 0) > 0)}, '
              f'llm {sum(r.get("total_llm_calls") or 0 for r in tr)}, endings {errs}, '
              f'{(time.time() - t) / 60:.0f} min, session {(time.time() - T0) / 3600:.2f} h', flush=True)
        for l in open(log).read().splitlines()[-200:]:
            if 'FATAL' in l or 'check_git' in l: print('LOG', l[:300], flush=True)
    print(open(log).read()[-2500:])
    assert p.returncode == 0, f'{arm} {split} run exited {p.returncode}'
    rows = [json.loads(l) for l in open(out / 'results.jsonl')]
    ran = [r for r in rows if not r.get('skipped')]
    print(f'{arm} {split}: resolved {sum(r["resolved"] for r in rows)}/{len(rows)}, ran {len(ran)}, '
          f'mean {sum(r["duration_min"] for r in ran) / max(1, len(ran)):.2f} min/task')
    print(arm, split, json.load(open(out / 'drops.json'))['totals'])
    return out, rows, ran'''

steps = r'''# Splits in order; within each split every arm in turn
from collections import Counter
for split in SPLIT_ORDER:
    for arm in BUNDLES:
        out, rows, ran = run_split(arm, split, f'{split}.txt', keep_text=(split == 'dev'))
        no_llm = sum(1 for r in ran if not r.get('llm_calls'))
        assert not ran or no_llm <= len(ran) // 2, f'{arm} {split}: {no_llm}/{len(ran)} tasks made no LLM call'
        print(arm, split, 'ended_by', Counter(r.get('ended_by') for r in ran), f'at {(time.time() - T0) / 60:.0f} min')
    print(f'SPLIT {split} DONE at {(time.time() - T0) / 60:.0f} min', flush=True)'''

finish = r'''if server is not None:
    shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
for d in [W / 'bundle-probe' / 'adapters']:
    shutil.rmtree(d, ignore_errors=True)  # 50+ MB of random weights, not needed after step 1
print(f'session {(time.time() - T0) / 3600:.2f} h')'''

cells = [f"# {NAME}: arms {', '.join(A.arms)}; splits {A.splits}; concurrency {A.concurrency}\nBuilt by `kaggle/ab-run/build.py`.",
         setup, write, *([step1] if STEP1 else []), serve, steps, finish]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": f"ozdogant/{NAME.lower()}", "title": NAME.lower(),
    "code_file": "notebook.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"],
    "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": ["ozdogant/scorer-env-pack"] + sorted({s["kernel"] for s in ADAPTERS.values()}),
    "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaL4",
}, indent=2))
print("wrote", HERE)
