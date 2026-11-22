"""Build the DAgger rollout notebook (4xL4, offline): `python kaggle/dagger-rollout/build.py ARM [--concurrency 4]
[--time-scale 1.6] [--hours 3.0] [--name dagger-rollout] [--ids data/dagger/ids.txt]`.

The student (experiments/ARM/bundle, with its LoRA adapter from adapter-source.json as in kaggle/ab-run) runs once
on each training-pool task of the pool-env-pack kernels (attached; they hold the tasks and their deps environments),
with the Getting Started serving config and agent_eval --split pool --log-requests: every LLM request and response
is kept, so training/dagger/label.py can ask the teacher for its next turn at each state the student reached
(offline, after this session; the L4 sessions have no internet). Sampling is the bundle's own (the deployed
policy's states). Concurrency > 1 with --time-scale as in the screens; timings here are not budget numbers.
--hours stops starting new tasks after H hours so the output is saved (quota). Output: student.tgz (results,
requests/, traces, patches), provenance.json, vllm.log, run.log. Writes kaggle/<name>/.

With an adapter, the session first runs serving_check.behavior_probe (48 turn starts from the --probe-data SFT rows,
base vs adapter on the same server, ~10 min): if the adapter fails it (think rate < 80% of base or repeat rate > base
+ 10 points) or the probe errors, the server restarts on the --fallback arm's bundle (no adapter) and that arm is the
student. The choice and the probe numbers are in provenance.json (student_arm, probe).

Hinted re-runs (--hints-dataset OWNER/SLUG, training/b/hints.py --stage): the same tasks run once per --arms entry
in one session: "hinted" (agent_eval --hints: the task's hint in the main agent's system message; request logs keep
the hint-free messages) and "plain" (no hint, the control and extra self-generated data). Output
student/<arm>/ for each arm in student.tgz."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("arm")
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--time-scale", type=float, default=1.6)
ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--name", default="dagger-rollout")
ap.add_argument("--ids", type=Path, default=Path("data/dagger/ids.txt"))
ap.add_argument("--packs", default="ozdogant/pool-env-pack-s1,ozdogant/pool-env-pack-s2")
ap.add_argument("--probe-data", default="ozdogant/e4b-sft-paid1r-actions", help="SFT rows dataset for the probe")
ap.add_argument("--fallback", default="E014-check-patch-skill", help="student arm if the adapter fails the probe")
ap.add_argument("--hints-dataset", help="hinted re-runs: private dataset with hints.json (training/b/hints.py --stage)")
ap.add_argument("--arms", default="hinted,plain", help="with --hints-dataset: runs in this order, same tasks")
A = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent.parent
HERE = ROOT / "kaggle" / A.name
BUNDLE = ROOT / "experiments" / A.arm / "bundle"
assert BUNDLE.is_dir(), A.arm
assert A.concurrency > 1, "pool rollouts are screening-style; concurrency 1 is for budget numbers (kaggle/ab-run)"

AB = (ROOT / "kaggle" / "ab-run" / "build.py").read_text()
setup_body = AB.split("setup = f", 1)[1].split("+ r'''", 1)[1].split("'''", 1)[0]  # wheels, env, DATA, MODEL_PATH
assert "DEADLINE = T0 + HOURS * 3600" in setup_body and "MODEL_PATH" in setup_body
setup = f"HOURS = {A.hours!r}\nCONCURRENCY = {A.concurrency!r}\nTIME_SCALE = {A.time_scale!r}\n" + setup_body

ids = [l.split()[0] for l in (ROOT / A.ids).read_text().splitlines() if l.strip()]
banned = set()
for n in ("dev.txt", "eval.txt", "invalid.txt"):
    banned |= {l.split()[0] for l in (ROOT / "eval" / n).read_text().splitlines() if l.strip() and not l.startswith("#")}
assert not banned & set(ids), "dev/eval task in the DAgger ids"
ARMS = A.arms.split(",") if A.hints_dataset else [None]
if A.hints_dataset:
    assert set(ARMS) <= {"hinted", "plain"} and "hinted" in ARMS, ARMS
    local = ROOT / "data" / "b" / "upload" / A.hints_dataset.split("/")[-1] / "hints.json"
    assert local.exists(), f"stage the hints first: {local}"
    hint_ids = set(json.loads(local.read_text()))
    heldout = {l.strip() for l in (ROOT / "data/b/heldout.txt").read_text().splitlines() if l.strip()}
    assert set(ids) <= hint_ids and not heldout & set(ids), "every task needs a hint; no held-out task"
TOOLS = {n: (ROOT / "tools" / n).read_text() for n in ("agent_eval.py", "scorer_env.py", "serving_check.py")}


def bundle_files(b: Path) -> dict:
    return {str(p.relative_to(b)): p.read_text() for p in sorted(b.rglob("*"))
            if p.is_file() and "adapters" not in p.relative_to(b).parts and "__pycache__" not in p.parts}


FILES = bundle_files(BUNDLE)
src_file = ROOT / "experiments" / A.arm / "adapter-source.json"
ADAPTER = json.loads(src_file.read_text()) if src_file.exists() else None
FALLBACK_FILES = None
if ADAPTER:
    assert {"adapter", "kernel", "path", "sha256"} <= set(ADAPTER), ADAPTER
    assert f"adapter: {ADAPTER['adapter']}" in FILES["agent.yaml"], "agent.yaml does not declare the adapter"
    FALLBACK_FILES = bundle_files(ROOT / "experiments" / A.fallback / "bundle")
    assert "adapter:" not in FALLBACK_FILES["agent.yaml"], "the fallback arm must be adapter-free"
    assert not (ROOT / "experiments" / A.fallback / "adapter-source.json").exists(), A.fallback
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                  text=True).stdout.strip():
    commit += "-dirty"
PROVENANCE = {"kind": "DAgger student rollouts on training-pool tasks (states for teacher labels)", "student_arm": A.arm,
              "adapter": ADAPTER, "git_commit": commit, "ids_sha256": hashlib.sha256((ROOT / A.ids).read_bytes()).hexdigest()[:16],
              "task_sources": ["nebius/SWE-rebench filtered (cc-by-4.0)", "nebius/SWE-rebench-V2 train (cc-by-4.0)"],
              "statements": "training/pool/statements.py (PR title + body, dev format)",
              "budget": {"concurrency": A.concurrency, "time_scale": A.time_scale},
              "fallback_arm": A.fallback if ADAPTER else None}
if A.hints_dataset:
    PROVENANCE.update(kind="plan B hinted re-runs on training-pool tasks E4B failed (hinted + plain control)",
                      hints_dataset=A.hints_dataset, arms=ARMS)

write = "\n".join([
    "TOOLS = " + repr(TOOLS),
    "FILES = " + repr(FILES),
    "ADAPTER = " + repr(ADAPTER),
    "FALLBACK_FILES = " + repr(FALLBACK_FILES),
    "PROBE_DATA = " + repr(A.probe_data.split("/")[-1]),
    "IDS = " + repr(ids),
    "ARMS = " + repr(ARMS),
    "HINTS = " + repr(A.hints_dataset.split("/")[-1] if A.hints_dataset else None),
    "PROVENANCE = " + repr(PROVENANCE),
    r'''import tarfile
for n, src in TOOLS.items(): (W / n).write_text(src)
B = W / 'bundle'
for rel, src in FILES.items():
    (B / rel).parent.mkdir(parents=True, exist_ok=True); (B / rel).write_text(src)
if ADAPTER:  # the trainer kernel's output, attached via kernel_sources
    hits = [Path(f).parent for f in glob.glob(f"/kaggle/input/**/{ADAPTER['path']}/adapter_model.safetensors", recursive=True)
            if hashlib.sha256(Path(f).read_bytes()).hexdigest() == ADAPTER['sha256']]
    assert hits, f"adapter {ADAPTER['path']} with sha256 {ADAPTER['sha256'][:12]} not found in /kaggle/input"
    dst = B / 'adapters' / ADAPTER['adapter']; dst.mkdir(parents=True, exist_ok=True)
    for n in ('adapter_config.json', 'adapter_model.safetensors'): shutil.copy(hits[0] / n, dst / n)
    print('adapter', ADAPTER['adapter'], 'from', hits[0], ADAPTER['sha256'][:12])
sys.path.insert(0, str(W))
import scorer_env
own_sha = scorer_env.run_env()['scorer_env_sha']
POOL = W / 'pool'; (POOL / 'snapshots').mkdir(parents=True, exist_ok=True)
tasks, valid, packs = {}, set(), sorted(glob.glob('/kaggle/input/**/pool-env.tar.gz', recursive=True))
assert packs, 'no pool-env-pack output attached'
t = time.time()
for pk in packs:
    info = json.loads((Path(pk).parent / 'pack.json').read_text())
    assert info['scorer_env_sha'] == own_sha, f'{pk}: pack built from a different scorer_env.py'
    for k, v in info['env_flags'].items():
        assert os.environ.get(k, v) == v, (k, os.environ.get(k), v); os.environ[k] = v  # runtime needs BUILD_REQUIRES
    with tarfile.open(pk) as tf:
        tf.extractall('/', filter='fully_trusted')
    with tarfile.open(Path(pk).parent / 'pool-data.tar') as tf:
        tf.extractall(W / 'packdata', filter='fully_trusted')
    for l in open(W / 'packdata' / 'pool' / 'tasks.jsonl'):
        x = json.loads(l); tasks[x['instance_id']] = x
    for s in (W / 'packdata' / 'pool' / 'snapshots').glob('*.tgz'): shutil.move(str(s), POOL / 'snapshots' / s.name)
    shutil.rmtree(W / 'packdata')
    valid |= set(info['valid_ids'])
    print(pk, info['built'], 'valid', len(info['valid_ids']), 'invalid', info['invalid_ids'])
(POOL / 'tasks.jsonl').write_text(''.join(json.dumps(tasks[i]) + '\n' for i in sorted(tasks)))
os.symlink(DATA / 'wheels', POOL / 'wheels')
RUN_IDS = [i for i in IDS if i in valid and i in tasks]
(W / 'pool-ids.txt').write_text(''.join(i + '\n' for i in RUN_IDS))
status = scorer_env.prepare(POOL, RUN_IDS)  # offline: every repo-month env must already exist
assert all(v == 'ok' for v in status.values()) and (scorer_env.BASE / '.ready').exists(), status
print(f'packs extracted in {time.time() - t:.0f} s | tasks to run {len(RUN_IDS)} of {len(IDS)} | deps envs {len(status)}')
if HINTS:  # hinted re-runs: the staged hints (training/b/hints.py --stage)
    hf = sorted(glob.glob(f'/kaggle/input/**/{HINTS}/**/hints.json', recursive=True)) or \
        sorted(glob.glob('/kaggle/input/**/hints.json', recursive=True))
    assert len(hf) == 1, hf
    shutil.copy(hf[0], W / 'hints.json')
    _h = json.loads((W / 'hints.json').read_text())
    assert all(i in _h for i in RUN_IDS), 'a task without a hint'
    print('hints', len(_h), 'from', hf[0])''',
])

run = r'''import agent_eval as ae
from importlib.metadata import version
server, startup_s, cmd = ae.serve(B, MODEL_PATH)
(W / 'server_info.json').write_text(json.dumps({'vllm_cmd': cmd, 'startup_s': round(startup_s),
                                                 'vllm_version': version('vllm'), 'log': server.log_path}, indent=1))
print('server up in', round(startup_s), 's', flush=True)
if ADAPTER:  # behaviour probe (serving_check.behavior_probe): the student must not be a looping adapter
    import serving_check
    from tokenizers import Tokenizer
    rows_files = [f for f in sorted(glob.glob(f'/kaggle/input/**/{PROBE_DATA}/**/*.jsonl', recursive=True))
                  if not f.endswith('tasks.jsonl')]
    t = time.time()
    try:
        assert rows_files, f'no probe rows ({PROBE_DATA}) attached'
        rows = [json.loads(l) for f in rows_files for l in open(f) if l.strip()]
        tk0 = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
        special = {n: tk0.token_to_id(n) for n in ('<|tool_response>', '<tool_response|>', '<turn|>')}
        served = [m['id'] for m in serving_check._get('http://127.0.0.1:8000/v1/models')['data']]
        base_id = next(m for m in served if m != ADAPTER['adapter'])
        probe = serving_check.behavior_probe('http://127.0.0.1:8000', base_id, ADAPTER['adapter'], rows,
                                             lambda ids: tk0.decode(ids, skip_special_tokens=False), special)
        del rows
    except Exception as e:  # unknown behaviour: do not spend the session on it
        probe = {'error': f'{type(e).__name__}: {e}'[:600], 'ok': None}
    probe['seconds'] = round(time.time() - t)
    PROVENANCE['probe'] = probe
    print('PROBE', json.dumps(probe, default=str), flush=True)
    if probe.get('ok') is not True:
        shutil.copy(server.log_path, W / 'vllm-probe.log'); server.stop()
        B = W / 'bundle-fallback'
        for rel, src in FALLBACK_FILES.items():
            (B / rel).parent.mkdir(parents=True, exist_ok=True); (B / rel).write_text(src)
        PROVENANCE.update(student_arm=PROVENANCE['fallback_arm'], adapter=None)
        server, startup_s, cmd = ae.serve(B, MODEL_PATH)
        (W / 'server_info.json').write_text(json.dumps({'vllm_cmd': cmd, 'startup_s': round(startup_s),
                                                         'vllm_version': version('vllm'), 'log': server.log_path}, indent=1))
        print('adapter failed the probe: student is', PROVENANCE['student_arm'], '| server up in', round(startup_s), 's', flush=True)
(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))
t, checked = time.time(), False
def tick(o, p):  # every 4 min: progress, the model server's health, and (once) the request-log canary
    global checked
    tr = [json.loads(l) for l in open(o / 'task_results.jsonl')] if (o / 'task_results.jsonl').exists() else []
    logged = {f.stem for f in (o / 'requests').glob('*.jsonl')} if (o / 'requests').exists() else set()
    hl = [json.loads(l) for l in open(o / 'health.jsonl')] if (o / 'health.jsonl').exists() else []
    h = hl[-1] if hl else {}
    print(f'HEALTH {o.name} {len(tr)} done, resolved {sum(bool(r.get("resolved")) for r in tr)}, '
          f'patch>0 {sum(1 for r in tr if (r.get("agent_patch_size") or 0) > 0)}, request logs {len(logged)}, '
          f'llm {sum(r.get("total_llm_calls") or 0 for r in tr)}, {(time.time() - t) / 60:.0f} min, '
          f'session {(time.time() - T0) / 3600:.2f} h | probe {"ok" if h.get("ok") else h.get("err")} {h.get("probe_s")} s, '
          f'mem avail {h.get("mem_avail")} MiB, vllm procs {h.get("vllm_procs")} lost {h.get("vllm_lost")}', flush=True)
    if not checked and len(tr) >= 3:  # the request logs are the product: stop early (quota) if they are missing
        checked = True
        bad = [r['instance_id'] for r in tr if r['instance_id'] not in logged]
        first = next(iter(sorted((o / 'requests').glob('*.jsonl'))), None) if logged else None
        rec = json.loads(open(first).readline()) if first else {}
        msg = (rec.get('response') or {}).get('choices', [{}])[0].get('message', {})
        problems = ([f'no request log for {bad}'] if bad else []) + ([] if rec.get('messages') else ['a log line without messages']) \
            + ([] if (msg.get('tool_calls') or msg.get('content')) else ['a logged response without output']) \
            + (['requests/_unknown.jsonl exists'] if (o / 'requests' / '_unknown.jsonl').exists() else [])
        print('CANARY', 'PASS' if not problems else 'FAIL: ' + '; '.join(problems), '| reasoning field in response:',
              bool(msg.get('reasoning_content') or msg.get('reasoning')), flush=True)
        if problems:
            p.kill(); p.wait()
            raise SystemExit('request logs missing: stopped to save quota')
def restart():  # after a model-server hang (agent_eval watchdog): diagnostics kept, every vLLM process killed, fresh server
    global server
    k = len(list(W.glob('vllm-hang*.log'))) + 1
    shutil.copy(server.log_path, W / f'vllm-hang{k}.log')
    print('kill_vllm', json.dumps(ae.kill_vllm(server)), flush=True)
    server.stop()
    server, s, _ = ae.serve(B, MODEL_PATH)
    PROVENANCE.setdefault('server_restarts', []).append({'at_h': round((time.time() - T0) / 3600, 2), 'startup_s': round(s)})
    print(f'server restarted in {s:.0f} s', flush=True)
from collections import Counter
for ARM in ARMS:  # one arm without --hints-dataset; hinted then plain with it (same tasks)
    OUT = W / 'student' / ARM if ARM else W / 'student'
    log = W / (f'run-{ARM}.log' if ARM else 'run.log')
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(B), '--data', str(POOL), '--model-path', str(MODEL_PATH),
            '--split', 'pool', '--deadline', str(DEADLINE),
            '--server-info', str(W / 'server_info.json'), '--concurrency', str(CONCURRENCY), '--time-scale', str(TIME_SCALE),
            '--keep-text', '--log-requests', '--skip-canaries'] + (['--hints', str(W / 'hints.json')] if ARM == 'hinted' else [])
    rc = ae.run_guarded(argv, OUT, W / 'pool-ids.txt', log, restart, DEADLINE, tick=tick, every=240, cwd=str(W),
                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    for lg in sorted(W.glob('run*.log')):
        print(lg.name, open(lg).read()[-2000:])
    assert rc in (0, ae.HANG_EXIT), f'run exited {rc}'
    rows = [json.loads(l) for l in open(OUT / 'results.jsonl')]
    ran = [r for r in rows if not r.get('skipped')]
    PROVENANCE.setdefault('arms_result', {})[ARM or 'student'] = {
        'resolved': sum(bool(r.get('resolved')) for r in rows), 'ran': len(ran), 'hang_left': sum(bool(r.get('hang')) for r in rows)}
    PROVENANCE['hang_left'] = sum(v['hang_left'] for v in PROVENANCE['arms_result'].values())
    print(f'{ARM or "student"}: resolved {sum(bool(r.get("resolved")) for r in rows)}/{len(rows)}, ran {len(ran)}, hang rows left '
          f'{PROVENANCE["arms_result"][ARM or "student"]["hang_left"]}, ended_by', Counter(r.get('ended_by') for r in ran), flush=True)'''

finish = r'''shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
PROVENANCE.update(session_h=round((time.time() - T0) / 3600, 2), tasks_run=len(RUN_IDS))
(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))
shutil.copy(W / 'provenance.json', W / 'student' / 'provenance.json')
files = [p for p in (W / 'student').rglob('*') if p.is_file()]
with tarfile.open(W / 'student.tgz', 'w:gz') as tf:  # one archive: the output listing is paged
    tf.add(W / 'student', arcname='student')
with tarfile.open(W / 'student.tgz') as tf:
    n = sum(1 for m in tf.getmembers() if m.isfile())
assert n == len(files), (n, len(files))
shutil.rmtree(W / 'student'); shutil.rmtree(POOL, ignore_errors=True); shutil.rmtree(W / 'bundle' / 'adapters', ignore_errors=True)
print(f'student.tgz {n} files, {(W / "student.tgz").stat().st_size / 1e6:.1f} MB | session {(time.time() - T0) / 3600:.2f} h')'''

cells = [f"# {A.name}: {'hinted re-runs ' + str(ARMS) if A.hints_dataset else 'DAgger student rollouts'}, arm {A.arm}, "
         f"{len(ids)} pool tasks, concurrency {A.concurrency}\n"
         "Built by `kaggle/dagger-rollout/build.py`. Training-pool tasks only; labels are added offline.",
         setup, write, run, finish]
HERE.mkdir(parents=True, exist_ok=True)
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": f"ozdogant/{A.name}", "title": A.name, "code_file": "notebook.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"] + ([A.probe_data] if ADAPTER else [])
                       + ([A.hints_dataset] if A.hints_dataset else []),
    "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": A.packs.split(",") + ([ADAPTER["kernel"]] if ADAPTER else []),
    "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaL4",
}, indent=2))
print("wrote", HERE, "| arm", A.arm, "| adapter", (ADAPTER or {}).get("sha256", "none")[:12], "| tasks", len(ids),
      "| probe then fallback", A.fallback if ADAPTER else "-")
