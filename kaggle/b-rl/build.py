"""Build the plan-B Phase 2 rollout notebook (4xL4, offline): `python kaggle/b-rl/build.py --judge-dataset OWNER/SLUG
[--arm E017-caps-5min] [--s1 ozdogant/b-rollout] [--samples 4] [--horizon 8] [--concurrency 6] [--hours 4.5]
[--sleep] [--limit N] [--name b-rl]`.

1. States: the judged pre-error states of the S1 run (student.tgz from the --s1-dataset, default the merged S1+S1b run; '' = the --s1 kernel; verdicts with
   validation "ok" from the judge dataset; never the held-out tasks of data/b/heldout.txt).
2. vLLM serves the arm's bundle (E017, or an arm with a trained LoRA adapter from adapter-source.json; that adapter
   passed the trainer gate) at the scorer's settings.
3. G passes (--samples), one agent_eval run each with --replay-plan without an injected turn: the recorded S1 calls
   up to the state, then the arm's policy live for at most --horizon main calls (install_replay), under the arm's caps
   (time-scale as in S1). The harness grades the working tree at the end (unsubmitted changes are graded too).
   --sleep replays the recorded model time (only matters without a horizon). Canary: the first 2 finished tasks of
   pass 0 must show "live" in replay.jsonl, else the session stops (quota).
Output: b-rl.tgz (rl/states.json, plan.json, provenance.json, g0..g{G-1} agent_eval runs with request logs and
replay.jsonl). Rewards, advantages and weighted rows: training/b/rl.py on the Mac."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--judge-dataset", required=True)
ap.add_argument("--arm", default="E017-caps-5min")
ap.add_argument("--s1", default="ozdogant/b-rollout")
ap.add_argument("--s1-dataset", default="ozdogant/b-s1-merged",
                help="private dataset with the S1 run (student.tgz, S1b merged in); '' = the --s1 kernel output")
ap.add_argument("--samples", type=int, default=4)
ap.add_argument("--horizon", type=int, default=8, help="live main calls from the state; 0 = until the run ends")
ap.add_argument("--hours", type=float, default=4.5)
ap.add_argument("--concurrency", type=int, default=6)
ap.add_argument("--time-scale", type=float, default=1.6)
ap.add_argument("--sleep", action="store_true", help="replay the recorded model time (use with --horizon 0)")
ap.add_argument("--limit", type=int, default=0, help="pilot: the first N states only")
ap.add_argument("--name", default="b-rl")
ap.add_argument("--packs", default="ozdogant/pool-env-pack-s1,ozdogant/pool-env-pack-s2")
A = ap.parse_args()
assert A.samples >= 2 and A.horizon >= 0 and A.concurrency > 1
ROOT = Path(__file__).resolve().parent.parent.parent
HERE = ROOT / "kaggle" / A.name
BUNDLE = ROOT / "experiments" / A.arm / "bundle"
assert BUNDLE.is_dir(), A.arm

AB = (ROOT / "kaggle" / "ab-run" / "build.py").read_text()
setup_body = AB.split("setup = f", 1)[1].split("+ r'''", 1)[1].split("'''", 1)[0]
assert "DEADLINE = T0 + HOURS * 3600" in setup_body and "MODEL_PATH" in setup_body
setup = f"HOURS = {A.hours!r}\nCONCURRENCY = {A.concurrency!r}\nTIME_SCALE = {A.time_scale!r}\n" + setup_body
DR = (ROOT / "kaggle" / "dagger-rollout" / "build.py").read_text()
packs_code = "sys.path.insert(0, str(W))\nimport scorer_env" + \
    DR.split("sys.path.insert(0, str(W))\nimport scorer_env", 1)[1].split("RUN_IDS = [", 1)[0]
assert "pool-env.tar.gz" in packs_code and "scorer_env_sha" in packs_code and "os.symlink(DATA / 'wheels'" in packs_code
adapter_code = DR.split("if ADAPTER:  # the trainer kernel's output", 1)[1].split("sys.path.insert(0, str(W))", 1)[0]
adapter_code = "if ADAPTER:  # the trainer kernel's output" + adapter_code
assert "hashlib.sha256(Path(f).read_bytes()).hexdigest() == ADAPTER['sha256']" in adapter_code

heldout = [l.strip() for l in (ROOT / "data/b/heldout.txt").read_text().splitlines() if l.strip()]
TOOLS = {n: (ROOT / "tools" / n).read_text() for n in ("agent_eval.py", "scorer_env.py", "serving_check.py")}
TOOLS.update({n: (ROOT / "training" / d / n).read_text() for d, n in (("b", "bcore.py"), ("sft", "convert.py"))})
FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
         if p.is_file() and "adapters" not in p.relative_to(BUNDLE).parts and "__pycache__" not in p.parts}
src_file = ROOT / "experiments" / A.arm / "adapter-source.json"
ADAPTER = json.loads(src_file.read_text()) if src_file.exists() else None
if ADAPTER:
    assert {"adapter", "kernel", "path", "sha256"} <= set(ADAPTER), ADAPTER
    assert f"adapter: {ADAPTER['adapter']}" in FILES["agent.yaml"], "agent.yaml does not declare the adapter"
else:
    assert "adapter:" not in FILES["agent.yaml"], "agent.yaml declares an adapter but the arm has no adapter-source.json"
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                  text=True).stdout.strip():
    commit += "-dirty"
PROVENANCE = {"kind": "plan B Phase 2 RL rollouts: E4B live from judged pre-error states (training data)",
              "arm": A.arm, "adapter": ADAPTER, "s1": A.s1_dataset or A.s1, "judge_dataset": A.judge_dataset, "git_commit": commit,
              "heldout_sha256": hashlib.sha256((ROOT / "data/b/heldout.txt").read_bytes()).hexdigest()[:16],
              "samples": A.samples, "horizon": A.horizon, "sleep": A.sleep, "limit": A.limit,
              "task_sources": ["nebius/SWE-rebench filtered (cc-by-4.0)", "nebius/SWE-rebench-V2 train (cc-by-4.0)"],
              "budget": {"concurrency": A.concurrency, "time_scale": A.time_scale}}

write = "\n".join([
    "TOOLS = " + repr(TOOLS), "FILES = " + repr(FILES), "ADAPTER = " + repr(ADAPTER), "HELDOUT = " + repr(set(heldout)),
    "PROVENANCE = " + repr(PROVENANCE), "JUDGE = " + repr(A.judge_dataset.split("/")[-1]),
    f"SAMPLES, HORIZON, SLEEP, LIMIT = {A.samples!r}, {A.horizon!r}, {A.sleep!r}, {A.limit!r}",
    r'''import tarfile
for n, src in TOOLS.items(): (W / n).write_text(src)
B = W / 'bundle'
for rel, src in FILES.items():
    (B / rel).parent.mkdir(parents=True, exist_ok=True); (B / rel).write_text(src)''',
    adapter_code,
    packs_code,
    r'''# S1 run and the judge's verdicts -> RL states
# student.tgz (S1 kernel output or the merged-run dataset), or student/ if Kaggle unpacked the archive
tgz = [p for p in sorted(glob.glob('/kaggle/input/**/student.tgz', recursive=True)) if os.path.isfile(p)]
if tgz:
    assert len(tgz) == 1, tgz
    s1_src = tgz[0]
    with tarfile.open(s1_src) as tf:
        tf.extractall(W / 's1', filter='fully_trusted')
else:
    dirs = sorted({os.path.dirname(p) for p in glob.glob('/kaggle/input/**/student/results.jsonl', recursive=True)})
    assert len(dirs) == 1, dirs
    s1_src = dirs[0]
    shutil.copytree(s1_src, W / 's1' / 'student')
S1 = W / 's1' / 'student'
s1_sum = json.loads((S1 / 'summary.json').read_text()) if (S1 / 'summary.json').exists() else {}
print('S1 from', s1_src, '| merged reruns', len(s1_sum.get('merged', [])), '| hang left', s1_sum.get('hang_left'), flush=True)
assert not s1_sum.get('hang_left'), 'the S1 run still has hang-ruined tasks'
tools_by_sha = {p.stem[len('tools-'):]: json.loads(p.read_text()) for p in (S1 / 'requests').glob('tools-*.json')}
verdicts = {}
for f in glob.glob(f'/kaggle/input/**/{JUDGE}/**/*.json', recursive=True):
    v = json.loads(open(f).read())
    if isinstance(v, dict) and v.get('validation') == 'ok' and v.get('instance_id') not in HELDOUT:
        verdicts[v['instance_id']] = v
import convert, bcore
convert.MODEL_DIR = MODEL_PATH
states = {}
for iid, v in sorted(verdicts.items()):
    log = S1 / 'requests' / f'{iid}.jsonl'
    if iid not in valid or not log.exists():
        continue
    calls = sorted((json.loads(l) for l in open(log)), key=lambda c: c['t'])
    main = convert.main_of(calls, tools_by_sha)
    k = v['verdict']['step']
    rec = main[k]
    student = bcore.first_action(convert.response_message(rec['response']))
    states[iid] = {'log': str(log), 'inject_at': next(i for i, c in enumerate(calls) if c['t'] == rec['t']), 'k': k,
                   'correction': [v['verdict']['correction']['name'], v['verdict']['correction']['arguments']],
                   'student': list(student) if student else None, 'error_type': v['verdict'].get('error_type'),
                   'horizon': HORIZON}
if LIMIT:
    states = dict(sorted(states.items())[:LIMIT])
print(f'verdicts ok {len(verdicts)} (held-out excluded) | states {len(states)}', flush=True)
assert states, 'no RL states'
plan = {iid: {'log': s['log'], 'inject_at': s['inject_at'], 'horizon': HORIZON, 'sleep': SLEEP, 'source': 'rl'}
        for iid, s in states.items()}
RL = W / 'rl'; RL.mkdir()
(RL / 'states.json').write_text(json.dumps(states)); (RL / 'plan.json').write_text(json.dumps(plan))
(W / 'rl-ids.txt').write_text(''.join(i + '\n' for i in sorted(states)))
status = scorer_env.prepare(POOL, sorted(states))  # offline: every repo-month env must already exist
assert all(v == 'ok' for v in status.values()) and (scorer_env.BASE / '.ready').exists(), status
''',
])

run = r'''# G passes: replay to the state, then the policy live for at most HORIZON main calls
import agent_eval as ae
from collections import Counter
from importlib.metadata import version
server, startup_s, cmd = ae.serve(B, MODEL_PATH)
(W / 'server_info.json').write_text(json.dumps({'vllm_cmd': cmd, 'startup_s': round(startup_s),
                                                 'vllm_version': version('vllm'), 'log': server.log_path}, indent=1))
print('server up in', round(startup_s), 's', flush=True)
PASSES = []
def tick(o, p):
    global checked
    tr = [json.loads(l) for l in open(o / 'task_results.jsonl')] if (o / 'task_results.jsonl').exists() else []
    rp = [json.loads(l) for l in open(o / 'replay.jsonl')] if (o / 'replay.jsonl').exists() else []
    hl = [json.loads(l) for l in open(o / 'health.jsonl')] if (o / 'health.jsonl').exists() else []
    h = hl[-1] if hl else {}
    print(f'HEALTH {o.name} {len(tr)}/{len(states)} done, resolved {sum(bool(r.get("resolved")) for r in tr)}, '
          f'replay {dict(Counter(x["status"] for x in rp))}, {(time.time() - t) / 60:.0f} min, session {(time.time() - T0) / 3600:.2f} h '
          f'| probe {"ok" if h.get("ok") else h.get("err")} {h.get("probe_s")} s, mem avail {h.get("mem_avail")} MiB, '
          f'vllm procs {h.get("vllm_procs")} lost {h.get("vllm_lost")}', flush=True)
    if not checked and len(tr) >= 2:
        checked = True
        done = {r['instance_id'] for r in tr}
        live = {x['instance_id'] for x in rp if x['status'] == 'live'}
        print('CANARY', 'PASS' if done & live else f'FAIL: no live state among {sorted(done)}; replay {rp[:3]}', flush=True)
        if not done & live:
            p.kill(); p.wait()
            raise SystemExit('replay never reached a state: stopped to save quota')
def restart():  # after a model-server hang (agent_eval watchdog): diagnostics kept, every vLLM process killed, fresh server
    global server
    k = len(list(W.glob('vllm-hang*.log'))) + 1
    shutil.copy(server.log_path, W / f'vllm-hang{k}.log')
    print('kill_vllm', json.dumps(ae.kill_vllm(server)), flush=True)
    server.stop()
    server, s, _ = ae.serve(B, MODEL_PATH)
    PROVENANCE.setdefault('server_restarts', []).append({'at_h': round((time.time() - T0) / 3600, 2), 'startup_s': round(s)})
    print(f'server restarted in {s:.0f} s', flush=True)
for g in range(SAMPLES):
    if time.time() > DEADLINE - 600:
        print(f'pass g{g} not started: session time guard', flush=True); break
    OUT = RL / f'g{g}'
    log = W / f'run-g{g}.log'
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(B), '--data', str(POOL), '--model-path', str(MODEL_PATH),
            '--split', 'pool', '--deadline', str(DEADLINE),
            '--server-info', str(W / 'server_info.json'), '--concurrency', str(CONCURRENCY), '--time-scale', str(TIME_SCALE),
            '--keep-text', '--log-requests', '--skip-canaries', '--replay-plan', str(RL / 'plan.json')]
    t, checked = time.time(), g > 0
    rc = ae.run_guarded(argv, OUT, W / 'rl-ids.txt', log, restart, DEADLINE, tick=tick, every=180, cwd=str(W),
                        env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
    for lg in sorted(W.glob(f'run-g{g}*.log')):
        print(lg.name, open(lg).read()[-2000:])
    assert rc in (0, ae.HANG_EXIT), f'pass g{g} exited {rc}'
    rows = [json.loads(l) for l in open(OUT / 'results.jsonl')]
    rp = [json.loads(l) for l in open(OUT / 'replay.jsonl')] if (OUT / 'replay.jsonl').exists() else []
    s = {'g': g, 'minutes': round((time.time() - t) / 60, 1), 'ran': sum(not r.get('skipped') for r in rows),
         'resolved': sum(bool(r.get('resolved')) for r in rows), 'replay': dict(Counter(x['status'] for x in rp)),
         'ended_by': dict(Counter(r.get('ended_by') for r in rows if not r.get('skipped'))),
         'hang_left': sum(bool(r.get('hang')) for r in rows)}
    PASSES.append(s); print('PASS', json.dumps(s), flush=True)
PROVENANCE['passes'] = PASSES
assert PASSES, 'no pass ran'
'''

finish = r'''shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
PROVENANCE.update(session_h=round((time.time() - T0) / 3600, 2), states=len(states))
(RL / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))
files = [p for p in RL.rglob('*') if p.is_file()]
with tarfile.open(W / 'b-rl.tgz', 'w:gz') as tf:
    tf.add(RL, arcname='rl')
with tarfile.open(W / 'b-rl.tgz') as tf:
    n = sum(1 for m in tf.getmembers() if m.isfile())
assert n == len(files), (n, len(files))
shutil.rmtree(RL); shutil.rmtree(POOL, ignore_errors=True); shutil.rmtree(W / 's1', ignore_errors=True)
shutil.rmtree(W / 'bundle' / 'adapters', ignore_errors=True)
print(f'b-rl.tgz {n} files, {(W / "b-rl.tgz").stat().st_size / 1e6:.1f} MB | session {(time.time() - T0) / 3600:.2f} h')'''

cells = [f"# {A.name}: plan B RL rollouts, arm {A.arm}, G={A.samples}, horizon {A.horizon}\n"
         "Built by `kaggle/b-rl/build.py`. Training-pool tasks only.", setup, write, run, finish]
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
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse", A.judge_dataset]
                       + ([A.s1_dataset] if A.s1_dataset else []),
    "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": A.packs.split(",") + ([] if A.s1_dataset else [A.s1]) + ([ADAPTER["kernel"]] if ADAPTER else []),
    "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaL4",
}, indent=2))
print("wrote", HERE, "| arm", A.arm, "| adapter", (ADAPTER or {}).get("sha256", "none")[:12], "| G", A.samples,
      "| horizon", A.horizon, "| held-out excluded", len(heldout))
