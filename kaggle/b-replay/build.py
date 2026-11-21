"""Build the plan-B S2 notebook (4xL4, offline): `python kaggle/b-replay/build.py --judge-dataset OWNER/SLUG
[--arm E017-caps-5min] [--s1 ozdogant/b-rollout] [--hours 3.0] [--name b-replay]`.

1. The S1 run (student.tgz from the --s1-dataset, default the merged S1+S1b run; '' = the --s1 kernel) and the judge's verdicts (private dataset of
   training/b/judge.py output; only validation "ok", never the held-out tasks of data/b/heldout.txt).
2. vLLM serves the arm's bundle (E017, no adapter) at gpu_memory_utilization 0.70, so prompt logprobs fit.
3. Step k (training/b/stepk.py): at each judged state E4B samples 4 turns; one that makes the judge's decision becomes
   the step ("own"); else 2 hinted turns, kept only without hint mentions and if about as likely without the hint
   ("hinted"); else the task is dropped. Results in stepk.jsonl; stop early if the sampler fails systematically.
4. Replay (agent_eval --replay-plan): the recorded S1 calls up to the judged step, E4B's corrected turn, then live
   E4B under the arm's caps (time-scale as in S1). The tests verify each correction. Canary: the first 2 finished
   tasks must show an injected step in replay.jsonl, else the session stops (quota).
Output: b-replay.tgz (replay run with request logs, replay.jsonl, stepk.jsonl, plan.json, provenance.json)."""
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
ap.add_argument("--hours", type=float, default=3.0)
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--time-scale", type=float, default=1.6)
ap.add_argument("--name", default="b-replay")
ap.add_argument("--packs", default="ozdogant/pool-env-pack-s1,ozdogant/pool-env-pack-s2")
A = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent.parent
HERE = ROOT / "kaggle" / A.name
BUNDLE = ROOT / "experiments" / A.arm / "bundle"
assert BUNDLE.is_dir() and not (ROOT / "experiments" / A.arm / "adapter-source.json").exists(), "arm: adapter-free bundle"

AB = (ROOT / "kaggle" / "ab-run" / "build.py").read_text()
setup_body = AB.split("setup = f", 1)[1].split("+ r'''", 1)[1].split("'''", 1)[0]
assert "DEADLINE = T0 + HOURS * 3600" in setup_body and "MODEL_PATH" in setup_body
setup = f"HOURS = {A.hours!r}\nCONCURRENCY = {A.concurrency!r}\nTIME_SCALE = {A.time_scale!r}\n" + setup_body
DR = (ROOT / "kaggle" / "dagger-rollout" / "build.py").read_text()
packs_code = "sys.path.insert(0, str(W))\nimport scorer_env" + \
    DR.split("sys.path.insert(0, str(W))\nimport scorer_env", 1)[1].split("RUN_IDS = [", 1)[0]
assert "pool-env.tar.gz" in packs_code and "scorer_env_sha" in packs_code and "os.symlink(DATA / 'wheels'" in packs_code

heldout = [l.strip() for l in (ROOT / "data/b/heldout.txt").read_text().splitlines() if l.strip()]
TOOLS = {n: (ROOT / "tools" / n).read_text() for n in ("agent_eval.py", "scorer_env.py", "serving_check.py")}
TOOLS.update({n: (ROOT / "training" / d / n).read_text() for d, n in (("b", "bcore.py"), ("b", "stepk.py"), ("sft", "convert.py"))})
FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
         if p.is_file() and "__pycache__" not in p.parts}
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                  text=True).stdout.strip():
    commit += "-dirty"
PROVENANCE = {"kind": "plan B replay: E4B's corrected step at the judged state, then E4B continues (training data)",
              "arm": A.arm, "s1": A.s1_dataset or A.s1, "judge_dataset": A.judge_dataset, "git_commit": commit,
              "heldout_sha256": hashlib.sha256((ROOT / "data/b/heldout.txt").read_bytes()).hexdigest()[:16],
              "stepk": {"n": 4, "n_hint": 2, "temperature": 0.7, "top_p": 0.95, "gpu_memory_utilization": 0.70},
              "budget": {"concurrency": A.concurrency, "time_scale": A.time_scale}}

write = "\n".join([
    "TOOLS = " + repr(TOOLS), "FILES = " + repr(FILES), "HELDOUT = " + repr(set(heldout)),
    "PROVENANCE = " + repr(PROVENANCE), "JUDGE = " + repr(A.judge_dataset.split("/")[-1]),
    r'''import tarfile
for n, src in TOOLS.items(): (W / n).write_text(src)
B = W / 'bundle'
for rel, src in FILES.items():
    (B / rel).parent.mkdir(parents=True, exist_ok=True); (B / rel).write_text(src)''',
    packs_code,
    r'''# S1 run and the judge's verdicts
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
import convert, bcore, stepk, serving_check
convert.MODEL_DIR = MODEL_PATH
plans = {}
for iid, v in sorted(verdicts.items()):
    log = S1 / 'requests' / f'{iid}.jsonl'
    if iid not in valid or not log.exists():
        continue
    calls = sorted((json.loads(l) for l in open(log)), key=lambda c: c['t'])
    main = convert.main_of(calls, tools_by_sha)
    k = v['verdict']['step']
    rec = main[k]
    plans[iid] = {'log': str(log), 'inject_at': next(i for i, c in enumerate(calls) if c['t'] == rec['t']), 'k': k,
                  'rec': rec, 'correction': (v['verdict']['correction']['name'], v['verdict']['correction']['arguments']),
                  'justification': v['verdict'].get('visible_justification') or ''}
print(f'verdicts ok {len(verdicts)} (held-out excluded) | planned {len(plans)}', flush=True)
assert plans, 'nothing to replay'
status = scorer_env.prepare(POOL, sorted(plans))  # offline: every repo-month env must already exist
assert all(v == 'ok' for v in status.values()) and (scorer_env.BASE / '.ready').exists(), status
''',
])

sample = r'''# Step k: E4B writes the corrected turn itself
import agent_eval as ae
from importlib.metadata import version
from concurrent.futures import ThreadPoolExecutor
from tokenizers import Tokenizer
server, startup_s, cmd = ae.serve(B, MODEL_PATH, gpu_memory_utilization=0.70)
(W / 'server_info.json').write_text(json.dumps({'vllm_cmd': cmd, 'startup_s': round(startup_s),
                                                 'vllm_version': version('vllm'), 'log': server.log_path}, indent=1))
print('server up in', round(startup_s), 's', flush=True)
base_id = serving_check._get('http://127.0.0.1:8000/v1/models')['data'][0]['id']
tok = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
score = stepk.make_scorer(convert, convert.template(), tok, serving_check.prompt_nll, 'http://127.0.0.1:8000', base_id)
def one(iid):
    p = plans[iid]
    try:
        r = stepk.sample_step(p['rec'], tools_by_sha[p['rec']['tools_sha']], p['correction'], p['justification'],
                              'http://127.0.0.1:8000/v1', score=score)
    except Exception as e:
        r = {'status': 'error', 'response': None, 'info': {'error': f'{type(e).__name__}: {e}'[:400]}}
    return iid, r
t = time.time(); steps = {}
with ThreadPoolExecutor(8) as ex, open(W / 'stepk.jsonl', 'w') as f:
    for n, (iid, r) in enumerate(ex.map(one, sorted(plans))):
        steps[iid] = r
        f.write(json.dumps({'instance_id': iid, 'k': plans[iid]['k'], 'status': r['status'], 'info': r['info'],
                            'seconds': r.get('seconds')}, default=str) + '\n')
        if n == 9 and sum(s['status'] == 'error' for s in steps.values()) > 5:
            raise SystemExit('step-k sampler failing systematically: ' + json.dumps(next(s['info'] for s in steps.values() if s['status'] == 'error')))
from collections import Counter
print('step k:', dict(Counter(s['status'] for s in steps.values())), f'in {time.time() - t:.0f} s', flush=True)
plan = {iid: {'log': plans[iid]['log'], 'inject_at': plans[iid]['inject_at'], 'inject': r['response'], 'sleep': True,
              'source': r['status']} for iid, r in steps.items() if r['status'] in ('own', 'hinted')}
(W / 'plan.json').write_text(json.dumps(plan))
(W / 'replay-ids.txt').write_text(''.join(i + '\n' for i in sorted(plan)))
PROVENANCE['stepk_counts'] = dict(Counter(s['status'] for s in steps.values()))
assert plan, 'no corrected step survived'
'''

run = r'''# Replay + E4B continuation; the tests verify each correction
OUT = W / 'replay'
log = W / 'run.log'
argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(B), '--data', str(POOL), '--model-path', str(MODEL_PATH),
        '--split', 'pool', '--deadline', str(DEADLINE),
        '--server-info', str(W / 'server_info.json'), '--concurrency', str(CONCURRENCY), '--time-scale', str(TIME_SCALE),
        '--keep-text', '--log-requests', '--skip-canaries', '--replay-plan', str(W / 'plan.json')]
t, checked = time.time(), False
def tick(o, p):
    global checked
    tr = [json.loads(l) for l in open(o / 'task_results.jsonl')] if (o / 'task_results.jsonl').exists() else []
    rp = [json.loads(l) for l in open(o / 'replay.jsonl')] if (o / 'replay.jsonl').exists() else []
    hl = [json.loads(l) for l in open(o / 'health.jsonl')] if (o / 'health.jsonl').exists() else []
    h = hl[-1] if hl else {}
    print(f'HEALTH {o.name} {len(tr)} done, resolved {sum(bool(r.get("resolved")) for r in tr)}, replay {dict(Counter(x["status"] for x in rp))}, '
          f'{(time.time() - t) / 60:.0f} min, session {(time.time() - T0) / 3600:.2f} h | probe {"ok" if h.get("ok") else h.get("err")} '
          f'{h.get("probe_s")} s, mem avail {h.get("mem_avail")} MiB, vllm procs {h.get("vllm_procs")} lost {h.get("vllm_lost")}', flush=True)
    if not checked and len(tr) >= 2:
        checked = True
        done = {r['instance_id'] for r in tr}
        inj = {x['instance_id'] for x in rp if x['status'] == 'injected'}
        print('CANARY', 'PASS' if done & inj else f'FAIL: no injected step among {sorted(done)}; replay {rp[:3]}', flush=True)
        if not done & inj:
            p.kill(); p.wait()
            raise SystemExit('replay never reached the corrected step: stopped to save quota')
def restart():  # after a model-server hang (agent_eval watchdog): diagnostics kept, every vLLM process killed, fresh server
    global server
    k = len(list(W.glob('vllm-hang*.log'))) + 1
    shutil.copy(server.log_path, W / f'vllm-hang{k}.log')
    print('kill_vllm', json.dumps(ae.kill_vllm(server)), flush=True)
    server.stop()
    server, s, _ = ae.serve(B, MODEL_PATH, gpu_memory_utilization=0.70)
    PROVENANCE.setdefault('server_restarts', []).append({'at_h': round((time.time() - T0) / 3600, 2), 'startup_s': round(s)})
    print(f'server restarted in {s:.0f} s', flush=True)
rc = ae.run_guarded(argv, OUT, W / 'replay-ids.txt', log, restart, DEADLINE, tick=tick, every=240, cwd=str(W),
                    env={**os.environ, 'CUDA_VISIBLE_DEVICES': ''})
for lg in sorted(W.glob('run*.log')):
    print(lg.name, open(lg).read()[-2000:])
assert rc in (0, ae.HANG_EXIT), f'run exited {rc}'
rows = [json.loads(l) for l in open(OUT / 'results.jsonl')]
PROVENANCE['hang_left'] = sum(bool(r.get('hang')) for r in rows)
rp = [json.loads(l) for l in open(OUT / 'replay.jsonl')] if (OUT / 'replay.jsonl').exists() else []
inj = {x['instance_id']: x.get('source') for x in rp if x['status'] == 'injected'}
ver = [r for r in rows if r.get('resolved') and r['instance_id'] in inj]
print(f'verified corrections {len(ver)} of {len(inj)} injected ({dict(Counter(inj[r["instance_id"]] for r in ver))}) | '
      f'diverged {sum(x["status"] == "diverged" for x in rp)} | ran {sum(not r.get("skipped") for r in rows)}')
PROVENANCE.update(verified=len(ver), injected=len(inj), diverged=sum(x['status'] == 'diverged' for x in rp))'''

finish = r'''shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
PROVENANCE.update(session_h=round((time.time() - T0) / 3600, 2))
for n in ('stepk.jsonl', 'plan.json'):
    shutil.copy(W / n, OUT / n)
(OUT / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))
files = [p for p in OUT.rglob('*') if p.is_file()]
with tarfile.open(W / 'b-replay.tgz', 'w:gz') as tf:
    tf.add(OUT, arcname='replay')
with tarfile.open(W / 'b-replay.tgz') as tf:
    n = sum(1 for m in tf.getmembers() if m.isfile())
assert n == len(files), (n, len(files))
shutil.rmtree(OUT); shutil.rmtree(POOL, ignore_errors=True); shutil.rmtree(W / 's1', ignore_errors=True)
print(f'b-replay.tgz {n} files, {(W / "b-replay.tgz").stat().st_size / 1e6:.1f} MB | session {(time.time() - T0) / 3600:.2f} h')'''

cells = [f"# {A.name}: plan B step-k + replay, arm {A.arm}\nBuilt by `kaggle/b-replay/build.py`. Training-pool tasks only.",
         setup, write, sample, run, finish]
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
    "kernel_sources": A.packs.split(",") + ([] if A.s1_dataset else [A.s1]),
    "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
    "machine_shape": "NvidiaL4",
}, indent=2))
print("wrote", HERE, "| arm", A.arm, "| judge", A.judge_dataset, "| held-out excluded", len(heldout))
