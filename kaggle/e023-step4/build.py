#!/usr/bin/env python3
"""E023 Step 4, pool part (user, 2026-11-28): E023-alternative vs E019-verify-tests, both base E4B, on the 75 held-out
valid pool tasks of packs s1 + s2 (Step 2's held-out half; code-nav was tuned on the other half), Kaggle 4x L4,
concurrency 4, time scale 1.6 (the 4x L4 screens), both arms in one session.

    .venv/bin/python -I kaggle/e023-step4/build.py && .venv/bin/kaggle kernels push -p kaggle/e023-step4/pool

The setup, pack unpacking, health tick and server restart are the Kaggle notebook b-r3c's cells, taken verbatim
(asserted); TOOLS are tools/ (asserted equal to b-r3c's, so the packs' scorer_env sha matches). Arms run one after
the other (E023 first) on the same task list and share the model server when their serving commands match.
E023's own wall-clock gates scale with the time scale like the harness cap does (alt_state TIME_SCALE default 1.6 in
this copy, ALT_TIME_SCALE in the env), and its state dirs go to /kaggle/working/alt_live and are kept (candidates for
the analysis and Step 5); nothing else in either bundle changes. Both arms: --keep-text --log-requests
--skip-canaries (training-pool tasks only; no dev or eval task here). Output: step4-pool.tgz (student/<arm>/,
alt_state/, logs) and step4-pool-summary.json (per arm, paired counts, durations raw and / time scale).
The dev (31) + eval (87) part is kaggle/ab-run (E023-alternative E019-verify-tests --concurrency 4 --time-scale 1.6).
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--scale", type=float, default=1.6)
ap.add_argument("--hours", type=float, default=8.0, help="no new task after this many hours (the second arm too)")
a = ap.parse_args()
ARM_ORDER = ["E023-alternative", "E019-verify-tests"]
PACKS = ["ozdogant/pool-env-pack-s1", "ozdogant/pool-env-pack-s2"]

# --- the task list: held-out half of Step 2, valid in packs s1 + s2, never a dev/eval/invalid task
step2 = {json.loads(l)["iid"]: json.loads(l)["half"]
         for l in (ROOT / "eval/results/E023-alternative/step2-v2/step2-tasks.jsonl").read_text().splitlines() if l.strip()}
s12 = [l.split()[0] for l in (ROOT / "data/dagger/ids.txt").read_text().splitlines() if l.strip()]
banned = set()
for n in ("dev.txt", "eval.txt", "invalid.txt"):
    banned |= {l.split()[0] for l in (ROOT / "eval" / n).read_text().splitlines() if l.strip() and not l.startswith("#")}
IDS = sorted(i for i in s12 if step2.get(i) == "heldout")
assert len(IDS) == 75 and not banned & set(IDS), (len(IDS), banned & set(IDS))

# --- verbatim pieces of the Kaggle b-r3c notebook
_nb = json.loads((ROOT / "kaggle/b-r3c/notebook.ipynb").read_text())
k = ["".join(x["source"]) for x in _nb["cells"]]
assert [x["cell_type"] for x in _nb["cells"]] == ["markdown", "code", "code", "code", "code"]
c1 = k[1].split("\n")
assert c1[0].startswith("HOURS") and c1[1].startswith("CONCURRENCY") and c1[2].startswith("TIME_SCALE")
assert "gpus.count('L4') == 4" in k[1]
setup = "\n".join([f"HOURS = {a.hours}", f"CONCURRENCY = {a.concurrency}", f"TIME_SCALE = {a.scale}"] + c1[3:])
h = k[2].split("\n")
TOOLS = ast.literal_eval(h[0][len("TOOLS = "):])
now = {n: (ROOT / "tools" / n).read_text() for n in TOOLS}
assert now == TOOLS, "tools/ differ from the b-r3c TOOLS the packs were used with"
body = "\n".join(h[9:])
_a, _b = body.index("sys.path.insert(0, str(W))"), body.index("if HINTS:")
packs_seg = body[_a:_b].rstrip()
for must in ("own_sha = scorer_env.run_env()['scorer_env_sha']", "tf.extractall('/', filter='fully_trusted')",
             "os.symlink(DATA / 'wheels', POOL / 'wheels')", "RUN_IDS = [i for i in IDS if i in valid and i in tasks]",
             "(W / 'pool-ids.txt').write_text", "status = scorer_env.prepare(POOL, RUN_IDS)"):
    assert packs_seg.count(must) == 1, must
r3 = k[3]
tick = r3[r3.index("t, checked = time.time(), False"):r3.index("def restart():")]
assert "def tick(o, p):" in tick and "CANARY" in tick


def bundle(exp: str, alt: bool) -> dict:
    d = ROOT / "experiments" / exp / "bundle"
    assert not (ROOT / "experiments" / exp / "adapter-source.json").exists(), f"{exp}: base E4B only here"
    out = {}
    for p in sorted(d.rglob("*")):
        rel = p.relative_to(d)
        if not p.is_file() or "__pycache__" in p.parts or "adapters" in rel.parts:
            continue
        t = p.read_text()
        if alt and p.name == "alt_state.py":
            old = 'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "1.0"))'
            assert t.count(old) == 1 and t.count('STATE_ROOT = ""\n') == 1
            t = t.replace(old, f'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "{a.scale}"))')
            t = t.replace('STATE_ROOT = ""\n', 'STATE_ROOT = "/kaggle/working/alt_live"  # Step 4 pool: kept for analysis\n')
        out[str(rel)] = t
    assert "agent.yaml" in out and "adapter" not in out["agent.yaml"]
    return out


ARMS = {"E023-alternative": bundle("E023-alternative", True), "E019-verify-tests": bundle("E019-verify-tests", False)}
assert sum(r.endswith("alt_state.py") for r in ARMS["E023-alternative"]) == 2
PROVENANCE = {"kind": "E023 Step 4 pool A/B", "arms": ARM_ORDER, "packs": PACKS, "tasks": len(IDS),
              "task_source": "Step 2 held-out half, valid in packs s1+s2", "concurrency": a.concurrency,
              "time_scale": a.scale, "hours": a.hours, "machine": "Kaggle 4x L4",
              "e023_changes_in_this_copy": "alt_state TIME_SCALE default = time scale; STATE_ROOT /kaggle/working/alt_live"}

write = "\n".join(["TOOLS = " + repr(TOOLS), "ARMS = " + repr(ARMS), "ARM_ORDER = " + repr(ARM_ORDER),
                   "IDS = " + repr(IDS), "PROVENANCE = " + repr(PROVENANCE), r'''import tarfile
for n, src in TOOLS.items(): (W / n).write_text(src)
BUNDLES = {}
for arm, files in ARMS.items():
    b = BUNDLES[arm] = W / f'bundle-{arm}'
    for rel, src in files.items():
        (b / rel).parent.mkdir(parents=True, exist_ok=True); (b / rel).write_text(src)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_STORED) as zf:
        for path in sorted(b.rglob('*')):
            if path.is_file():
                info = zipfile.ZipInfo(path.relative_to(b).as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
                info.external_attr = 0o644 << 16
                zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_STORED)
    PROVENANCE.setdefault('bundle_sha256', {})[arm] = hashlib.sha256(buf.getvalue()).hexdigest()
    print(arm, 'bundle sha256', PROVENANCE['bundle_sha256'][arm], flush=True)''', packs_seg,
                   "print('tasks to run', len(RUN_IDS), 'of', len(IDS), '| not valid in the packs:', "
                   "sorted(set(IDS) - set(RUN_IDS)), flush=True)",
                   "(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))"])

run = r'''import agent_eval as ae, functools, tempfile
from importlib.metadata import version
server, server_cmd, server_info = None, None, None
def ensure_server(arm):  # shared across arms when the serving command matches (as kaggle/ab-run)
    global server, server_cmd, server_info
    cmd = ae.vllm_server(BUNDLES[arm], MODEL_PATH)[0].build_cmd()
    if server is not None and cmd == server_cmd:
        (W / f'server_info-{arm}.json').write_text(json.dumps({**server_info, 'reused': True}, indent=1))
        return
    if server is not None:
        shutil.copy(server.log_path, W / f'vllm-before-{arm}.log'); server.stop(); time.sleep(20)
    server, startup_s, server_cmd = ae.serve(BUNDLES[arm], MODEL_PATH)
    server_info = {'vllm_cmd': server_cmd, 'startup_s': round(startup_s), 'vllm_version': version('vllm'),
                   'log': server.log_path, 'started_for': arm}
    (W / f'server_info-{arm}.json').write_text(json.dumps(server_info, indent=1))
    print(arm, 'server up in', round(startup_s), 's', flush=True)
''' + tick + r'''def restart(arm):  # after a model-server hang (agent_eval watchdog): diagnostics kept, every vLLM process killed, fresh server
    global server, server_cmd, server_info
    k = len(list(W.glob('vllm-hang*.log'))) + 1
    shutil.copy(server.log_path, W / f'vllm-hang{k}.log')
    print('kill_vllm', json.dumps(ae.kill_vllm(server)), flush=True)
    server.stop()
    server, s, server_cmd = ae.serve(BUNDLES[arm], MODEL_PATH)
    server_info = {'vllm_cmd': server_cmd, 'startup_s': round(s), 'vllm_version': version('vllm'),
                   'log': server.log_path, 'started_for': arm, 'restart': k}
    (W / f'server_info-{arm}.json').write_text(json.dumps(server_info, indent=1))
    PROVENANCE.setdefault('server_restarts', []).append({'arm': arm, 'at_h': round((time.time() - T0) / 3600, 2), 'startup_s': round(s)})
    print(f'server restarted in {s:.0f} s', flush=True)
def grab_state(arm):  # E023's per-task state dirs (alt_<hash>) wherever they ended up
    dst = W / 'alt_state' / arm
    found = sorted({d for pat in (str(W / 'alt_live') + '/alt_*', '/tmp/alt_*', '/tmp/*/alt_*', '/tmp/*/*/alt_*', tempfile.gettempdir() + '/alt_*')
                    for d in glob.glob(pat) if os.path.isdir(d)})
    for d in found:
        shutil.copytree(d, dst / Path(d).name, dirs_exist_ok=True)
        shutil.rmtree(d, ignore_errors=True)
    return len(found)
grab_state('_leftover')
for ARM in ARM_ORDER:
    ensure_server(ARM)
    t, checked = time.time(), False  # tick: progress since this arm started; the request-log canary once per arm
    OUT = W / 'student' / ARM
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(BUNDLES[ARM]), '--data', str(POOL),
            '--model-path', str(MODEL_PATH), '--split', 'pool', '--deadline', str(DEADLINE),
            '--server-info', str(W / f'server_info-{ARM}.json'), '--concurrency', str(CONCURRENCY), '--time-scale', str(TIME_SCALE),
            '--keep-text', '--log-requests', '--skip-canaries']
    try:
        rc = ae.run_guarded(argv, OUT, W / 'pool-ids.txt', W / f'run-{ARM}.log', functools.partial(restart, ARM), DEADLINE,
                            tick=tick, every=240, cwd=str(W),
                            env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'ALT_TIME_SCALE': str(TIME_SCALE)})
    except BaseException as e:  # a crashed arm still leaves its logs; the other arm still runs
        rc = f'{type(e).__name__}: {e}'[:300]
    n = grab_state(ARM)
    PROVENANCE.setdefault('arms_rc', {})[ARM] = rc
    print(f'ARM {ARM}: rc {rc}, state dirs copied {n}, at {(time.time() - T0) / 3600:.2f} h', flush=True)
    print(open(W / f'run-{ARM}.log').read()[-1500:] if (W / f'run-{ARM}.log').exists() else '(no run log)', flush=True)
if server is not None:
    shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))'''

summary = r'''# Summary per arm and paired (pool tasks only); the referee judges from the results files afterwards
import statistics, traceback
from collections import Counter
try:
    R = {}
    for arm in ARM_ORDER:
        f = W / 'student' / arm / 'results.jsonl'
        R[arm] = {json.loads(l)['instance_id']: json.loads(l) for l in open(f)} if f.exists() else {}
    def stats(arm):
        ran = [r for r in R[arm].values() if not r.get('skipped')]
        d = sorted(r['duration_min'] for r in ran)
        ag = sorted(r['agent_min'] / TIME_SCALE + r['setup_min'] for r in ran)  # the agent part scales with call speed
        p95 = lambda v: v[int(round(0.95 * (len(v) - 1)))] if v else None
        return {'rows': len(R[arm]), 'ran': len(ran), 'resolved': sum(bool(r['resolved']) for r in ran),
                'skipped': len(R[arm]) - len(ran), 'ended_by': dict(Counter(r.get('ended_by') for r in ran)),
                'duration_min_mean': round(statistics.mean(d), 2) if d else None, 'duration_min_p95': p95(d),
                'scorer_est_min_mean': round(statistics.mean(ag), 2) if ag else None,
                'scorer_est_min_p95': round(p95(ag), 2) if ag else None,
                'projected_120_tasks_h': round(120 * statistics.mean(ag) / 60, 2) if ag else None}
    S = {'arms': {arm: stats(arm) for arm in ARM_ORDER}}
    a, b = ARM_ORDER
    both = [i for i in RUN_IDS if i in R[a] and i in R[b] and not R[a][i].get('skipped') and not R[b][i].get('skipped')]
    ra, rb = (lambda i: bool(R[a][i]['resolved'])), (lambda i: bool(R[b][i]['resolved']))
    only_a, only_b = sorted(i for i in both if ra(i) and not rb(i)), sorted(i for i in both if rb(i) and not ra(i))
    disc = len(only_a) + len(only_b)
    S['paired'] = {'tasks_both_ran': len(both), 'both_solved': sum(ra(i) and rb(i) for i in both), 'neither': sum(not ra(i) and not rb(i) for i in both),
                   f'only_{a}': only_a, f'only_{b}': only_b, 'discordant': disc,
                   f'{a}_share_of_discordant': round(len(only_a) / disc, 3) if disc else None,
                   'referee_rule_note': 'REAL needs >= 8 discordant pairs and >= 75% won (stats-referee decides)'}
    S['provenance'] = PROVENANCE
except Exception:
    traceback.print_exc()
    S = {'error': traceback.format_exc()[-3000:]}
(W / 'step4-pool-summary.json').write_text(json.dumps(S, indent=1, default=str))
print(json.dumps(S, indent=1, default=str)[:6000])'''

finish = r'''import tarfile
names = [n for n in ('student', 'alt_state', 'provenance.json', 'pool-ids.txt', 'step4-pool-summary.json') if (W / n).exists()]
names += sorted(p.name for p in W.glob('server_info-*.json')) + sorted(p.name for p in W.glob('run-*.log')) + sorted(p.name for p in W.glob('vllm*.log'))
files = [p for n in names for p in ([W / n] if (W / n).is_file() else (W / n).rglob('*')) if p.is_file() and not p.is_symlink()]
with tarfile.open(W / 'step4-pool.tgz', 'w:gz') as tf:  # one archive: the Kaggle output listing is paged
    for n in names:
        tf.add(W / n, arcname=n)
with tarfile.open(W / 'step4-pool.tgz') as tf:
    n_in = sum(1 for m in tf.getmembers() if m.isfile())
if n_in == len(files):  # the archive holds every file: the raw folders (and the unpacked pool data) can go
    for d in ('student', 'alt_state', 'alt_live', 'pool'):
        shutil.rmtree(W / d, ignore_errors=True)
else:
    print(f'archive has {n_in} files, the folders {len(files)}: raw folders kept in the output', flush=True)
print(f'step4-pool.tgz {n_in} files, {(W / "step4-pool.tgz").stat().st_size / 1e6:.1f} MB | session {(time.time() - T0) / 3600:.2f} h', flush=True)'''

cells = [setup, write, run, summary, finish]
for s in cells:
    compile(s, "<cell>", "exec")
md = (f"# e023-step4-pool: E023 Step 4 pool A/B, {' vs '.join(ARM_ORDER)} (base E4B), {len(IDS)} held-out pool "
      f"tasks (packs s1+s2), concurrency {a.concurrency}, time scale {a.scale}\nBuilt by `kaggle/e023-step4/build.py`. "
      "Output: step4-pool.tgz, step4-pool-summary.json.")
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": md}] +
               [{"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None} for s in cells]}
out = ROOT / "kaggle/e023-step4/pool"
out.mkdir(parents=True, exist_ok=True)
(out / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
(out / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/e023-step4-pool", "title": "e023 step4 pool", "code_file": "notebook.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"], "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": PACKS, "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
    "docker_image": json.loads((ROOT / "kaggle/b-r3c/kernel-metadata.json").read_text())["docker_image"],
    "machine_shape": "NvidiaL4"}, indent=2))
print(f"wrote {out}: {len(cells)} code cells, {sum(map(len, cells)) // 1000} kB | tasks {len(IDS)} | "
      f"concurrency {a.concurrency} | scale {a.scale} | hours {a.hours} | E023 sha1 of embedded files "
      f"{hashlib.sha1(json.dumps(ARMS['E023-alternative'], sort_keys=True).encode()).hexdigest()[:10]}")
