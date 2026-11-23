"""Build the training-pool env pack (CPU, internet on, no GPU quota):
`python kaggle/pool-env-pack/build.py --ids data/dagger/ids.txt [--shard I/N]` -> kaggle/pool-env-pack[-sI]/.

DAgger rollouts (kaggle/dagger-rollout) run E4B on training-pool tasks in 4xL4 sessions, which have no internet in
this competition, so the pool tasks and their deps environments are built here, the way the paid teacher runs had
them: the pool-validity cells (competition layout from data/pool/candidates.jsonl, deps environments as of the task
date with FALLBACK 1 and BUILD_REQUIRES 1, parallel builds as in kaggle/teacher-pilot), then one gold pass per task.
Valid = deps env built and gold resolves. Output:
  pool-env.tar.gz  scorer_env BASE, the uv CPython it links to and the valid tasks' deps envs (absolute paths;
                   the GPU kernel extracts it at /)
  pool-data.tar    pool/tasks.jsonl (valid tasks only) + pool/snapshots/<iid>.tgz
  pack.json        scorer_env sha (the GPU kernel checks its own copy), valid ids, deps keys, sizes
--shard I/N splits the ids by whole repos (balanced by task count) so N CPU sessions build at once; the GPU kernel
attaches every shard. No training data and no teacher here."""
import argparse
import hashlib
import json
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--ids", type=Path, required=True)
ap.add_argument("--shard", help="I/N: this kernel's share of the ids (whole repos)")
ap.add_argument("--env-workers", type=int, default=6)
ap.add_argument("--full-check", action="store_true",
                help="new, unvalidated tasks: keep pool-validity's full rule (gold twice, empty fails, gold <= 120 s, "
                     "concurrency 2 for honest timings) instead of the single gold pass for pre-validated ids")
ap.add_argument("--name", default="pool-env-pack", help="kernel name prefix (a new pack must not overwrite the "
                "kernels other notebooks attach: pool-env-pack-s1/-s2)")
a = ap.parse_args()

ids = [l.split()[0] for l in a.ids.read_text().splitlines() if l.strip()]
banned = set()
for n in ("dev.txt", "eval.txt", "invalid.txt"):
    banned |= {l.split()[0] for l in (ROOT / "eval" / n).read_text().splitlines() if l.strip() and not l.startswith("#")}
assert not banned & set(ids), "dev/eval task in the pool ids"
kernel, ids_path = a.name, a.ids
if a.shard:
    si, sn = map(int, a.shard.split("/"))
    assert 1 <= si <= sn, a.shard
    cand = {c["instance_id"]: c for c in map(json.loads, open(ROOT / "data" / "pool" / "candidates.jsonl"))}
    groups = {}
    for x in ids:  # whole repos per shard (as kaggle/teacher-pilot): a repo's deps envs are built once
        groups.setdefault(cand[x]["repo"], []).append(x)
    load, pick = [0] * sn, [set() for _ in range(sn)]
    for r in sorted(groups, key=lambda r: (-len(groups[r]), hashlib.sha256(r.encode()).hexdigest())):
        j = min(range(sn), key=lambda j: (load[j], j))
        pick[j] |= set(groups[r])
        load[j] += len(groups[r])
    ids_path = a.ids.parent / f"pack-shard-{si}of{sn}.txt"
    ids_path.write_text("".join(x + "\n" for x in ids if x in pick[si - 1]))
    kernel = f"{a.name}-s{si}"
HERE = ROOT / "kaggle" / kernel

# The pool-validity cells for exactly these ids: fallback 1, source pool, build requires 1 (as the paid teacher runs)
argv = sys.argv
sys.argv = ["build.py", "0", "0", "0", "1", "pool", "1", str(ids_path.resolve())]
PV = runpy.run_path(str(ROOT / "kaggle" / "pool-validity" / "build.py"), run_name="pool_validity_cells")
sys.argv = argv
serial = "t0 = time.time(); status = scorer_env.prepare(POOL)"
assert PV["envs"].count(serial) == 1
envs = PV["envs"].replace(serial, f'''from concurrent.futures import ThreadPoolExecutor
_tasks = [json.loads(l) for l in open(POOL / 'tasks.jsonl')]
_keys = sorted({{(t['repo'], t['created_at'][:7]) for t in _tasks}})
def _build(k):  # one repo's unexpected error must not stop the other builds
    try:
        return scorer_env.build_deps_env(POOL, *k)
    except Exception as e:
        print('deps build error', k, type(e).__name__, str(e)[:300], flush=True)
        return scorer_env.DEPS_CACHE / scorer_env.deps_key(*k)
t0 = time.time()
with ThreadPoolExecutor({a.env_workers}) as ex:  # build_deps_env locks per key and builds in its own temp dir
    _dirs = list(ex.map(_build, _keys))
status = {{d.name: 'ok' if (d / 'meta.json').exists() else 'FAILED' for d in _dirs}}''')
run, summarize = PV["run"], PV["summarize"]
for old, new in [] if a.full_check else [("for mode in ['gold', 'empty', 'gold2']:", "for mode in ['gold']:  # these tasks passed gold/empty/gold2 before"),
                 ("'--concurrency', '2'", "'--concurrency', '6'")]:
    assert run.count(old) == 1, old
    run = run.replace(old, new)
for old, new in [] if a.full_check else [("bool(g.get('resolved')) and bool(g2.get('resolved')) and e.get('resolved') is False",
                  "bool(g.get('resolved'))"),
                 ("'flaky': bool(g.get('resolved')) != bool(g2.get('resolved')),", "'flaky': False,")]:
    assert summarize.count(old) == 1, old
    summarize = summarize.replace(old, new)

pack = r'''import hashlib, tarfile
W = Path('/kaggle/working')
valid = [r['instance_id'] for r in rows if r['valid']]
tasks = [t for t in map(json.loads, open(POOL / 'tasks.jsonl')) if t['instance_id'] in set(valid)]
keys = sorted({scorer_env.deps_key(t['repo'], t['created_at']) for t in tasks})
assert all((scorer_env.DEPS_CACHE / k / 'meta.json').exists() for k in keys), 'a valid task without its deps env'
uv_python = Path(subprocess.run([scorer_env._uv(), 'python', 'dir'], capture_output=True, text=True, check=True).stdout.strip())
def du(p):
    return sum(f.stat().st_size for f in Path(p).rglob('*') if f.is_file() and not f.is_symlink())
sizes = {'base': du(scorer_env.BASE), 'uv_python': du(uv_python), 'deps': {k: du(scorer_env.DEPS_CACHE / k) for k in keys}}
print('bytes before compression: base', sizes['base'], 'uv', sizes['uv_python'], 'deps', sum(sizes['deps'].values()),
      '| largest deps', sorted(sizes['deps'].items(), key=lambda kv: -kv[1])[:5], flush=True)
t = time.time()
with tarfile.open(W / 'pool-env.tar.gz', 'w:gz', compresslevel=3) as tf:
    for p in [scorer_env.BASE, uv_python] + [scorer_env.DEPS_CACHE / k for k in keys]:
        tf.add(str(p), arcname=str(p).lstrip('/'))
with tarfile.open(W / 'pool-data.tar', 'w') as tf:  # snapshots are .tgz already
    (W / 'tasks.valid.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in tasks))
    tf.add(str(W / 'tasks.valid.jsonl'), arcname='pool/tasks.jsonl')
    for x in tasks:
        tf.add(str(POOL / 'snapshots' / f"{x['instance_id']}.tgz"), arcname=f"pool/snapshots/{x['instance_id']}.tgz")
src = (W / 'scorer_env.py').read_bytes()
info = {'scorer_env_sha': hashlib.sha1(b'blob %d\0' % len(src) + src).hexdigest(),
        'sandbox_python': (scorer_env.BASE / '.ready').read_text().strip(),
        'env_flags': {'SCORER_FALLBACK_LATEST': os.environ.get('SCORER_FALLBACK_LATEST'),
                      'SCORER_BUILD_REQUIRES': os.environ.get('SCORER_BUILD_REQUIRES')},
        'valid_ids': valid, 'invalid_ids': [r['instance_id'] for r in rows if not r['valid']], 'deps_keys': keys,
        'paths': [str(scorer_env.BASE), str(uv_python), str(scorer_env.DEPS_CACHE)],
        'bytes': {'pool-env.tar.gz': (W / 'pool-env.tar.gz').stat().st_size, 'pool-data.tar': (W / 'pool-data.tar').stat().st_size},
        'built': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()), 'pack_s': round(time.time() - t)}
(W / 'pack.json').write_text(json.dumps(info, indent=1))
print(json.dumps({k: v for k, v in info.items() if k not in ('valid_ids', 'deps_keys')}, indent=1))
print('valid', len(valid), 'of', len(rows), '| deps envs', len(keys))
for d in ['cal', 'deps-meta']:  # one archive per folder (paged output listing), as kaggle/teacher-pilot
    if (W / d).is_dir():
        with tarfile.open(W / f'{d}.tgz', 'w:gz') as tf: tf.add(W / d, arcname=d)
        shutil.rmtree(W / d)
shutil.rmtree(POOL, ignore_errors=True); (W / 'tasks.valid.jsonl').unlink()
assert valid, 'no valid task'
assert info['bytes']['pool-env.tar.gz'] + info['bytes']['pool-data.tar'] < 19e9, 'output over the 20 GB limit'
'''

cells = [f"# {kernel}\nTraining-pool tasks + deps environments for offline DAgger rollouts (kaggle/dagger-rollout). "
         "Built by `kaggle/pool-env-pack/build.py`. No training data.",
         "import time\nT_START = time.time()", PV["install"], PV["convert"], envs, run, summarize, pack]
HERE.mkdir(parents=True, exist_ok=True)
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
meta = json.loads((ROOT / "kaggle" / "calibration" / "kernel-metadata.json").read_text())
meta.update({"id": f"ozdogant/{kernel}", "title": kernel.replace("-", " "), "code_file": "notebook.ipynb",
             "is_private": True})
assert meta.get("enable_internet") and not meta.get("enable_gpu"), meta
(HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", HERE, "| tasks", len(PV["POOL_SEL"]))
