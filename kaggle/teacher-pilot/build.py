"""Build the teacher-pilot notebook (CPU, internet on, no GPU quota):
`python kaggle/teacher-pilot/build.py [--ids data/pool/select/ids.txt | --n 200 --seed 3] [--bundle ...] [--key-from-env VAR]`.
--ids = an explicit task list from training/pool/select.py (quality filters; its card.json goes into provenance);
without it, N tasks are sampled one per repo from data/pool/candidates.jsonl.

Training data, not evaluation: N training-pool tasks (one per repo, from data/pool/candidates.jsonl; the 4 dev/eval repos
are excluded upstream) go through the pool-validity steps (kaggle/pool-validity/build.py: competition layout, deps
environments as of the task date, gold and empty patches through the official Evaluator; deps builds run in parallel
here), and every valid task (gold resolves, empty does not) is then run once by the teacher inside the competition
harness with the given bundle (tools/agent_eval.py --teacher-base: same tools, skills, prompts and call cap as E4B;
wall clock scaled for API latency). Output per task: ATIF trace, every LLM request and response (teacher/pool-s0/requests/: the exact
context of each call after compaction), patch, resolved flag, plus provenance.json (teacher,
bundle sha256, git commit, sources and licences). The API key is embedded at push time from VAR (private kernel, never
printed; agent_eval removes it from the environment before any sandbox starts); without it the notebook expects the
Kaggle secret DEEP_SEEK_API_KEY. Rebuild without the key right after the push. Writes kaggle/teacher-pilot/."""
import argparse
import hashlib
import json
import os
import runpy
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=200, help="pool tasks to convert and validate (about half are valid)")
ap.add_argument("--min-year", type=int, default=2022)
ap.add_argument("--seed", type=int, default=3)
ap.add_argument("--bundle", default="E014-check-patch-skill")  # the bundle we ship: trajectories match its tools and skills
ap.add_argument("--teacher-model", default="deepseek-v4-pro")
ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
ap.add_argument("--time-scale", type=float, default=5.0)
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--env-workers", type=int, default=6)
ap.add_argument("--hours", type=float, default=11.0, help="no new teacher task after this many hours of the session")
ap.add_argument("--ids", type=Path, help="instance ids (training/pool/select.py ids.txt)")
ap.add_argument("--key-from-env")
ap.add_argument("--secret", default="DEEP_SEEK_API_KEY")
ap.add_argument("--kernel", default="teacher-pilot", help="kernel slug; another slug (e.g. pool-validity-b2) builds a "
                "validity-only run in kaggle/<slug>/ and leaves the teacher-pilot kernel free")
a = ap.parse_args()
HERE = ROOT / "kaggle" / a.kernel
assert a.kernel == "teacher-pilot" or not a.key_from_env, "a key goes only into the teacher-pilot kernel"

# The pool-validity cells (install, convert, envs, run, summarize) for N pool tasks, fallback 1, build requires 1 (v7)
argv = sys.argv
sys.argv = ["build.py", str(a.n), str(a.min_year), str(a.seed), "1", "pool", "1"] + ([str(a.ids.resolve())] if a.ids else [])
PV = runpy.run_path(str(ROOT / "kaggle" / "pool-validity" / "build.py"), run_name="pool_validity_cells")
sys.argv = argv
serial = "t0 = time.time(); status = scorer_env.prepare(POOL)"
assert PV["envs"].count(serial) == 1
envs = PV["envs"].replace(serial, f'''from concurrent.futures import ThreadPoolExecutor
_tasks = [json.loads(l) for l in open(POOL / 'tasks.jsonl')]
_keys = sorted({{(t['repo'], t['created_at'][:7]) for t in _tasks}})
def _build(k):  # one repo's unexpected error must not stop the other builds (v1 lost 1.8 h that way)
    try:
        return scorer_env.build_deps_env(POOL, *k)
    except Exception as e:
        print('deps build error', k, type(e).__name__, str(e)[:300], flush=True)
        return scorer_env.DEPS_CACHE / scorer_env.deps_key(*k)
t0 = time.time()
with ThreadPoolExecutor({a.env_workers}) as ex:  # build_deps_env locks per key and builds in its own temp dir
    _dirs = list(ex.map(_build, _keys))
status = {{d.name: 'ok' if (d / 'meta.json').exists() else 'FAILED' for d in _dirs}}''')

BUNDLE = ROOT / "experiments" / a.bundle / "bundle"
BUNDLE_FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}
bundle_sha = hashlib.sha256("".join(f"{k}\0{v}\0" for k, v in sorted(BUNDLE_FILES.items())).encode()).hexdigest()
AGENT_EVAL = (ROOT / "tools" / "agent_eval.py").read_text()
commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
if subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, capture_output=True,
                  text=True).stdout.strip():
    commit += "-dirty"  # uncommitted changes are in the notebook; commit before the real run
PROVENANCE = {"kind": "teacher trajectories (training data)", "teacher_model": a.teacher_model, "api_base": a.api_base,
              "harness_bundle": a.bundle, "bundle_sha256_of_files": bundle_sha, "git_commit": commit,
              "built_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "task_sources": ["nebius/SWE-rebench filtered (cc-by-4.0)", "nebius/SWE-rebench-V2 train (cc-by-4.0)"],
              "statements": "training/pool/statements.py (PR title + body, dev format)",
              "selection": ({"ids_file": str(a.ids), "n": len(PV["POOL_SEL"]),
                             "ids_sha256": hashlib.sha256(a.ids.read_bytes()).hexdigest()[:16],
                             "select_card": json.loads((a.ids.parent / "card.json").read_text())
                             if (a.ids.parent / "card.json").exists() else None,
                             "validity": "gold resolves twice, empty fails, gold verification <= 120 s"}
                            if a.ids else {"n": a.n, "min_year": a.min_year, "seed": a.seed, "one_per_repo": True}),
              "budget": {"time_scale": a.time_scale, "concurrency": a.concurrency}}
if a.key_from_env:
    _k = os.environ.get(a.key_from_env) or os.environ.get("DEEPSEEK_API_KEY")
    assert _k, f"{a.key_from_env} not set"
    KEY_LINE = f"os.environ['TEACHER_API_KEY'] = {_k!r}  # private kernel; never printed"
elif a.kernel != "teacher-pilot":  # validity-only kernel: no secret lookup, so the teacher step can never start
    KEY_LINE = "os.environ.pop('TEACHER_API_KEY', None); print('validity-only run: the teacher step is skipped')"
else:
    KEY_LINE = (f"from kaggle_secrets import UserSecretsClient\ntry:\n"
                f"    os.environ['TEACHER_API_KEY'] = UserSecretsClient().get_secret({a.secret!r})  # never printed\n"
                f"except Exception as e:\n    print('dry run: no API key ({{}}), the teacher step is skipped'"
                f".format(type(e).__name__))")

teacher = "\n".join([
    "AGENT_EVAL = " + repr(AGENT_EVAL),
    "BUNDLE_FILES = " + repr(BUNDLE_FILES),
    "PROVENANCE = " + repr(PROVENANCE),
    f'''import urllib.request
W = Path('/kaggle/working')
(W / 'agent_eval.py').write_text(AGENT_EVAL)
for rel, src in BUNDLE_FILES.items():
    p = W / 'bundle' / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(src)
valid = [r['instance_id'] for r in rows if r['valid']]
(W / 'valid.txt').write_text(''.join(i + '\\n' for i in valid))
PROVENANCE['valid_tasks'] = len(valid)
(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1))
print('valid pool tasks for the teacher:', len(valid))
API = {a.api_base!r}
{KEY_LINE}
if os.environ.get('TEACHER_API_KEY'):
  req = urllib.request.Request(API + '/chat/completions', method='POST', headers={{
      'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['TEACHER_API_KEY']}},
      data=json.dumps({{'model': {a.teacher_model!r}, 'messages': [{{'role': 'user', 'content': 'Reply: ok'}}],
                       'max_tokens': 200}}).encode())
  print('teacher reachable:', 'choices' in json.loads(urllib.request.urlopen(req, timeout=120).read()))
  deadline = T_START + {a.hours} * 3600
  p = subprocess.run([sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(W / 'bundle'), '--data', str(POOL),
                      '--ids', str(W / 'valid.txt'), '--split', 'pool', '--out', str(W / 'teacher' / 'pool-s0'),
                      '--keep-text', '--log-requests', '--concurrency', '{a.concurrency}', '--time-scale', '{a.time_scale}',
                      '--teacher-base', API, '--teacher-model', {a.teacher_model!r}, '--skip-canaries',
                      '--deadline', str(deadline)], capture_output=True, text=True, env=dict(os.environ))
  print(p.stdout[-8000:]); print(p.stderr[-6000:])
  assert p.returncode == 0''',
])

cleanup = r'''import shutil, tarfile
shutil.rmtree(POOL / 'snapshots', ignore_errors=True)  # keep the output small; tasks.jsonl has base_commit and repo
W = Path('/kaggle/working')
# One archive per folder: the output listing is paged (20 files per request by default), and ~800 loose logs got
# `kernels output` rate-limited for hours (Nov 16-18). A folder is removed only after its archive reads back whole.
for d in ['teacher', 'cal', 'deps-meta', 'bundle']:
    src = W / d
    if not src.is_dir():
        continue
    files = [p for p in src.rglob('*') if p.is_file()]
    with tarfile.open(W / f'{d}.tgz', 'w:gz') as tf:
        tf.add(src, arcname=d)
    with tarfile.open(W / f'{d}.tgz') as tf:
        n = sum(1 for m in tf.getmembers() if m.isfile())
    assert n == len(files), (d, n, len(files))
    shutil.rmtree(src)
    print(f'{d}.tgz: {n} files, {(W / f"{d}.tgz").stat().st_size / 1e6:.1f} MB')
print('output kept: pool/tasks.jsonl, pool-validity.csv, valid.txt, provenance.json, *.log, teacher.tgz, cal.tgz, '
      'deps-meta.tgz, bundle.tgz')'''

cells = [f"# teacher pilot\nTraining-pool tasks -> validity (gold/empty) -> one {a.teacher_model} run per valid task in "
         f"the {a.bundle} harness. Training data with provenance; no dev or eval task.",
         "import time\nT_START = time.time()",
         PV["install"], PV["convert"], envs, PV["run"], PV["summarize"], teacher, cleanup]
HERE.mkdir(parents=True, exist_ok=True)
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "teacher-pilot.ipynb").write_text(json.dumps(nb, indent=1))
meta = json.loads((ROOT / "kaggle" / "calibration" / "kernel-metadata.json").read_text())
meta.update({"id": f"ozdogant/{a.kernel}", "title": a.kernel.replace("-", " "), "code_file": "teacher-pilot.ipynb",
             "is_private": True})
assert meta.get("enable_internet") and not meta.get("enable_gpu"), meta
(HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", HERE, "| tasks", len(PV["POOL_SEL"]), "| bundle", a.bundle, bundle_sha[:12], "| key embedded" if a.key_from_env else "| no key")
