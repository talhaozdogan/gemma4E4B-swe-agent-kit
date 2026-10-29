"""Build the scorer_env pack (CPU, internet on): the Python 3.13 sandbox base, the uv-managed CPython it links to and
every repo-month deps environment, tarred with absolute paths for GPU kernels, which cannot enable internet in this
competition. They attach this kernel's output (kernel_sources) and extract it at / before scorer_env.apply().
Embeds tools/scorer_env.py verbatim; pack.json records its sha, which the GPU kernel checks against its own copy."""
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
SCORER_ENV = (ROOT / "tools" / "scorer_env.py").read_text()

build = "\n".join([
    "import glob, json, subprocess, sys, tarfile, time",
    "from pathlib import Path",
    "W = Path('/kaggle/working')",
    "(W / 'scorer_env.py').write_text(" + repr(SCORER_ENV) + ")",
    "sys.path.insert(0, str(W))",
    "import scorer_env",
    r'''DATA = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl', recursive=True))[0]).parent
t0 = time.time(); scorer_env.build_base(DATA); print(f'base ready in {time.time() - t0:.0f} s')
t0 = time.time(); status = scorer_env.prepare(DATA)
print(f'deps environments ({time.time() - t0:.0f} s):', status)
failed = [k for k, v in status.items() if v != 'ok']
for k in failed: print('FAILED', k, (scorer_env.DEPS_CACHE / k / 'failed.json').read_text()[-1500:])
assert not failed, failed
uv_python = Path(subprocess.run([scorer_env._uv(), 'python', 'dir'], capture_output=True, text=True, check=True).stdout.strip())
paths = [scorer_env.BASE, scorer_env.DEPS_CACHE, uv_python]
print('packing', paths, 'base python ->', (scorer_env.BASE / 'bin' / 'python3').resolve())
with tarfile.open(W / 'scorer-env.tar.gz', 'w:gz', compresslevel=3) as tf:
    for p in paths:
        tf.add(str(p), arcname=str(p).lstrip('/'))
import hashlib
src = (W / 'scorer_env.py').read_bytes()  # run_env() would also want the harness wheels, not installed here
env = {'scorer_env_sha': hashlib.sha1(b'blob %d\0' % len(src) + src).hexdigest(),
       'sandbox_python': (scorer_env.BASE / '.ready').read_text().strip(), 'deps_envs': sorted(status)}
(W / 'pack.json').write_text(json.dumps({**env, 'paths': [str(p) for p in paths], 'built': time.strftime('%Y-%m-%d %H:%M UTC', time.gmtime()),
                                         'bytes': (W / 'scorer-env.tar.gz').stat().st_size}, indent=1))
print((W / 'pack.json').read_text())''',
])

cells = ["# scorer_env pack\nPrebuilt scorer-like sandbox environments for offline GPU kernels. Built by `kaggle/scorer-env-pack/build.py`.", build]
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "scorer-env-pack.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/scorer-env-pack", "title": "scorer env pack",
    "code_file": "scorer-env-pack.ipynb", "language": "python", "kernel_type": "notebook", "is_private": True,
    "enable_gpu": False, "enable_tpu": False, "enable_internet": True, "dataset_sources": [],
    "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": [], "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}, indent=2))
print("wrote", HERE)
