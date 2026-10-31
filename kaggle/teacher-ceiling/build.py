"""Build the harness-ceiling notebook (CPU, no GPU quota): `python kaggle/teacher-ceiling/build.py BUNDLE_ID
[--time-scale X]`.

Diagnostic, not training data: the 31 dev tasks (eval/dev.txt) in scorer-like sandboxes (scorer-env-pack kernel), run by
tools/agent_eval.py with the bundle experiments/<BUNDLE_ID>/bundle unchanged except that its model alias is served by an
open-weight teacher (deepseek-v4-pro). The API key comes from a Kaggle secret (DEEP_SEEK_API_KEY) that the user attaches
to this notebook in the editor (Add-ons > Secrets); it is read at run time and never written to code or output. Same
tools, skills, prompts, call cap; the wall-clock cap is scaled for API latency. Writes kaggle/teacher-ceiling/ (kernel ozdogant/teacher-ceiling)."""
import argparse
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = ROOT / "kaggle" / "teacher-ceiling"
ap = argparse.ArgumentParser()
ap.add_argument("bundle_id")
ap.add_argument("--secret", default="DEEP_SEEK_API_KEY")
ap.add_argument("--api-base", default="https://api.deepseek.com/v1")
ap.add_argument("--key-from-env", help="embed the key from this environment variable (private kernel; never printed); "
                                       "rebuild without it right after the push")
ap.add_argument("--time-scale", type=float, default=5.0)
ap.add_argument("--bundle-dir", help="bundle path (default experiments/BUNDLE_ID/bundle); BUNDLE_ID is then a label")
ap.add_argument("--slug", default="teacher-ceiling", help="kernel slug; the notebook goes to kaggle/<slug>/")
ap.add_argument("--concurrency", type=int, default=4)
ap.add_argument("--teacher-model", default="deepseek-v4-pro")
a = ap.parse_args()

BUNDLE = Path(a.bundle_dir) if a.bundle_dir else ROOT / "experiments" / a.bundle_id / "bundle"
HERE = ROOT / "kaggle" / a.slug
PACK_SCORER_ENV_REF = "dd1d160"  # the scorer-env-pack kernel's scorer_env.py (kaggle/ab-run/build.py)
TOOLS = {"agent_eval.py": (ROOT / "tools" / "agent_eval.py").read_text(),
         "scorer_env.py": subprocess.run(["git", "show", f"{PACK_SCORER_ENV_REF}:tools/scorer_env.py"], cwd=ROOT,
                                         capture_output=True, text=True, check=True).stdout}
BUNDLE_FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}
CAL = (ROOT / "kaggle" / "calibration" / "build.py").read_text()
INSTALL = CAL.split("install = r\'\'\'", 1)[1].split("\'\'\'", 1)[0]  # the CPU notebooks' wheelhouse install
DEV = (ROOT / "eval" / "dev.txt").read_text()

import os as _os
if a.key_from_env:
    _k = _os.environ.get(a.key_from_env) or _os.environ.get("DEEPSEEK_API_KEY")
    assert _k, f"{a.key_from_env} not set"
    KEY_LINE = f"os.environ['TEACHER_API_KEY'] = {_k!r}  # private kernel; never printed"
else:
    KEY_LINE = (f"try:\n    os.environ['TEACHER_API_KEY'] = UserSecretsClient().get_secret({a.secret!r})  # never printed\n"
                f"except Exception as e:\n    raise SystemExit(f'attach the Kaggle secret {a.secret}: {{type(e).__name__}}')")
cells = [
    f"# teacher ceiling\nHarness ceiling on the dev tasks: bundle {a.bundle_id} served by {a.teacher_model} "
    f"(diagnostic, not training data). Needs the Kaggle secret {a.secret} attached to this notebook.",
    INSTALL + "\nimport json, tarfile, time\nW = Path('/kaggle/working')",
    "\n".join([
        "TOOLS = " + repr(TOOLS),
        "BUNDLE_FILES = " + repr(BUNDLE_FILES),
        "DEV = " + repr(DEV),
        r'''for n, src in TOOLS.items(): (W / n).write_text(src)
for rel, src in BUNDLE_FILES.items():
    p = W / 'bundle' / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(src)
(W / 'dev.txt').write_text(DEV)
sys.path.insert(0, str(W))
import scorer_env
pack = Path(sorted(glob.glob('/kaggle/input/**/scorer-env.tar.gz', recursive=True))[0])
pack_info = json.loads((pack.parent / 'pack.json').read_text())
assert pack_info['scorer_env_sha'] == scorer_env.run_env()['scorer_env_sha'], 'pack built from a different scorer_env.py'
with tarfile.open(pack) as tf:
    tf.extractall('/', filter='fully_trusted')
print('pack ok')''']),
    f'''import urllib.request
from kaggle_secrets import UserSecretsClient
RELAY = {a.api_base!r}
{KEY_LINE}
req = urllib.request.Request(RELAY + '/chat/completions', method='POST', headers={{
    'Content-Type': 'application/json', 'Authorization': 'Bearer ' + os.environ['TEACHER_API_KEY']}},
    data=json.dumps({{'model': {a.teacher_model!r}, 'messages': [{{'role': 'user', 'content': 'Reply: ok'}}],
                     'max_tokens': 20}}).encode())
print('teacher check:', json.loads(urllib.request.urlopen(req, timeout=120).read())['choices'][0]['message']['content'])''',
    f'''p = subprocess.run([sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(W / 'bundle'), '--data', str(DATA),
                    '--ids', str(W / 'dev.txt'), '--split', 'dev', '--out', str(W / 'out' / 'dev-s0'), '--keep-text',
                    '--concurrency', '{a.concurrency}', '--time-scale', '{a.time_scale}',
                    '--teacher-base', RELAY, '--teacher-model', {a.teacher_model!r}],
                   capture_output=True, text=True, env=dict(os.environ))
print(p.stdout[-8000:]); print(p.stderr[-6000:])
assert p.returncode == 0''',
]

HERE.mkdir(parents=True, exist_ok=True)
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / f"{a.slug}.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": f"ozdogant/{a.slug}", "title": a.slug.replace("-", " "), "code_file": f"{a.slug}.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
    "enable_internet": True, "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"],
    "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": ["ozdogant/scorer-env-pack"],
    "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}, indent=2))
print("wrote", HERE, "| bundle", a.bundle_id, "| files", len(BUNDLE_FILES))
