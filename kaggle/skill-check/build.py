"""Build the skill-check notebook (CPU, no GPU quota): `python kaggle/skill-check/build.py [SKILLS_DIR]`.

Runs tools/skill_check.py on the 31 dev tasks (eval/dev.txt) in scorer-like sandboxes from the scorer-env-pack kernel,
4 tasks at a time with the /workspace link disabled: every skill script (default agent/skills) runs through ADK's skill
executor in the real sandbox with the scorer's 60 s command limit. No model. Writes kaggle/skill-check/ (kernel
ozdogant/skill-check)."""
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HERE = ROOT / "kaggle" / "skill-check"
SKILLS = ROOT / (sys.argv[1] if len(sys.argv) > 1 else "agent/skills")
PACK_SCORER_ENV_REF = "dd1d160"  # the scorer-env-pack kernel's scorer_env.py (kaggle/ab-run/build.py)
TOOLS = {"skill_check.py": (ROOT / "tools" / "skill_check.py").read_text(),
         "scorer_env.py": subprocess.run(["git", "show", f"{PACK_SCORER_ENV_REF}:tools/scorer_env.py"], cwd=ROOT,
                                         capture_output=True, text=True, check=True).stdout}
SKILL_FILES = {str(p.relative_to(SKILLS)): p.read_text() for p in sorted(SKILLS.rglob("*"))
               if p.is_file() and "__pycache__" not in p.parts}
CAL = (ROOT / "kaggle" / "calibration" / "build.py").read_text()
INSTALL = CAL.split("install = r\'\'\'", 1)[1].split("\'\'\'", 1)[0]  # the CPU notebooks' wheelhouse install
DEV = [l.strip() for l in (ROOT / "eval" / "dev.txt").read_text().splitlines() if l.strip() and not l.startswith("#")]

cells = [
    "# skill check\nAgent skill scripts in scorer-like sandboxes on the dev tasks, without a model (tools/skill_check.py).",
    INSTALL + "\nimport json, tarfile, time\nW = Path('/kaggle/working')",
    "\n".join([
        "TOOLS = " + repr(TOOLS),
        "SKILL_FILES = " + repr(SKILL_FILES),
        "DEV = " + repr(DEV),
        r'''for n, src in TOOLS.items(): (W / n).write_text(src)
for rel, src in SKILL_FILES.items():
    p = W / 'skills' / rel; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(src)
sys.path.insert(0, str(W))
import scorer_env
pack = Path(sorted(glob.glob('/kaggle/input/**/scorer-env.tar.gz', recursive=True))[0])
pack_info = json.loads((pack.parent / 'pack.json').read_text())
assert pack_info['scorer_env_sha'] == scorer_env.run_env()['scorer_env_sha'], 'pack built from a different scorer_env.py'
with tarfile.open(pack) as tf:
    tf.extractall('/', filter='fully_trusted')
status = scorer_env.prepare(DATA, DEV)
assert all(v == 'ok' for v in status.values()), status
print('pack ok:', len(status), 'deps envs')''']),
    r'''p = subprocess.run([sys.executable, str(W / 'skill_check.py'), '--data', str(DATA), '--skills', str(W / 'skills'),
                    '--out', str(W / 'out'), '--concurrency', '4', '--task-ids', *DEV], capture_output=True, text=True)
print(p.stdout[-6000:]); print(p.stderr[-4000:])
assert p.returncode == 0''',
    r'''for l in open(W / 'out' / 'skill_check.jsonl'):
    r = json.loads(l)
    print(r['instance_id'], {k: v for k, v in r.items() if not k.endswith('_out') and k != 'instance_id'})''',
]

HERE.mkdir(parents=True, exist_ok=True)
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(HERE / "skill-check.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/skill-check", "title": "skill check", "code_file": "skill-check.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": True,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"], "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": ["ozdogant/scorer-env-pack"], "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}, indent=2))
print("wrote", HERE, "| dev tasks", len(DEV), "| skill files", len(SKILL_FILES))
