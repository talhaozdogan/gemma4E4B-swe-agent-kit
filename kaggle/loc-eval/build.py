"""Build the localization benchmark kernel (CPU, free): tools/loc_eval.py over the dev tasks for one or more
localize-skill script versions. `python kaggle/loc-eval/build.py [script ...]` (default: agent/skills/localize).
Dev tasks only; the eval set is never localized here."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
SCRIPTS = sys.argv[1:] or ["agent/skills/localize/scripts/localize.py"]
FILES = {"loc_eval.py": (ROOT / "tools/loc_eval.py").read_text(), "dev.txt": (ROOT / "eval/dev.txt").read_text()}
VARIANTS = {Path(s).parent.parent.name + "--" + Path(s).stem: (ROOT / s).read_text() for s in SCRIPTS}

code = "\n".join([
    "import glob, json, subprocess, sys",
    "from pathlib import Path",
    "W = Path('/kaggle/working')",
    "FILES = " + repr(FILES),
    "VARIANTS = " + repr(VARIANTS),
    r'''for n, s in FILES.items(): (W / n).write_text(s)
import re
SKIP = re.compile(r'vllm|torch|triton|flashinfer|xformers|nvidia|cutlass|cuda|flash_attn', re.I)
whl = [w for w in sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse/*.whl', recursive=True))
       if not SKIP.search(Path(w).name)]
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', *whl], check=True)
subprocess.run([sys.executable, '-c', 'import swegemma.deduplication'], check=True)
DATA = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl', recursive=True))[0]).parent
summary = {}
for name, src in VARIANTS.items():
    p = W / 'variants' / name / 'localize.py'; p.parent.mkdir(parents=True, exist_ok=True); p.write_text(src)
    for mode in ('full', 'idents'):
        out = W / f'loc-{name}-{mode}.json'
        r = subprocess.run([sys.executable, str(W / 'loc_eval.py'), '--data', str(DATA), '--ids', str(W / 'dev.txt'),
                            '--script', str(p), '--query-mode', mode, '--out', str(out)], capture_output=True, text=True)
        print(r.stdout[-2000:], r.stderr[-2000:])
        summary[f'{name}-{mode}'] = json.loads(out.read_text())['summary'] if out.exists() else 'failed'
print(json.dumps(summary, indent=1))
(W / 'summary.json').write_text(json.dumps(summary, indent=1))''',
])
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown", "metadata": {}, "source": "# Localization benchmark (dev only)"},
                {"cell_type": "code", "metadata": {}, "source": code, "outputs": [], "execution_count": None}]}
(HERE / "loc-eval.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/loc-eval", "title": "loc eval", "code_file": "loc-eval.ipynb", "language": "python",
    "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False, "enable_internet": False,
    "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"], "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": [], "model_sources": [],
    "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461",
}, indent=2))
print("wrote", HERE, list(VARIANTS))
