"""Build the notebook for E001-stock-e4b: official sample_submission, E4B, no adapters, 4 min / 40 calls."""
import json
from pathlib import Path

HERE = Path(__file__).parent
EXPECTED = "ea6450c6b2658fb70b32d3e977fdddf0cd90fdc2ea4237c81b419b2ccfc01d8e"

cells = [
"""# E001-stock-e4b — stock E4B baseline
Official `sample_submission` with three changes only: model -> `gemma-4-e4b-it-qat-w4a16-ct` (root and sub-agent),
31B-shaped sample adapters removed, eval budget 4 min / 40 calls. Built byte-reproducibly; the zip sha256 must equal
the bundle validated locally (`tools/validate_bundle.py` + `tools/official_check.py`).""",
"""import glob, hashlib, re, shutil, zipfile
from pathlib import Path

EXPECTED_SHA = "%s"
cands = sorted(glob.glob('/kaggle/input/**/sample_submission/agent.yaml', recursive=True))
assert cands, 'sample_submission not found under /kaggle/input'
SRC = Path(cands[0]).parent
DST = Path('/kaggle/working/bundle')
shutil.rmtree(DST, ignore_errors=True)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns('adapters'))
print('source:', SRC)

for rel in ['agent.yaml', 'sub_agents/code_analyzer.yaml']:
    p = DST / rel
    t = p.read_text()
    t = t.replace('model: gemma-4-31b-it-qat-w4a16-ct', 'model: gemma-4-e4b-it-qat-w4a16-ct')
    t = re.sub(r'^adapter: .*\\n', '', t, flags=re.M)
    p.write_text(t)
p = DST / 'eval_config.yaml'
t = p.read_text().replace('max_tool_calls: 10', 'max_tool_calls: 40').replace('max_time_minutes: 1', 'max_time_minutes: 4')
p.write_text(t)

for f in sorted(DST.rglob('*')):
    if f.is_file():
        print(hashlib.sha256(f.read_bytes()).hexdigest()[:12], f.relative_to(DST))
print(open(DST / 'agent.yaml').read())
print(open(DST / 'eval_config.yaml').read())""" % EXPECTED,
"""out = Path('/kaggle/working/submission.zip')
with zipfile.ZipFile(out, 'w', zipfile.ZIP_STORED) as zf:
    for path in sorted(DST.rglob('*')):
        relp = path.relative_to(DST)
        if path.is_dir() or any(p.startswith('.') for p in relp.parts) or '__pycache__' in relp.parts:
            continue
        info = zipfile.ZipInfo(relp.as_posix(), date_time=(1980, 1, 1, 0, 0, 0))
        info.external_attr = 0o644 << 16
        zf.writestr(info, path.read_bytes(), compress_type=zipfile.ZIP_STORED)
sha = hashlib.sha256(out.read_bytes()).hexdigest()
print('submission.zip sha256', sha)
shutil.rmtree(DST)
assert sha == EXPECTED_SHA, f'sha mismatch: {sha} != {EXPECTED_SHA}'
print('MATCHES the locally validated bundle')""",
]

nb = {
    "nbformat": 4, "nbformat_minor": 5,
    "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                 "language_info": {"name": "python"}},
    "cells": [
        {"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
         **({} if i == 0 else {"outputs": [], "execution_count": None})}
        for i, c in enumerate(cells)
    ],
}
(HERE / "e001-stock-e4b.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": "ozdogant/e001-stock-e4b-submission",
    "title": "E001 stock E4B submission",
    "code_file": "e001-stock-e4b.ipynb",
    "language": "python",
    "kernel_type": "notebook",
    "is_private": True,
    "enable_gpu": False,
    "enable_tpu": False,
    "enable_internet": False,
    "dataset_sources": [],
    "competition_sources": ["gemma-4-developer-agent"],
    "kernel_sources": [],
    "model_sources": [],
}, indent=2))
print("wrote", HERE)
