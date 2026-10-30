"""Build the zip-building submission notebook for one experiment: `python kaggle/submission/build.py <ID>`.
CPU, internet off. The notebook writes experiments/<ID>/bundle (embedded as text) to /kaggle/working/submission.zip
with the same byte-reproducible zip code as tools/validate_bundle.py, and asserts that its sha256 equals the zip
validated locally. Writes kaggle/submission/<ID>/ (kernel ozdogant/<id lowercased>-submission)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "tools"))
import validate_bundle  # noqa: E402

ID = sys.argv[1]
BUNDLE = ROOT / "experiments" / ID / "bundle"
rep = validate_bundle.validate(BUNDLE, 120, 0.5)
assert not rep.errors, rep.errors
LOCAL_ZIP = ROOT / "dist" / f"{ID}.zip"
EXPECTED = validate_bundle.build_zip(BUNDLE, LOCAL_ZIP)
FILES = {p.relative_to(BUNDLE).as_posix(): p.read_text() for p in sorted(BUNDLE.rglob("*"))
         if p.is_file() and not any(x.startswith(".") or x == "__pycache__" for x in p.relative_to(BUNDLE).parts)}
HERE = ROOT / "kaggle" / "submission" / ID
HERE.mkdir(parents=True, exist_ok=True)
SLUG = f"{ID.lower()}-submission"

cells = [
f"""# {ID} submission
Writes the bundle of experiments/{ID} (embedded below) to `/kaggle/working/submission.zip`. The zip is built
byte-reproducibly and must match the locally validated sha256 `{EXPECTED}`.""",
f"""import hashlib, shutil, zipfile
from pathlib import Path

EXPECTED_SHA = {EXPECTED!r}
FILES = {json.dumps(FILES, indent=0)}
DST = Path('/kaggle/working/bundle')
shutil.rmtree(DST, ignore_errors=True)
for rel, text in FILES.items():
    p = DST / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)
    print(hashlib.sha256(p.read_bytes()).hexdigest()[:12], rel)
print(open(DST / 'agent.yaml').read())
print(open(DST / 'eval_config.yaml').read())""",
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
(HERE / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
(HERE / "kernel-metadata.json").write_text(json.dumps({
    "id": f"ozdogant/{SLUG}",
    "title": f"{ID} submission",
    "code_file": "notebook.ipynb",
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
print("wrote", HERE, "expected sha256", EXPECTED)
