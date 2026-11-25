"""Runner notebooks for Colab, kept on Kaggle: `python kaggle/colab/runner.py b-r2-smoke [b-r2-old ...]`.

Each writes kaggle/colab/runner-<run>/ (notebook.ipynb + kernel-metadata.json, kernel ozdogant/<run>-colab, private,
CPU, no inputs). Pushed to Kaggle, it can be opened in Colab from there. Its one code cell sets the Kaggle
credentials from Colab Secrets (never printed), installs the Kaggle CLI, downloads the newest code cells of <run>
from the private dataset ozdogant/b-r2-colab-cells (kaggle/colab/build.py writes cells.json) and runs them in order
in this kernel, so a fixed cell reaches a live session by re-running that one cell. On Kaggle (a push also runs it)
it stops at the first line: no GPU quota is used."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
CELLS = "ozdogant/b-r2-colab-cells"

CODE = r'''try:
    import google.colab  # noqa: F401
except ImportError:
    raise SystemExit('Open this notebook in Google Colab; on Kaggle it stops here on purpose.')
RUN = __RUN__  # the code cells of this run, newest version, from the private dataset __CELLS__
import json, os, shutil, subprocess, sys
from pathlib import Path
from google.colab import userdata
def _secret(n):  # Colab Secrets; never printed
    try:
        return (userdata.get(n) or '').strip() or None
    except Exception:
        return None
_tok, _user, _key = _secret('KAGGLE_API_TOKEN'), _secret('KAGGLE_USERNAME'), _secret('KAGGLE_KEY')
if not _tok and _key and _key.startswith('KGAT_'):  # a new-style token stored as KAGGLE_KEY
    _tok = _key
if _tok:
    os.environ['KAGGLE_API_TOKEN'] = _tok
else:
    assert _user and _key, 'add Colab Secrets KAGGLE_USERNAME + KAGGLE_KEY (or KAGGLE_API_TOKEN) with notebook access on'
    os.environ['KAGGLE_KEY'] = _key
if _user:
    os.environ['KAGGLE_USERNAME'] = _user
for _args in (['kaggle==2.2.5', 'kagglesdk==0.1.38'], ['--force-reinstall', '--no-deps', 'kagglesdk==0.1.38']):
    _r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *_args], capture_output=True, text=True)
    assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]
KG = shutil.which('kaggle') or str(Path(sys.executable).parent / 'kaggle')
_r = subprocess.run([KG, 'datasets', 'download', __CELLS__, '-p', '/content/cells', '--unzip', '--force'],
                    capture_output=True, text=True)
assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]
ip = get_ipython()
for i, src in enumerate(json.load(open(f'/content/cells/{RUN}.json'))):
    print(f'===== cell {i}', flush=True)
    if not ip.run_cell(src).success:
        print(f'===== stopped at cell {i}', flush=True)
        break
else:
    print(f'===== {RUN} finished', flush=True)'''

for run in sys.argv[1:]:
    intro = (f"# {run} (Colab runner)\nRuns the newest code cells of `{run}` (dataset `{CELLS}`).\n\n"
             "1. Runtime > Change runtime type > **L4 GPU**, runtime version with **Python 3.12**.\n"
             "2. Secrets (key icon): `KAGGLE_API_TOKEN` (or `KAGGLE_USERNAME` + `KAGGLE_KEY`), notebook access on.\n"
             "3. Run the code cell; keep this tab open until it prints `uploaded`. After a fix, run the cell again.")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                       "accelerator": "GPU", "colab": {"gpuType": "L4", "provenance": []}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": intro},
                    {"cell_type": "code", "metadata": {}, "outputs": [], "execution_count": None,
                     "source": CODE.replace("__RUN__", repr(run)).replace("__CELLS__", repr(CELLS))}]}
    here = ROOT / "kaggle" / "colab" / f"runner-{run}"
    here.mkdir(parents=True, exist_ok=True)
    (here / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    (here / "kernel-metadata.json").write_text(json.dumps({
        "id": f"ozdogant/{run}-colab", "title": f"{run}-colab", "code_file": "notebook.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
        "model_sources": []}, indent=2))
    print("wrote", here)
