"""Turn a built Kaggle notebook (kaggle/<name>/notebook.ipynb + kernel-metadata.json, e.g. from kaggle/dagger-rollout)
into a Colab notebook: `python kaggle/colab/build.py kaggle/<name> --dataset <slug> [--outputs student.tgz]`.

The Colab notebook runs the same cells. Before them, a prelude reads KAGGLE_USERNAME / KAGGLE_KEY from Colab Secrets
(never printed), installs the Kaggle CLI and downloads everything the Kaggle notebook would have attached, into the
same /kaggle/input layout so the cells find it unchanged: dataset_sources (kaggle datasets download), kernel_sources
(their output files; env packs only pool-env.tar.gz, pool-data.tar, pack.json), the E4B model (kaggle models ... download)
and, for competition_sources, ozdogant/comp-subset (tasks.jsonl + sandbox wheels/ only). Patched in the cells: the
4x L4 check becomes "a GPU" (agent_eval picks tensor parallel 1 on one GPU), and the wheelhouse install gets a first
pass with dependencies (Colab has internet and a different base image) before the pinned --no-deps install. After
the cells, the --outputs files go to a private Kaggle dataset OWNER/<slug> (created, or a new version), which
training/b/fetch_run.py --dataset downloads. Rollouts and training data generation only; evals stay on Kaggle 4x L4.
Writes kaggle/colab/<name>/notebook.ipynb + kernel-metadata.json (kernel ozdogant/<name>-colab, private, CPU, no
inputs): pushed to Kaggle so it can be opened in Colab from there. A Kaggle push also runs it, so the first code cell
stops at once outside Colab (no GPU quota is used)."""
import argparse
import json
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("src", type=Path, help="kaggle/<name> with notebook.ipynb and kernel-metadata.json")
ap.add_argument("--dataset", required=True, help="private dataset slug for the outputs")
ap.add_argument("--outputs", default="student.tgz", help="comma-separated files in /kaggle/working to upload")
ap.add_argument("--gpu", default="L4", choices=("L4", "A100"), help="Colab runtime GPU (both run the w4a16 kernels)")
A = ap.parse_args()
ROOT = Path(__file__).resolve().parent.parent.parent
nb = json.loads((A.src / "notebook.ipynb").read_text())
meta = json.loads((A.src / "kernel-metadata.json").read_text())
SOURCES = {"datasets": meta.get("dataset_sources") or [], "kernels": meta.get("kernel_sources") or [],
           "models": meta.get("model_sources") or [], "competition": bool(meta.get("competition_sources"))}
OUTPUTS = [x for x in A.outputs.split(",") if x]

guard = r'''try:
    import google.colab  # noqa: F401
except ImportError:
    raise SystemExit('This notebook is for Google Colab. On Kaggle it stops here on purpose: open it in Colab.')
import sys
print('Python', sys.version.split()[0])
assert sys.version_info[:2] == (3, 12), ('the wheelhouse is built for Python 3.12 (the Kaggle image): Runtime > Change '
                                         'runtime type > Runtime version, pick one with Python 3.12, then Run all again')'''

prelude = "SOURCES = " + repr(SOURCES) + "\nDATASET = " + repr(A.dataset) + "\nOUTPUTS = " + repr(OUTPUTS) + r'''
import os, subprocess, sys, shutil, tarfile, time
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
print('kaggle credentials:', 'API token' if _tok else 'username + key', flush=True)
for _args in (['kaggle==2.2.5', 'kagglesdk==0.1.38'], ['--force-reinstall', '--no-deps', 'kagglesdk==0.1.38']):
    _r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *_args], capture_output=True, text=True)
    assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]  # an older Colab image ships an old kagglesdk
KG = shutil.which('kaggle') or str(Path(sys.executable).parent / 'kaggle')
IN, WORK = Path('/kaggle/input'), Path('/kaggle/working')
IN.mkdir(parents=True, exist_ok=True); WORK.mkdir(parents=True, exist_ok=True)
t0 = time.time()
def kaggle(*args):
    print('$ kaggle', ' '.join('<dir>' if a.startswith('/') else a for a in args), flush=True)
    r = subprocess.run([KG, *args], capture_output=True, text=True)
    if r.returncode:
        print((r.stdout + '\n' + r.stderr)[-2500:], flush=True)
        raise SystemExit(f'kaggle {args[0]} {args[1]} failed (exit {r.returncode}): see the message above')
kaggle('datasets', 'files', SOURCES['datasets'][-1])  # credentials check on our own private dataset
# A run before this one in the same runtime: keep its outputs apart (they are uploaded already) so they never mix in
_prev_done = (WORK / 'student.tgz').exists()  # a finished run: the inputs it downloaded are complete
if WORK.exists() and any(WORK.iterdir()):
    WORK.rename(WORK.parent / f'working-prev-{int(time.time())}'); WORK.mkdir(parents=True)
    print('previous outputs moved aside', flush=True)
jobs = []  # (dir, kaggle args, after): downloaded 4 at a time; a dir with .done is not downloaded again
for d in SOURCES['datasets']:
    jobs.append((IN / d.split('/')[-1], ('datasets', 'download', d, '-p', str(IN / d.split('/')[-1]), '--unzip'), None))
for k in SOURCES['kernels']:
    pat = r'(pool-env\.tar\.gz|pool-data\.tar|pack\.json)$' if 'pool-env-pack' in k else r'.*(adapter_model\.safetensors|adapter_config\.json|training_meta\.json|\.json|\.tgz)$'
    jobs.append((IN / k.split('/')[-1], ('kernels', 'output', k, '-p', str(IN / k.split('/')[-1]), '--page-size', '200', '--file-pattern', pat), None))
for m in SOURCES['models']:
    owner, model, fw, inst, ver = m.split('/')
    dst = IN / 'models' / owner / model / fw.lower() / inst / ver
    jobs.append((dst, ('models', 'instances', 'versions', 'download', f'{owner}/{model}/{fw.lower()}/{inst}/{ver}', '-p', str(dst), '--untar'), None))
if SOURCES['competition']:  # only tasks.jsonl + sandbox wheels/, archived by the ozdogant/comp-subset CPU kernel
    def _comp():
        with tarfile.open(IN / '_comp' / 'comp-subset.tgz') as tf:
            tf.extractall(IN, filter='data')
    jobs.append((IN / '_comp', ('kernels', 'output', 'ozdogant/comp-subset', '-p', str(IN / '_comp'), '--page-size', '200', '--file-pattern', r'^comp-subset\.tgz$'), _comp))
def _fetch(job):
    dst, args, after = job
    if (dst / '.done').exists() or (_prev_done and dst.exists() and any(x.name != '.done' for x in dst.iterdir())):
        print('already downloaded:', dst.name, flush=True)
        return
    t = time.time()
    kaggle(*args)
    if after:
        after()
    dst.mkdir(parents=True, exist_ok=True)
    (dst / '.done').write_text('ok')
    print(f'downloaded {dst.name} in {time.time() - t:.0f} s', flush=True)
from concurrent.futures import ThreadPoolExecutor
with ThreadPoolExecutor(4) as _ex:
    for _f in [_ex.submit(_fetch, j) for j in jobs]:
        _f.result()
print(subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout)
print('disk free', shutil.disk_usage('/').free // 2**30, 'GiB | RAM', os.sysconf('SC_PAGE_SIZE') * os.sysconf('SC_PHYS_PAGES') // 2**30, 'GiB', flush=True)
print('inputs ready in', round(time.time() - t0), 's |', sorted(p.name for p in IN.iterdir()), flush=True)'''

upload = r'''import json, subprocess, shutil
from pathlib import Path
up = Path('/kaggle/working/_upload'); shutil.rmtree(up, ignore_errors=True); up.mkdir()
for n in OUTPUTS:
    shutil.copy(Path('/kaggle/working') / n, up / n)
user = os.environ.get('KAGGLE_USERNAME') or 'ozdogant'
(up / 'dataset-metadata.json').write_text(json.dumps({'title': DATASET, 'id': f'{user}/{DATASET}',
                                                      'licenses': [{'name': 'CC-BY-4.0'}]}))
exists = subprocess.run([KG, 'datasets', 'status', f'{user}/{DATASET}'], capture_output=True, text=True).returncode == 0
cmd = [KG, 'datasets', 'version', '-p', str(up), '-m', 'colab run'] if exists else [KG, 'datasets', 'create', '-p', str(up)]
r = subprocess.run(cmd, capture_output=True, text=True)
print(r.stdout[-800:], r.stderr[-800:])
assert r.returncode == 0, 'upload failed; download the files from /kaggle/working instead'
print('uploaded', OUTPUTS, 'to private dataset', f'{user}/{DATASET}')'''

cells = []
for c in nb["cells"]:
    src = c["source"] if isinstance(c["source"], str) else "".join(c["source"])
    if c["cell_type"] == "code":
        old = "assert gpus.count('L4') == 4, 'need 4x L4 (the scorer machine); wrong accelerator, stopping before any work'"
        if old in src:
            src = src.replace(old, "assert gpus.strip(), 'no GPU: Runtime > Change runtime type'  # Colab: one GPU, tensor parallel 1")
        pinned = "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)"
        if pinned in src:
            shown = ("_r = " + pinned.replace(", check=True)", ", capture_output=True, text=True)")
                     + "\nassert _r.returncode == 0, 'pinned wheel install failed:\\n' + (_r.stdout + _r.stderr)[-3000:]")
            deps = (Path(__file__).parent / "deps.py").read_text()  # the Kaggle image's requirements, at its versions
            src = src.replace(pinned, "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *wheels], check=False)  # Colab: missing deps from PyPI\n" + shown + "\n" + deps)
    cells.append({"cell_type": c["cell_type"], "metadata": {}, "source": src,
                  **({"outputs": [], "execution_count": None} if c["cell_type"] == "code" else {})})
intro = (f"# {A.src.name} (Colab)\nBuilt by `kaggle/colab/build.py` from `{A.src}`. Training-pool data generation only.\n\n"
         f"1. Runtime > Change runtime type > **{A.gpu} GPU**.\n2. Secrets (key icon): `KAGGLE_USERNAME`, `KAGGLE_KEY`, "
         "notebook access on.\n3. Runtime > **Run all**; keep this tab open until the last cell prints `uploaded`.")
out_nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"}, "language_info": {"name": "python"},
                       "accelerator": "GPU", "colab": {"gpuType": A.gpu, "provenance": []}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": intro},
                    {"cell_type": "code", "metadata": {}, "source": guard, "outputs": [], "execution_count": None},
                    {"cell_type": "code", "metadata": {}, "source": prelude, "outputs": [], "execution_count": None},
                    *cells[1:],
                    {"cell_type": "code", "metadata": {}, "source": upload, "outputs": [], "execution_count": None}]}
# Unpack the deps envs with the system tar (pigz: several cores) instead of Python's tarfile, slow on Colab's disk
OLD_UNPACK = """    with tarfile.open(pk) as tf:
        tf.extractall('/', filter='fully_trusted')"""
NEW_UNPACK = """    _mark = Path('/root/.unpacked') / (Path(pk).parent.name + '-' + re.sub(r'\\W', '', str(info['built'])))
    if _mark.exists():  # unpacked completely earlier in this runtime
        print('already unpacked:', Path(pk).parent.name, flush=True)
    else:
        print('unpacking', Path(pk).parent.name, '...', flush=True); _t = time.time()
        if not shutil.which('pigz'):
            subprocess.run(['apt-get', 'install', '-y', '-qq', 'pigz'], capture_output=True)
        _tar = ['tar', '-I', 'pigz', '-xf'] if shutil.which('pigz') else ['tar', '-xzf']
        _r = subprocess.run([*_tar, pk, '-C', '/'], capture_output=True, text=True)
        # packs share files (the uv Python): tar cannot reset an existing directory's metadata, contents are complete
        _bad = [l for l in _r.stderr.splitlines() if l.strip() and 'Directory renamed before its status could be extracted'
                not in l and 'Exiting with failure status due to previous errors' not in l]
        assert _r.returncode == 0 or not _bad, f'unpack {pk} failed: ' + '\\n'.join(_bad)[-2000:]
        if _r.returncode:
            print('  (tar could not reset the metadata of some existing directories: ignored)', flush=True)
        _mark.parent.mkdir(exist_ok=True); _mark.write_text('ok')
        print(f'unpacked {Path(pk).parent.name} in {time.time() - _t:.0f} s', flush=True)"""
for c in out_nb["cells"]:
    if c["cell_type"] == "code" and OLD_UNPACK in c["source"]:
        c["source"] = c["source"].replace(OLD_UNPACK, NEW_UNPACK)
# One session can run several notebooks: unpack only this run's packs, not every pack already downloaded
for c in out_nb["cells"]:
    if c["cell_type"] == "code" and "glob.glob('/kaggle/input/**/pool-env.tar.gz', recursive=True)" in c["source"]:
        c["source"] = c["source"].replace("sorted(glob.glob('/kaggle/input/**/pool-env.tar.gz', recursive=True))",
                                          "sorted(p for p in glob.glob('/kaggle/input/**/pool-env.tar.gz', recursive=True) "
                                          "if Path(p).parent.name in {k.split('/')[-1] for k in SOURCES['kernels']})")
# Colab mounts /kaggle/input read-only (its own Kaggle integration): the same layout lives under /content/kaggle
for c in out_nb["cells"]:
    if c["cell_type"] == "code":
        c["source"] = c["source"].replace("/kaggle/input", "/content/kaggle/input").replace("/kaggle/working", "/content/kaggle/working")
here = ROOT / "kaggle" / "colab" / A.src.name
here.mkdir(parents=True, exist_ok=True)
dest = here / "notebook.ipynb"
dest.write_text(json.dumps(out_nb, indent=1))
(here / "cells.json").write_text(json.dumps([c["source"] for c in out_nb["cells"] if c["cell_type"] == "code"]))
(here / "kernel-metadata.json").write_text(json.dumps({
    "id": f"ozdogant/{A.src.name}-colab", "title": f"{A.src.name}-colab", "code_file": "notebook.ipynb",
    "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": False, "enable_tpu": False,
    "enable_internet": False, "dataset_sources": [], "competition_sources": [], "kernel_sources": [],
    "model_sources": []}, indent=2))
print("wrote", dest, "| sources", {k: (len(v) if isinstance(v, list) else v) for k, v in SOURCES.items()}, "| dataset", A.dataset)
