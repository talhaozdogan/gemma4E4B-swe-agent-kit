#!/usr/bin/env python3
"""Colab cells for the zero-shot verifier baseline (user 2026-11-30): one L4, the exact submission weights
(gemma-4-e4b-it-qat-w4a16-ct, Kaggle Models) and vLLM 0.19.1 from the competition wheelhouse, as the earlier Colab runs.
Built like kaggle/colab/rethink_build.py from the b-rethink cells (guard, Kaggle inputs, wheelhouse install, upload),
with the sampling cells replaced by one cell that runs verifier_zs.py.

    .venv/bin/python -I kaggle/colab/verifier-zs/colab_build.py

Writes kaggle/colab/verifier-zs/cells.json (-> the private dataset ozdogant/b-r2-colab-cells as verifier-zs.json, run
by the runner notebook ozdogant/verifier-zs-colab) and data/verifier/zs-in-upload/ (-> private dataset
ozdogant/verifier-zs-in: bench.jsonl, verifier_zs.py, summary.txt). Output: private dataset ozdogant/verifier-zs-out
(verifier-zs-out.tgz: report.json, pairs-*.jsonl, run.log)."""
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
BENCH = ROOT / "data/verifier/zs-bench"
UP = ROOT / "data/verifier/zs-in-upload"

SOURCES = ("SOURCES = {'datasets': ['metric/gemma-4-developer-agent-wheelhouse', 'ozdogant/verifier-zs-in'], "
           "'kernels': [], 'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': False}")

RUN_CELL = r'''# zero-shot pairwise verifier: V1 vs V2 prompts, thinking off vs a short budget; both modes reported
import glob, re, subprocess, sys, tarfile, time
from pathlib import Path
PROMPTS = ['v1', 'v2']
THINK = [0, 1024]  # 0 = no thinking; 1024 = short thinking budget (tokens)
IN_DIR = Path(sorted(glob.glob('/content/kaggle/input/**/verifier-zs-in/**/bench.jsonl', recursive=True) or
                     glob.glob('/content/kaggle/input/**/bench.jsonl', recursive=True))[0]).parent
OUT = W / 'verifier-zs-out'
OUT.mkdir(parents=True, exist_ok=True)
cmd = [sys.executable, str(IN_DIR / 'verifier_zs.py'), '--bench', str(IN_DIR / 'bench.jsonl'), '--model', str(MODEL_PATH),
       '--prompts', *PROMPTS, '--think', *map(str, THINK), '--out', str(OUT)]
print('$', ' '.join(cmd), flush=True)
t = time.time()
NOISE = re.compile(r'^(\(\w+[^)]*\)\s*)?(INFO|DEBUG) \d\d-\d\d ')
with open(OUT / 'run.log', 'w') as log:
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=str(IN_DIR))
    for line in p.stdout:
        log.write(line)
        if not NOISE.search(line):
            print(line, end='', flush=True)
    rc = p.wait()
print(f'verifier rc {rc} | {time.time() - t:.0f} s', flush=True)
with tarfile.open(W / 'verifier-zs-out.tgz', 'w:gz') as tf:
    tf.add(OUT, arcname='verifier-zs-out')
if rc != 0:
    print('the verifier FAILED: run.log is in the uploaded verifier-zs-out.tgz', flush=True)'''


def main() -> int:
    c = json.loads((ROOT / "kaggle/colab/b-rethink/cells.json").read_text())
    assert len(c) == 6 and c[1].startswith("SOURCES = ") and "def _fetch" in c[1] and "WHEELHOUSE_DIR" in c[2]
    assert "DATA = None" in c[2] and "MODEL_PATH = Path(" in c[2] and "shutil.copy(Path('/content/kaggle/working') / n" in c[5]
    lines = c[1].split("\n")
    assert lines[0].startswith("SOURCES = ") and lines[1].startswith("DATASET = ") and lines[2].startswith("OUTPUTS = ")
    cell1 = "\n".join([SOURCES, "DATASET = 'verifier-zs-out'", "OUTPUTS = ['verifier-zs-out.tgz']"] + lines[3:])
    cells = [c[0], cell1, c[2], RUN_CELL, c[5]]
    for s in cells:
        compile(s, "<cell>", "exec")
    (HERE / "cells.json").write_text(json.dumps(cells))
    if UP.exists():
        shutil.rmtree(UP)
    UP.mkdir(parents=True)
    for f in ("bench.jsonl", "summary.txt"):
        shutil.copy(BENCH / f, UP / f)
    shutil.copy(HERE / "verifier_zs.py", UP / "verifier_zs.py")
    (UP / "dataset-metadata.json").write_text(json.dumps({"title": "verifier-zs-in", "id": "ozdogant/verifier-zs-in",
                                                         "licenses": [{"name": "CC-BY-4.0"}]}, indent=1))
    print(f"wrote {HERE / 'cells.json'} ({len(cells)} cells) and {UP}: {sorted(p.name for p in UP.iterdir())}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
