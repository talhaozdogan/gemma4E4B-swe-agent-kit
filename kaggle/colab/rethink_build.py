#!/usr/bin/env python3
"""Colab notebook b-rethink: E4B (vLLM, one L4) samples hint-free continuations for the leaky hinted turns
(training/b/rethink.py; lab notebook 2026-11-26). Built from a Colab rollout notebook's cells (kaggle/colab/build.py
output): its input, dependency and upload cells, with the run cells replaced by a serve-and-sample cell.

    .venv/bin/python -I kaggle/colab/rethink_build.py --from kaggle/colab/b-r3c/cells.json

Inputs: private dataset ozdogant/b-rethink-in (requests.jsonl from convert.py --rethink-out, rethink.py), the
wheelhouse and the E4B model. Output: private dataset ozdogant/b-rethink-out (samples.jsonl, vllm.log)."""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

SOURCES = ("SOURCES = {'datasets': ['metric/gemma-4-developer-agent-wheelhouse', 'ozdogant/b-rethink-in'], "
           "'kernels': [], 'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': False}")

TOOLS_CELL = r'''for n, src in TOOLS.items(): (W / n).write_text(src)
B = W / 'bundle'
for rel, src in FILES.items():
    (B / rel).parent.mkdir(parents=True, exist_ok=True); (B / rel).write_text(src)
sys.path.insert(0, str(W))
print('harness tools and the E019 bundle written (the server is started from the bundle)', flush=True)'''

SAMPLE_CELL = r'''import agent_eval as ae
from importlib.metadata import version
server, startup_s, cmd = ae.serve(B, MODEL_PATH)
print('server up in', round(startup_s), 's | vllm', version('vllm'), flush=True)
from tokenizers import Tokenizer
tk = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
STOP = [tk.token_to_id(t) for t in ('<|tool_response>', '<turn|>')]
assert all(x is not None for x in STOP), STOP
RIN = Path(sorted(glob.glob('/content/kaggle/input/**/b-rethink-in/**/rethink.py', recursive=True) or
                  glob.glob('/content/kaggle/input/**/rethink.py', recursive=True))[0]).parent
sys.path.insert(0, str(RIN))
import rethink
t = time.time()
try:  # resumable: re-running this cell skips the requests already in samples.jsonl
    rethink.sample(RIN / 'requests.jsonl', 'http://127.0.0.1:8000', W / 'samples.jsonl', STOP, n=8,
                   temperature=1.0, workers=8)
finally:
    shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
_rows = [json.loads(l) for l in open(W / 'samples.jsonl')]
print(f'sampled {len(_rows)} requests in {time.time() - t:.0f} s | with errors',
      sum(1 for r in _rows if r.get('error')), flush=True)'''


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--from", dest="src", type=Path, required=True, help="a Colab rollout notebook's cells.json")
    ap.add_argument("--out", type=Path, default=ROOT / "kaggle/colab/b-rethink")
    a = ap.parse_args()
    c = json.loads(a.src.read_text())
    assert len(c) == 7 and c[1].startswith("SOURCES = ") and "def _fetch" in c[1] and "WHEELHOUSE_DIR" in c[2], \
        "unexpected cell layout"
    lines = c[1].split("\n")
    assert lines[0].startswith("SOURCES = ") and lines[1].startswith("DATASET = ") and lines[2].startswith("OUTPUTS = ")
    cell1 = "\n".join([SOURCES, "DATASET = 'b-rethink-out'", "OUTPUTS = ['samples.jsonl', 'vllm.log']"] + lines[3:])
    data_line = re.search(r"^DATA = .*tasks\.jsonl.*$", c[2], re.M)
    assert data_line, "no DATA line in the dependency cell"
    cell2 = c[2].replace(data_line.group(0), "DATA = None  # rethink: no tasks or sandboxes needed")
    head = c[3].split("\n")
    assert head[0].startswith("TOOLS = {") and head[1].startswith("FILES = {")
    cell3 = "\n".join(head[:2] + [TOOLS_CELL])
    cells = [c[0], cell1, cell2, cell3, SAMPLE_CELL, c[6]]
    for s in cells:
        compile(s, "<cell>", "exec")
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "cells.json").write_text(json.dumps(cells))
    print(f"wrote {a.out / 'cells.json'}: {len(cells)} cells, {sum(map(len, cells)) // 1000} kB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
