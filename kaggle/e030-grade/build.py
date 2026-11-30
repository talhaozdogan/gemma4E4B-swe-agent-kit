"""Grade every saved E030 run change on CPU (user, 2026-11-30): exact pass@3 and per-run scores for the E030 pool run.

    .venv/bin/python -I kaggle/e030-grade/build.py && .venv/bin/kaggle kernels push -p kaggle/e030-grade

CPU only (no GPU, no model). The same 75 held-out pool tasks and env packs (s1 + s2) as kaggle/e030-pool. Each unique
non-empty change per task (cand_1..3.diff from x3_state, the final patch for a run that was not recorded because a
gate's submit_patch ended the task, plus the final patch when it differs from the winner's diff) goes through the
official swegemma Evaluator with Phase 1 replaced by "return this patch" (as tools/calibrate.py does for gold):
Phase 2 (patch apply, protected-file reset, test_patch, hermetic pytest, JUnit checks) runs unchanged, verification
timeout 300 s as on the scorer. Two passes over every change (flaky tests show as disagreements). Control: the 70
picked changes must reproduce the pool run's labels (19 solved).

Setup and pack cells are taken from the generated kaggle/e030-pool/notebook.ipynb (asserted), minus the GPU check,
the model and the bundle. Output: e030-grade.tgz (labels.jsonl, the Evaluator's task_results and test_outputs per
pass and round), e030-grade-summary.json.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
U = ROOT / "eval/results/E030-x3-nested/pool"
A, XS = U / "student/E030-x3-nested", U / "x3_state/E030-x3-nested"
PASSES, CONCURRENCY, TAG = 2, 2, "e030-grade"

# --- the candidates: one row per unique non-empty change per task, with every label that produced it
R = {json.loads(l)["instance_id"]: json.loads(l) for l in (A / "results.jsonl").open()}
RU = {(r["instance_id"], r["run"]): r for r in map(json.loads, (XS / "runs.jsonl").open())}
FIN = {json.loads(l)["instance_id"]: (json.loads(l).get("final") or {}) for l in (XS / "final.jsonl").open()}
def rd(p): return p.read_text(errors="replace") if p.exists() else ""
CANDS, IDS = [], sorted(R)
for i in IDS:
    fin = rd(A / "patches" / f"{i}.patch")
    seen = {}
    for k in (1, 2, 3):
        r = RU.get((i, f"run_{k}"))
        if not r or not r.get("started"):
            continue
        d = rd(XS / i / f"cand_{k}.diff") if r.get("recorded") else fin  # not recorded: the gate submitted this run's workspace
        if d.strip():
            seen.setdefault(d, []).append(f"run_{k}")
    if fin.strip():
        seen.setdefault(fin, []).append("final")
    for n, (d, labs) in enumerate(seen.items(), 1):
        CANDS.append({"iid": i, "round": n, "labels": labs, "diff": d, "pool_resolved": bool(R[i]["resolved"]) if "final" in labs else None})
assert len({(c["iid"], c["diff"]) for c in CANDS}) == len(CANDS)
print(f"candidates {len(CANDS)} on {len({c['iid'] for c in CANDS})} tasks; rounds {max(c['round'] for c in CANDS)}")

# --- setup and packs: from the generated E030 pool notebook, GPU and model parts removed
nb = json.loads((ROOT / "kaggle/e030-pool/notebook.ipynb").read_text())
cells = ["".join(c["source"]) for c in nb["cells"]]
setup = cells[1]
for cut in ("gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout\nprint(gpus)\n"
            "assert gpus.count('L4') == 4, 'need 4x L4 (the scorer machine); wrong accelerator, stopping before any work'\n",):
    assert setup.count(cut) == 1, cut
    setup = setup.replace(cut, "")
m0 = setup.index("MODEL_PATH = Path(")
m1 = setup.index("print('data', DATA, '| model', MODEL_PATH")
setup = setup[:m0] + "print('data', DATA, '| wheels', len(wheels), f'| setup {time.time() - T0:.0f} s')\n"
setup = setup.replace("HOURS = 8.0\nCONCURRENCY = 4\nTIME_SCALE = 1.6\n", "HOURS = 11.0\n")
assert "MODEL_PATH" not in setup and "nvidia" not in setup and "L4" not in setup
c2 = cells[2].split("\n")
assert c2[0].startswith("TOOLS = ") and c2[3].startswith("IDS = ")
tools_line = c2[0]
body = cells[2]
p0, p1 = body.index("sys.path.insert(0, str(W))"), body.index("print('tasks to run', len(RUN_IDS)")
packs = body[p0:p1].rstrip()
assert "status = scorer_env.prepare(POOL, RUN_IDS)" in packs and "tf.extractall('/', filter='fully_trusted')" in packs

GRADE = r'''import asyncio, json, sys, time
from pathlib import Path
W = Path('/kaggle/working'); sys.path.insert(0, str(W))
import scorer_env
from adk_eval_core.tracing import SessionTrace
from adk_submission import ModelRegistry
from swegemma.config import EvalConfig
from swegemma.evaluate import Evaluator
POOL = W / 'pool'
C = json.loads((W / 'cands.json').read_text())
PASSES, CONC = int(sys.argv[1]), int(sys.argv[2])
ids = sorted({c['iid'] for c in C})
wheels = scorer_env.apply(POOL)
print('deps environments:', scorer_env.prepare(POOL, ids), flush=True)
scorer_env.check_git(POOL, ids[0])
scorer_env._point_workspace = lambda ws: None  # as agent_eval at concurrency > 1
link = Path('/workspace')
if link.is_symlink(): link.unlink()
rounds = {}
for c in C: rounds.setdefault(c['round'], []).append(c)
labels = []
for p in range(1, PASSES + 1):
    for r, cs in sorted(rounds.items()):
        by = {c['iid']: c for c in cs}
        out = W / 'grade' / f'p{p}-r{r}'; out.mkdir(parents=True, exist_ok=True)
        config = EvalConfig(tasks_path=POOL / 'tasks.jsonl', snapshots_dir=POOL / 'snapshots', results_dir=out,
                            submission_dir=out, models=ModelRegistry(), sandbox='subprocess',
                            verification_timeout_seconds=300, task_ids=sorted(by), concurrency=CONC,
                            graph_dir=str(POOL / 'graphs'), embeddings_dir=str(POOL / 'embeddings'), wheels_dir=wheels,
                            display_mode='quiet')
        ev = Evaluator(config)
        async def given(task, snapshot_path, task_index, total_tasks, _by=by, **kw):
            return _by[task.instance_id]['diff'], None, SessionTrace()
        ev._run_agent_sandbox = given
        t = time.time()
        res = asyncio.run(ev.run())
        rows = {json.loads(l)['instance_id']: json.loads(l) for l in open(out / 'task_results.jsonl')}
        for iid, c in by.items():
            x = rows.get(iid, {})
            labels.append({'iid': iid, 'round': r, 'pass': p, 'labels': c['labels'], 'resolved': x.get('resolved'),
                           'test_exit_code': x.get('test_exit_code'), 'error': x.get('error'), 'pool_resolved': c['pool_resolved']})
        print(f'pass {p} round {r}: {len(by)} changes, resolved {sum(bool(rows.get(i, {}).get("resolved")) for i in by)} '
              f'in {time.time() - t:.0f} s', flush=True)
        (W / 'labels.jsonl').write_text(''.join(json.dumps(x) + '\n' for x in labels))
'''

cell_tools = "\n".join([tools_line, "IDS = " + repr(IDS), "CANDS = " + repr(CANDS), "TAG = " + repr(TAG),
                        "for n, src in TOOLS.items(): (W / n).write_text(src)",
                        "(W / 'cands.json').write_text(json.dumps(CANDS))",
                        "import tarfile", packs,
                        "print('tasks', len(RUN_IDS), 'of', len(IDS), '| not valid in the packs:', sorted(set(IDS) - set(RUN_IDS)), flush=True)",
                        "assert len(RUN_IDS) == len(IDS)"])
cell_grade = ("GRADE = " + repr(GRADE) + "\n(W / 'grade.py').write_text(GRADE)\n"
              f"rc = subprocess.run([sys.executable, str(W / 'grade.py'), '{PASSES}', '{CONCURRENCY}'], cwd=str(W)).returncode\n"
              "print('grade rc', rc, f'| session {(time.time() - T0) / 3600:.2f} h', flush=True)")
cell_sum = r'''from collections import Counter, defaultdict
L = [json.loads(l) for l in open(W / 'labels.jsonl')] if (W / 'labels.jsonl').exists() else []
by = defaultdict(list)
for x in L: by[(x['iid'], x['round'])].append(x)
agree = Counter('agree' if len({bool(y['resolved']) for y in v}) == 1 else 'differ' for v in by.values())
ctrl = [v for v in by.values() if v[0]['pool_resolved'] is not None]
S = {'changes': len(by), 'passes': PASSES_N, 'pass_agreement': dict(agree),
     'resolved_both_passes': sum(all(y['resolved'] for y in v) for v in by.values()),
     'resolved_any_pass': sum(any(y['resolved'] for y in v) for v in by.values()),
     'control_final_patches': len(ctrl),
     'control_match_pass1': sum(bool(v[0]['resolved']) == v[0]['pool_resolved'] for v in ctrl),
     'errors': dict(Counter(str(y['error'])[:80] for v in by.values() for y in v if y['error']))}
(W / f'{TAG}-summary.json').write_text(json.dumps(S, indent=1))
print(json.dumps(S, indent=1))
import tarfile
with tarfile.open(W / f'{TAG}.tgz', 'w:gz') as tf:
    for n in ('labels.jsonl', 'cands.json', f'{TAG}-summary.json', 'grade'):
        if (W / n).exists(): tf.add(W / n, arcname=n)
shutil.rmtree(W / 'pool', ignore_errors=True); shutil.rmtree(W / 'grade', ignore_errors=True)
print(f'{TAG}.tgz {(W / f"{TAG}.tgz").stat().st_size / 1e6:.1f} MB | session {(time.time() - T0) / 3600:.2f} h')'''.replace("PASSES_N", str(PASSES))

md = (f"# {TAG}: grade every saved E030 run change on CPU\n\nTwo passes over {len(CANDS)} unique non-empty changes "
      f"on {len(IDS)} pool tasks through the official Evaluator (Phase 1 replaced by the saved patch). No GPU, no model.")
out = {"cells": [{"cell_type": "markdown", "metadata": {}, "source": md}] +
       [{"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s}
        for s in (setup, cell_tools, cell_grade, cell_sum)],
       "metadata": nb["metadata"], "nbformat": nb["nbformat"], "nbformat_minor": nb["nbformat_minor"]}
(HERE / "notebook.ipynb").write_text(json.dumps(out, indent=1))
meta = json.loads((ROOT / "kaggle/e030-pool/kernel-metadata.json").read_text())
meta.update({"id": f"ozdogant/{TAG}", "title": TAG.replace("-", " "), "enable_gpu": False, "model_sources": []})
meta.pop("machine_shape", None)
(HERE / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", HERE / "notebook.ipynb", f"{(HERE / 'notebook.ipynb').stat().st_size / 1e6:.2f} MB;", json.dumps(meta))
