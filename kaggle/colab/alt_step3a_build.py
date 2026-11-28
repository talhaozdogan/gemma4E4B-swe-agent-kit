#!/usr/bin/env python3
"""E023 Step 3a (user, 2026-11-27): can E4B write a useful test for a bug? Colab, one L4, base E4B, no LoRA.
Historical: Step 3a failed and the test-writing code was removed on 2026-11-28 (user: drop test-oracle); this
builder needs experiments/E023-alternative/bundle-testprobe and src/ as of commit 3a4505c.

    .venv/bin/python -I kaggle/colab/alt_step3a_build.py --from kaggle/colab/b-r3c/cells.json

One arm, bundle-testprobe (locator_a then the finalizer): locator_a finds the code, writes the Target A packet, then
writes a test file for the issue with the built-in write_file and saves it with save_test.py. Right after saving,
the probe-only probe_check.py runs the test on the original code and with the task's official fix (both inside the
task's own sandbox) and keeps the outcomes; the model never sees them. No patchers run.
Tasks: N pool tasks picked at run time (seeded) from packs y-s1..s3 and z-s1..s3, not the 9 Step 1 tasks, each with a
unique fingerprint (the files the official fix changes), so probe_check can tell which task a workspace is.
Report (step3a-report.json, printed): per task and per test the outcome on the original code and with the official
fix; coverage (tasks with at least one test that fails before the fix and passes after it) and pickiness (tests that
fail on the original code and still fail with the official fix), against the pass marks written in PASS_MARKS.
Output: private dataset ozdogant/alt-step3a-out (step3a.tgz with student/ + alt_state/, step3a-report.json).

Kaggle 4x L4 instead (user, 2026-11-28), the same cells built from the Kaggle notebook b-r3c (the Colab cells are
that notebook with Colab paths and installs):

    .venv/bin/python -I kaggle/colab/alt_step3a_build.py --target kaggle --from kaggle/b-r3c
    .venv/bin/kaggle kernels push -p kaggle/e023-step3a

Kaggle notebook ozdogant/e023-step3a-testprobe (offline, 4x L4, the 6 packs attached): concurrency 4 and time scale
1.6 by default (the 4x L4 pool screens), state dirs in /kaggle/working/alt_live, no upload cell (no internet): the
last cell packs step3a.tgz, removes the raw folders it holds, and step3a.tgz + step3a-report.json are the notebook's
output (kaggle kernels output).
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="src", type=Path, required=True,
                help="colab: kaggle/colab/b-r3c/cells.json; kaggle: kaggle/b-r3c (notebook.ipynb + kernel-metadata.json)")
ap.add_argument("--target", choices=("colab", "kaggle"), default="colab")
ap.add_argument("--scale", type=float, default=None, help="default 2.5 on colab (one L4), 1.6 on kaggle (4x L4)")
ap.add_argument("--n", type=int, default=80)
ap.add_argument("--concurrency", type=int, default=None, help="default 2 on colab, 4 on kaggle")
ap.add_argument("--hours", type=float, default=3.5)
a = ap.parse_args()
KAGGLE = a.target == "kaggle"
if a.scale is None:
    a.scale = 1.6 if KAGGLE else 2.5
if a.concurrency is None:
    a.concurrency = 4 if KAGGLE else 2
if KAGGLE:  # the Kaggle notebook's code cells, at the indices of their Colab versions (no guard, prelude or upload)
    _nb = json.loads((a.src / "notebook.ipynb").read_text())
    _k = ["".join(x["source"]) for x in _nb["cells"]]
    assert [x["cell_type"] for x in _nb["cells"]] == ["markdown", "code", "code", "code", "code"]
    assert "WHEELHOUSE_DIR" in _k[1] and "gpus.count('L4') == 4" in _k[1] and _k[2].startswith("TOOLS = ")
    assert "/content" not in "".join(_k), "a Colab path in the Kaggle notebook"
    c = [None, None, _k[1], _k[2], _k[3], _k[4], None]
    WORKDIR = "/kaggle/working"
else:
    c = json.loads(a.src.read_text())
    assert len(c) == 7 and c[1].startswith("SOURCES = ") and "WHEELHOUSE_DIR" in c[2]
    WORKDIR = "/content/kaggle/working"
PACKS = [f"ozdogant/pool-env-pack-{x}-s{i}" for x in "yz" for i in (1, 2, 3)]
STEP1_IDS = ["ipython__traitlets-724", "mpmath__mpmath-785", "mrkwjc__einsumt-2", "stanfordnlp__dspy-8053",
             "tobymao__sqlglot-4563", "tobymao__sqlglot-4941", "asottile__add-trailing-comma-178",
             "celery__billiard-372", "mozman__steputils-3"]
# Pass marks, written before the run (proposed 2026-11-27; the user may change them before reading the results)
PASS_MARKS = {"coverage_min": 0.25, "pickiness_max": 0.20}


def bundle_files(d: Path) -> dict:
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            t = p.read_text()
            if p.name == "alt_state.py":
                old = 'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "1.0"))'
                assert old in t and "\nTEST_WRITE = True" in t
                t = t.replace(old, f'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "{a.scale}"))')
                assert t.count('STATE_ROOT = ""\n') == 1
                t = t.replace('STATE_ROOT = ""\n', f'STATE_ROOT = "{WORKDIR}/alt_live"  # '
                              f'{"Kaggle" if KAGGLE else "Colab"} probe: outside the sandbox tmp\n')
            out[str(p.relative_to(d))] = t
    return out


E = ROOT / "experiments/E023-alternative"
FILES = bundle_files(E / "bundle-testprobe")
assert "skills/patch-harness/scripts/probe_check.py" in FILES and "skills/patch-harness/scripts/save_test.py" in FILES

if not KAGGLE:  # the Colab prelude: what to download (Kaggle attaches the same inputs through kernel-metadata.json)
    _pat_old = "    pat = r'(pool-env\\.tar\\.gz|pool-data\\.tar|pack\\.json)$' if 'pool-env-pack' in k else r'.*(adapter_model\\.safetensors|adapter_config\\.json|training_meta\\.json|\\.json|\\.tgz)$'"
    assert _pat_old in c[1], "download pattern line changed"
    c1 = c[1].replace(_pat_old, "    pat = r'(pool-env\\.tar\\.gz|pool-data\\.tar|pack\\.json)$'  # pool packs only")
    lines = c1.split("\n")
    cell1 = "\n".join([f"SOURCES = {{'datasets': ['metric/gemma-4-developer-agent-wheelhouse'], 'kernels': {PACKS!r}, "
                       "'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': True}",
                       "DATASET = 'alt-step3a-out'", "OUTPUTS = ['step3a.tgz', 'step3a-report.json']"] + lines[3:])
c2 = c[2].split("\n")
assert c2[0].startswith("HOURS") and c2[1].startswith("CONCURRENCY") and c2[2].startswith("TIME_SCALE")
cell2 = "\n".join([f"HOURS = {a.hours}", f"CONCURRENCY = {a.concurrency}", f"TIME_SCALE = {a.scale}"] + c2[3:])

h = c[3].split("\n")
heads = ["TOOLS = ", "FILES = ", "ADAPTER = ", "FALLBACK_FILES = ", "PROBE_DATA = ", "IDS = ", "ARMS = ", "HINTS = ",
         "PROVENANCE = "]
for i, p in enumerate(heads):
    assert h[i].startswith(p), (i, h[i][:40])
# This probe never makes a patch (no patchers run; the finalizer submits an empty one, status ok), so agent_eval's stop
# "none of the first 8 tasks produced a patch" must be off here: step3a run 1 stopped after 8 of 80 tasks on it.
# Only this probe's copy changes; tools/agent_eval.py and the other notebooks keep the stop.
import ast
TOOLS = ast.literal_eval(h[0][len("TOOLS = "):])
_stop = '        if len(done) == 8 and not any(r["patch_chars"] for r in done):\n'
assert TOOLS["agent_eval.py"].count(_stop) == 1, "the no-patch stop line changed"
TOOLS["agent_eval.py"] = TOOLS["agent_eval.py"].replace(
    _stop, '        if False and len(done) == 8 and not any(r["patch_chars"] for r in done):  # off: the Step 3a probe never makes a patch\n')
compile(TOOLS["agent_eval.py"], "agent_eval.py", "exec")
h[0] = "TOOLS = " + repr(TOOLS)
body = "\n".join(h[len(heads):])
old_ids = "RUN_IDS = [i for i in IDS if i in valid and i in tasks]"
assert old_ids in body
_lnk = "os.symlink(DATA / 'wheels', POOL / 'wheels')"
assert _lnk in body
body = body.replace(_lnk, "if not (POOL / 'wheels').is_symlink():  # a re-run of this cell keeps the first link\n    " + _lnk)
body = body.replace(old_ids, (
    "import random, re as _re, tarfile as _tf, hashlib as _hl\n"
    f"_step1 = set({STEP1_IDS!r})\n"
    "_pick = sorted(i for i in valid if i in tasks and i not in _step1)\n"
    "random.Random(31).shuffle(_pick)\n"
    "def _gold_files(patch):  # files the official fix changes (not the ones it creates)\n"
    "    return sorted(set(_re.findall(r'^diff --git a/(\\S+) b/\\S+\\n(?!new file)', patch, _re.M)))\n"
    "def _fp(iid, files):  # = probe_check.fingerprint, from the snapshot instead of a workspace\n"
    "    h = _hl.sha1()\n"
    "    with _tf.open(POOL / 'snapshots' / f'{iid}.tgz') as tf:\n"
    "        names = set(tf.getnames())\n"
    "        for f in sorted(files):\n"
    "            h.update(f.encode() + b'\\0')\n"
    "            m = './' + f if './' + f in names else (f if f in names else None)\n"
    "            h.update(_hl.sha1(tf.extractfile(m).read()).hexdigest().encode() if m else b'missing')\n"
    "    return h.hexdigest()\n"
    "GOLD, _seen = [], set()\n"
    "for i in _pick:\n"
    f"    if len(GOLD) >= {a.n}:\n"
    "        break\n"
    "    fs = _gold_files(tasks[i]['patch'])\n"
    "    fp = _fp(i, fs) if fs else None\n"
    "    if fp is None or fp in _seen:  # probe_check must tell the tasks apart\n"
    "        print('skipped (fingerprint):', i, flush=True); continue\n"
    "    _seen.add(fp); GOLD.append({'id': i, 'files': fs, 'fp': fp, 'patch': tasks[i]['patch']})\n"
    "RUN_IDS = sorted(g['id'] for g in GOLD)\n"
    "IDS = list(RUN_IDS)  # the template prints len(IDS)\n"
    "(B / 'skills/patch-harness/scripts/probe_gold.json').write_text(json.dumps(GOLD))\n"
    "(W / 'ids-probe.txt').write_text(''.join(i + '\\n' for i in RUN_IDS))\n"
    "print('probe tasks', len(RUN_IDS), 'from', len(_pick), 'valid pool tasks (Step 1 tasks left out)', flush=True)"))
body = body[:body.index("if HINTS:")].rstrip()
_a, _b = body.index("if ADAPTER:"), body.index("sys.path.insert(0, str(W))")
body = body[:_a] + body[_b:]  # no adapter, no hinted re-runs in E023 Steps 1-4
cell3 = "\n".join([h[0], "FILES = " + repr(FILES), "ADAPTER = None", "FALLBACK_FILES = None", "PROBE_DATA = ''",
                   "IDS = None", "ARMS = ['probe']",
                   "PROVENANCE = {'kind': 'E023 Step 3a test-writing probe', 'student_arm': 'E023-alternative bundle-testprobe', "
                   f"'time_scale': {a.scale}, 'arms': ['probe'], 'pass_marks': {PASS_MARKS!r}"
                   + (f", 'machine': 'Kaggle 4x L4', 'concurrency': {a.concurrency}" if KAGGLE else "") + "}", body,
                   "print('bundle written:', B, flush=True)"])

c4 = c[4]
tick_restart = c4[c4.index("t, checked = time.time(), False"):c4.index("from collections import Counter")]
cell4 = r'''import agent_eval as ae, tempfile
from importlib.metadata import version
server, startup_s, cmd = ae.serve(B, MODEL_PATH)
(W / 'server_info.json').write_text(json.dumps({'vllm_cmd': cmd, 'startup_s': round(startup_s),
                                                 'vllm_version': version('vllm'), 'log': server.log_path}, indent=1))
print('server up in', round(startup_s), 's', flush=True)
(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))
''' + tick_restart + r'''
def grab_state(arm):  # the skills' per-task state dirs (alt_<hash>) wherever the sandboxes put their temp dir
    dst = W / 'alt_state' / arm
    found = sorted({d for pat in (str(W / 'alt_live') + '/alt_*', '/tmp/alt_*', '/tmp/*/alt_*', '/tmp/*/*/alt_*', tempfile.gettempdir() + '/alt_*')
                    for d in glob.glob(pat) if os.path.isdir(d)})
    for d in found:
        shutil.copytree(d, dst / Path(d).name, dirs_exist_ok=True)
        shutil.rmtree(d, ignore_errors=True)
    return len(found)
grab_state('_leftover')
for ARM in ARMS:
    OUT = W / 'student' / ARM
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(B), '--data', str(POOL),
            '--model-path', str(MODEL_PATH), '--split', 'pool', '--deadline', str(DEADLINE),
            '--server-info', str(W / 'server_info.json'), '--concurrency', str(CONCURRENCY), '--time-scale', str(TIME_SCALE),
            '--keep-text', '--log-requests', '--skip-canaries']
    try:
        rc = ae.run_guarded(argv, OUT, W / f'ids-{ARM}.txt', W / f'run-{ARM}.log', restart, DEADLINE, tick=tick, every=240,
                            cwd=str(W), env={**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'ALT_TIME_SCALE': str(TIME_SCALE)})
    except BaseException as e:  # a crashed arm still leaves its logs for the report
        rc = f'{type(e).__name__}: {e}'[:300]
    n = grab_state(ARM)
    PROVENANCE.setdefault('arms_rc', {})[ARM] = rc
    print(f'ARM {ARM}: rc {rc}, state dirs copied {n}', flush=True)
    print(open(W / f'run-{ARM}.log').read()[-1500:] if (W / f'run-{ARM}.log').exists() else '(no run log)', flush=True)
shutil.copy(server.log_path, W / 'vllm.log'); server.stop()
(W / 'provenance.json').write_text(json.dumps(PROVENANCE, indent=1, default=str))'''

cell5 = r'''# Step 3a report: per task, what locator_a did (request logs) and what its test did (state dir: test_check.json)
import re, statistics
from collections import Counter
MARKS = PROVENANCE['pass_marks']
def stage_of(call):
    sysm = next((m for m in call['messages'] if m.get('role') == 'system'), {})
    t = sysm.get('content') if isinstance(sysm.get('content'), str) else json.dumps(sysm.get('content'))
    if re.search(r'You are locator_a\b', t or ''):
        return 'locator_a'
    return 'finalizer' if 'You are the finalizer' in (t or '') else 'other'
def calls_of(resp):
    msg = (resp.get('choices') or [{}])[0].get('message') or {}
    out = []
    for tc in msg.get('tool_calls') or []:
        fn = tc.get('function') or {}
        try:
            args = json.loads(fn.get('arguments')) if isinstance(fn.get('arguments'), str) else (fn.get('arguments') or {})
        except ValueError:
            args = {'raw': str(fn.get('arguments'))[:200]}
        out.append({'name': fn.get('name'), 'args': args if isinstance(args, dict) else {'raw': str(args)[:200]}})
    return out, (msg.get('content') or '')
def tool_text(m):
    c = m.get('content')
    return c if isinstance(c, str) else json.dumps(c)
OUT = W / 'student' / 'probe'
res = {json.loads(l)['instance_id']: json.loads(l) for l in open(OUT / 'results.jsonl')} if (OUT / 'results.jsonl').exists() else {}
ids = [l.strip() for l in open(W / 'ids-probe.txt') if l.strip()]
states = {}
for d in sorted((W / 'alt_state' / 'probe').glob('alt_*')):
    tc = json.loads((d / 'test_check.json').read_text()) if (d / 'test_check.json').exists() else {}
    if tc.get('id'):
        states[tc['id']] = d
left = [i for i in ids if i not in states]  # no test check: match by the repo name in the packet sites, then start time
first_t = {}
for i in ids:
    lg = OUT / 'requests' / f'{i}.jsonl'
    ts = [json.loads(l)['t'] for l in open(lg) if l.strip()] if lg.exists() else []
    first_t[i] = min(ts) if ts else None
for d in sorted((W / 'alt_state' / 'probe').glob('alt_*')):
    if d in states.values() or not left:
        continue
    try:
        b = json.loads((d / 'baseline_state.json').read_text())
        stj = json.loads((d / 'stage_state.json').read_text()) if (d / 'stage_state.json').exists() else {}
        paths = ' '.join(x for t in (stj.get('targets') or {}).values() for x in (t.get('sites') or [])).lower()
        tok = lambda i: i.split('__')[1].rsplit('-', 1)[0].replace('-', '_').lower()
        cands = [i for i in left if tok(i) in paths] or [i for i in left if first_t.get(i)]
        if cands:
            iid = min(cands, key=lambda i: abs((first_t.get(i) or 0) - b['task_start_ts']))
            states[iid] = d; left.remove(iid)
    except Exception:
        pass
def cls(o, f):
    bad = ('failed', 'error')
    if o is None or f is None:
        return 'unchecked'
    if o in bad and f == 'passed':
        return 'catches_bug'
    if o == 'passed' and f == 'passed':
        return 'passes_both'
    if o in bad and f in bad:
        return 'fails_both'
    if o == 'passed' and f in bad:
        return 'breaks_on_fix'
    return 'other'
def why_kind(w, tail=''):
    # pytest's junit file leaves the error type empty and starts the message with the error name ("ValueError: ...");
    # a plain assert gives "assert ..."; a file that does not load gives "collection failure" (the error is in the
    # pytest output); a fixture error gives 'failed on setup with "Error: ..."'.
    w = (w or '').strip()
    if w.startswith(':'):
        w = w[1:].strip()
    if w.startswith('collection failure'):
        m = re.search(r'^E\s+([A-Za-z_][\w.]*):', tail or '', re.M)
        return 'file does not load: ' + (m.group(1).split('.')[-1] if m else 'unknown')
    if w.startswith('failed on setup') or w.startswith('failed on teardown'):
        m = re.search(r'with "([A-Za-z_][\w.]*):', w)
        return 'setup: ' + (m.group(1).split('.')[-1] if m else 'unknown')
    if w.startswith('assert'):
        return 'AssertionError'
    m = re.match(r'([A-Za-z_][\w.]*)(?::|$)', w)
    return m.group(1).split('.')[-1] if m else 'unknown'
TASKS = {}
for iid in ids:
    lg = OUT / 'requests' / f'{iid}.jsonl'
    calls = sorted((json.loads(l) for l in open(lg) if l.strip()), key=lambda x: x['t']) if lg.exists() else []
    loc = [x for x in calls if stage_of(x) == 'locator_a']
    seq, wf, saves, end, outs = [], [], [], None, []
    for x in loc:
        cs, txt = calls_of(x['response'])
        for cc in cs:
            fp = cc['args'].get('file_path') or ''
            seq.append(cc['name'] + (':' + fp.split('/')[-1] if fp else ''))
            if cc['name'] == 'write_file':
                wf.append({'filepath': cc['args'].get('filepath'), 'chars': len(str(cc['args'].get('content') or ''))})
        end = 'tool' if cs else ('DONE' if 'DONE' in txt.upper() else 'text:' + txt.strip()[:60])
    if loc:
        outs = [tool_text(m)[:400] for m in loc[-1]['messages'] if m.get('role') == 'tool']
    saves = [o for o in outs if 'TEST SAVED' in o or 'TEST NOT SAVED' in o]
    wf_errors = sum(1 for o in outs if 'FileWriteError' in o or 'escapes workspace root' in o)
    d = states.get(iid)
    tc = json.loads((d / 'test_check.json').read_text()) if d and (d / 'test_check.json').exists() else {}
    stj = json.loads((d / 'stage_state.json').read_text()) if d and (d / 'stage_state.json').exists() else {}
    o_t = ((tc.get('original') or {}).get('tests')) or {}
    f_t = ((tc.get('official_fix') or {}).get('tests')) or {}
    tests = {n: {'original': (o_t.get(n) or {}).get('outcome'), 'official_fix': (f_t.get(n) or {}).get('outcome'),
                 'why_original': why_kind((o_t.get(n) or {}).get('why'), (tc.get('original') or {}).get('tail'))
                                 if (o_t.get(n) or {}).get('outcome') in ('failed', 'error') else '',
                 'why_fix': ((f_t.get(n) or {}).get('why') or '')[:160]}
             for n in sorted(set(o_t) | set(f_t))}
    for n, t in tests.items():
        t['class'] = cls(t['original'], t['official_fix'])
    cl = Counter(t['class'] for t in tests.values())
    ts_loc = [x['t'] for x in loc]
    r = res.get(iid, {})
    TASKS[iid] = {
        'packet_written': bool((stj.get('targets') or {}).get('a')), 'locator_calls': seq, 'locator_end': end,
        'locator_seconds': round(max(ts_loc) - min(ts_loc) + (loc[-1].get('latency_s') or 0), 1) if ts_loc else None,
        'write_file_calls': wf, 'write_file_errors': wf_errors, 'save_test_outputs': [s[:200] for s in saves],
        'test_saved': bool(stj.get('test_saved')), 'test_gave_up': bool(stj.get('test_gave_up')), 'test_tries': stj.get('test_tries', 0),
        'checked': bool(tc.get('original')) and bool(tc.get('official_fix_applied')), 'check_error': tc.get('error') or tc.get('apply_error'),
        'check_seconds': tc.get('seconds'), 'original_timed_out': (tc.get('original') or {}).get('timed_out'),
        'fix_timed_out': (tc.get('official_fix') or {}).get('timed_out'), 'n_tests': len(tests), 'classes': dict(cl),
        'useful': cl.get('catches_bug', 0) > 0, 'file_accepts_official_fix': bool(f_t) and all(v.get('outcome') == 'passed' for v in f_t.values()),
        'tests': tests, 'ended_by': r.get('ended_by'), 'agent_min': r.get('agent_min'), 'state_found': d is not None,
        'original_tail': ((tc.get('original') or {}).get('tail') or '')[-400:] if not tests else ''}
allt = list(TASKS.values())
alltests = [t for x in allt for t in x['tests'].values()]
C = Counter(t['class'] for t in alltests)
fail_orig = C['catches_bug'] + C['fails_both']
cov = sum(x['useful'] for x in allt) / max(1, len(allt))
picky = C['fails_both'] / fail_orig if fail_orig else None
secs = [x['locator_seconds'] for x in allt if x['locator_seconds'] is not None]
SUMMARY = {
    'tasks': len(allt), 'state_found': sum(x['state_found'] for x in allt), 'packet_written': sum(x['packet_written'] for x in allt),
    'wrote_a_test_file': sum(bool(x['write_file_calls']) for x in allt),
    'write_file_errors': sum(x['write_file_errors'] for x in allt),
    'write_file_wrong_name': sum(1 for x in allt for w in x['write_file_calls'] if (w['filepath'] or '').split('/')[-1] != 'issue_test.py'),
    'test_saved': sum(x['test_saved'] for x in allt), 'test_gave_up': sum(x['test_gave_up'] for x in allt),
    'checked_both_ways': sum(x['checked'] for x in allt), 'check_errors': dict(Counter(str(x['check_error'])[:60] for x in allt if x['check_error'])),
    'timeouts': {'original': sum(bool(x['original_timed_out']) for x in allt), 'official_fix': sum(bool(x['fix_timed_out']) for x in allt)},
    'tests_total': len(alltests), 'test_classes': dict(C),
    'why_tests_failed_on_original': dict(Counter(t['why_original'] for t in alltests if t['why_original']).most_common(12)),
    'tasks_useful': sum(x['useful'] for x in allt),
    'coverage': round(cov, 3),
    'pickiness': round(picky, 3) if picky is not None else None,
    'useful_tasks_whose_whole_file_accepts_the_fix': sum(1 for x in allt if x['useful'] and x['file_accepts_official_fix']),
    'tasks_with_a_test_that_breaks_on_the_fix': sum(1 for x in allt if x['classes'].get('breaks_on_fix')),
    'locator_clean_end': sum(x['locator_end'] == 'DONE' for x in allt),
    'locator_seconds': {'mean': round(statistics.mean(secs), 1) if secs else None,
                        'p95': round(sorted(secs)[int(round(0.95 * (len(secs) - 1)))], 1) if secs else None},
    'probe_check_seconds_mean': round(statistics.mean([x['check_seconds'] for x in allt if x['check_seconds']]), 1)
                                if any(x['check_seconds'] for x in allt) else None,
    'ended_by': dict(Counter(x['ended_by'] for x in allt)), 'pass_marks': MARKS}
SUMMARY['PASS'] = cov >= MARKS['coverage_min'] and picky is not None and picky <= MARKS['pickiness_max']
REPORT = {'summary': SUMMARY, 'tasks': TASKS, 'time_scale': TIME_SCALE}
(W / 'step3a-report.json').write_text(json.dumps(REPORT, indent=1, default=str))
for iid, x in TASKS.items():
    print(f"{iid}: packet {x['packet_written']} | test saved {x['test_saved']} tries {x['test_tries']} | tests {x['n_tests']} "
          f"{x['classes']} | locator {x['locator_seconds']} s end {str(x['locator_end'])[:20]}")
print('\nSUMMARY', json.dumps(SUMMARY, indent=1))'''

import textwrap
cell5 = ("import traceback\ntry:\n" + textwrap.indent(cell5, "    ") +
         "\nexcept Exception:  # the upload cell must still run: the raw logs and state dirs are in the tgz\n"
         "    traceback.print_exc()\n"
         "    (W / 'step3a-report.json').write_text(json.dumps({'error': traceback.format_exc()[-3000:]}))\n")
if not KAGGLE:
    cell6 = r'''import tarfile
with tarfile.open(W / 'step3a.tgz', 'w:gz') as tf:
    for n in ('student', 'alt_state', 'provenance.json', 'server_info.json', 'vllm.log', 'run-probe.log', 'ids-probe.txt'):
        if (W / n).exists():
            tf.add(W / n, arcname=n)
''' + c[6]
else:  # no internet: step3a.tgz and step3a-report.json stay in /kaggle/working as the notebook's output
    cell6 = r'''import tarfile
names = [n for n in ('student', 'alt_state', 'provenance.json', 'server_info.json', 'vllm.log', 'run-probe.log', 'ids-probe.txt')
         if (W / n).exists()]
files = [p for n in names for p in ([W / n] if (W / n).is_file() else (W / n).rglob('*')) if p.is_file() and not p.is_symlink()]
with tarfile.open(W / 'step3a.tgz', 'w:gz') as tf:  # one archive: the Kaggle output listing is paged
    for n in names:
        tf.add(W / n, arcname=n)
with tarfile.open(W / 'step3a.tgz') as tf:
    n_in = sum(1 for m in tf.getmembers() if m.isfile())
if n_in == len(files):  # the archive holds every file: the raw folders (and the unpacked pool data) can go
    for d in ('student', 'alt_state', 'alt_live', 'pool'):
        shutil.rmtree(W / d, ignore_errors=True)
else:
    print(f'archive has {n_in} files, the folders {len(files)}: raw folders kept in the output', flush=True)
print(f'step3a.tgz {n_in} files, {(W / "step3a.tgz").stat().st_size / 1e6:.1f} MB | step3a-report.json '
      f'{(W / "step3a-report.json").exists()} | session {(time.time() - T0) / 3600:.2f} h', flush=True)'''

cells = [c[0], cell1, cell2, cell3, cell4, cell5, cell6] if not KAGGLE else [cell2, cell3, cell4, cell5, cell6]
for s in cells:
    compile(s, "<cell>", "exec")
if not KAGGLE:
    out = ROOT / "kaggle/colab/alt-step3a"
    out.mkdir(parents=True, exist_ok=True)
    (out / "cells.json").write_text(json.dumps(cells))
    print(f"wrote {out / 'cells.json'}: {len(cells)} cells, {sum(map(len, cells)) // 1000} kB | scale {a.scale} | n {a.n}")
else:
    assert not any("/content" in s for s in cells), "a Colab path in a Kaggle cell"
    _meta = json.loads((a.src / "kernel-metadata.json").read_text())
    md = (f"# e023-step3a-testprobe: E023 Step 3a, can E4B write a useful test for a bug\n"
          f"bundle-testprobe (locator_a writes the packet and a test; probe_check runs it on the original code and with "
          f"the official fix), {a.n} pool tasks from the y and z packs, concurrency {a.concurrency}, time scale {a.scale}, "
          f"no new task after {a.hours} h. Built by `kaggle/colab/alt_step3a_build.py --target kaggle`. "
          "Output: step3a.tgz, step3a-report.json.")
    nb = {"nbformat": 4, "nbformat_minor": 5,
          "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                       "language_info": {"name": "python"}},
          "cells": [{"cell_type": "markdown", "metadata": {}, "source": md}] +
                   [{"cell_type": "code", "metadata": {}, "source": s, "outputs": [], "execution_count": None} for s in cells]}
    out = ROOT / "kaggle/e023-step3a"
    out.mkdir(parents=True, exist_ok=True)
    (out / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": "ozdogant/e023-step3a-testprobe", "title": "e023 step3a testprobe", "code_file": "notebook.ipynb",
        "language": "python", "kernel_type": "notebook", "is_private": True, "enable_gpu": True, "enable_tpu": False,
        "enable_internet": False, "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"],
        "competition_sources": ["gemma-4-developer-agent"], "kernel_sources": PACKS,
        "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
        "docker_image": _meta["docker_image"], "machine_shape": "NvidiaL4"}, indent=2))
    print(f"wrote {out}: {len(cells)} code cells, {sum(map(len, cells)) // 1000} kB | scale {a.scale} | "
          f"concurrency {a.concurrency} | n {a.n}")
