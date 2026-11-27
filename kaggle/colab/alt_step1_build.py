#!/usr/bin/env python3
"""E023 'alternative' Step 1: harness mechanics probe on Colab (one L4, base E4B, no LoRA).

    .venv/bin/python -I kaggle/colab/alt_step1_build.py --from kaggle/colab/b-r3c/cells.json

Two arms on pool tasks picked at run time (seeded) from packs y-s1 and z-s1: 'main' = the bundle as specified on 6
tasks; 'nosubmit' = the probe build (finalizer without submit_patch, told to stop after select_best) on 3 other tasks,
so the harness's continuation nudges restart the SequentialAgent. The wall-clock gates are scaled by TIME_SCALE (2.5,
as agent_eval scales the harness time limit on one L4). After each arm the per-task state dirs (/tmp/alt_*) are
copied out. The report (step1-report.json, printed) is built from the request logs first, so it exists even when the
sandbox's /tmp state is gone: per stage invocation the calls, tool calls, skill outputs and how it ended; then the
four mechanics and the stop rule (no workspace corruption, no runaway loop, clean stage ends).
Output: private dataset ozdogant/alt-step1-out (step1.tgz with student/ + alt_state/, step1-report.json).
"""
import argparse
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ap = argparse.ArgumentParser()
ap.add_argument("--from", dest="src", type=Path, required=True)
ap.add_argument("--scale", type=float, default=2.5)
ap.add_argument("--n-main", type=int, default=6)
ap.add_argument("--n-nosubmit", type=int, default=3)
ap.add_argument("--concurrency", type=int, default=2)
a = ap.parse_args()
c = json.loads(a.src.read_text())
assert len(c) == 7 and c[1].startswith("SOURCES = ") and "WHEELHOUSE_DIR" in c[2]
PACKS = ["ozdogant/pool-env-pack-y-s1", "ozdogant/pool-env-pack-z-s1"]


def bundle_files(d: Path) -> dict:
    out = {}
    for p in sorted(d.rglob("*")):
        if p.is_file() and "__pycache__" not in p.parts:
            t = p.read_text()
            if p.name == "alt_state.py":
                old = 'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "1.0"))'
                assert old in t
                t = t.replace(old, f'TIME_SCALE = float(os.environ.get("ALT_TIME_SCALE", "{a.scale}"))')
                assert t.count('STATE_ROOT = ""\n') == 1
                t = t.replace('STATE_ROOT = ""\n', 'STATE_ROOT = "/content/kaggle/working/alt_live"  # Colab probe: outside the sandbox tmp\n')
            out[str(p.relative_to(d))] = t
    return out


E = ROOT / "experiments/E023-alternative"
FILES = bundle_files(E / "bundle")
FILES_NS = bundle_files(E / "bundle-nosubmit")

_pat_old = "    pat = r'(pool-env\\.tar\\.gz|pool-data\\.tar|pack\\.json)$' if 'pool-env-pack' in k else r'.*(adapter_model\\.safetensors|adapter_config\\.json|training_meta\\.json|\\.json|\\.tgz)$'"
assert _pat_old in c[1], "download pattern line changed"
c1 = c[1].replace(_pat_old, "    pat = r'(pool-env\\.tar\\.gz|pool-data\\.tar|pack\\.json)$'  # pool packs only")
lines = c1.split("\n")
cell1 = "\n".join([f"SOURCES = {{'datasets': ['metric/gemma-4-developer-agent-wheelhouse'], 'kernels': {PACKS!r}, "
                   "'models': ['google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2'], 'competition': True}",
                   "DATASET = 'alt-step1-out'", "OUTPUTS = ['step1.tgz', 'step1-report.json']"] + lines[3:])
c2 = c[2].split("\n")
assert c2[0].startswith("HOURS") and c2[1].startswith("CONCURRENCY") and c2[2].startswith("TIME_SCALE")
cell2 = "\n".join(["HOURS = 3.0", f"CONCURRENCY = {a.concurrency}", f"TIME_SCALE = {a.scale}"] + c2[3:])

h = c[3].split("\n")
heads = ["TOOLS = ", "FILES = ", "ADAPTER = ", "FALLBACK_FILES = ", "PROBE_DATA = ", "IDS = ", "ARMS = ", "HINTS = ",
         "PROVENANCE = "]
for i, p in enumerate(heads):
    assert h[i].startswith(p), (i, h[i][:40])
body = "\n".join(h[len(heads):])
old_ids = "RUN_IDS = [i for i in IDS if i in valid and i in tasks]"
assert old_ids in body
_lnk = "os.symlink(DATA / 'wheels', POOL / 'wheels')"
assert _lnk in body
body = body.replace(_lnk, "if not (POOL / 'wheels').is_symlink():  # a re-run of this cell keeps the first link\n    " + _lnk)
body = body.replace(old_ids, (
    "import random\n"
    "_pick = sorted(i for i in valid if i in tasks)\n"
    "random.Random(23).shuffle(_pick)\n"
    f"IDS_MAIN, IDS_NS = sorted(_pick[:{a.n_main}]), sorted(_pick[{a.n_main}:{a.n_main + a.n_nosubmit}])\n"
    "RUN_IDS = IDS_MAIN + IDS_NS\n"
    "IDS = list(RUN_IDS)  # the template prints len(IDS)\n"
    "(W / 'ids-main.txt').write_text(''.join(i + '\\n' for i in IDS_MAIN))\n"
    "(W / 'ids-nosubmit.txt').write_text(''.join(i + '\\n' for i in IDS_NS))\n"
    "print('main tasks', IDS_MAIN, '| nosubmit tasks', IDS_NS, flush=True)"))
body = body[:body.index("if HINTS:")].rstrip()
_a, _b = body.index("if ADAPTER:"), body.index("sys.path.insert(0, str(W))")
body = body[:_a] + body[_b:]  # the template's adapter copy: E023 Steps 1-4 have no adapter  # the template's hinted-rerun block: E023 has no hints, so it is cut
cell3 = "\n".join([h[0], "FILES = " + repr(FILES), "FILES_NS = " + repr(FILES_NS), "ADAPTER = None",
                   "FALLBACK_FILES = None", "PROBE_DATA = ''", "IDS = None", "ARMS = ['main', 'nosubmit']",
                   "PROVENANCE = {'kind': 'E023 alternative Step 1 mechanics probe', 'student_arm': 'E023-alternative', "
                   f"'time_scale': {a.scale}, 'arms': ['main', 'nosubmit']}}", body,
                   "B2 = W / 'bundle-nosubmit'",
                   "for rel, src in FILES_NS.items():",
                   "    (B2 / rel).parent.mkdir(parents=True, exist_ok=True); (B2 / rel).write_text(src)",
                   "print('bundles written:', B, B2, flush=True)"])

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
    BUN = B if ARM == 'main' else B2
    OUT = W / 'student' / ARM
    argv = [sys.executable, str(W / 'agent_eval.py'), 'run', '--bundle', str(BUN), '--data', str(POOL),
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

cell5 = r'''# Mechanics report: from the request logs (always there), the results, the patches and the copied state dirs
import re
from collections import Counter
MARK = ['RECORDED', 'FIX:', 'ERROR:', 'TIME_GATE_SKIP', 'RESERVE_BUDGET', 'FINAL_LOCKED', 'STAGE_COMPLETE',
        'PACKET WRITTEN', 'REJECTED', 'APPLIED', 'TIE:', 'NO_VALID_CANDIDATE', 'BASELINE recorded']
def stage_of(call):
    sysm = next((m for m in call['messages'] if m.get('role') == 'system'), {})
    t = sysm.get('content') if isinstance(sysm.get('content'), str) else json.dumps(sysm.get('content'))
    m = re.search(r'Your stage: (patcher_\d)', t or '') or re.search(r'You are (locator_a|locator_b)\b', t or '')
    if m:
        return m.group(1)
    return 'finalizer' if 'You are the finalizer' in (t or '') else 'other'
def text_of(c):
    return c if isinstance(c, str) else json.dumps(c)
def calls_of(resp):
    msg = (resp.get('choices') or [{}])[0].get('message') or {}
    out = []
    for tc in msg.get('tool_calls') or []:
        fn = tc.get('function') or {}
        args = fn.get('arguments')
        try:
            args = json.loads(args) if isinstance(args, str) else (args or {})
        except ValueError:
            args = {'raw': str(args)[:200]}
        out.append({'name': fn.get('name'), 'file_path': args.get('file_path'), 'skill': args.get('skill_name'),
                    'args': args.get('args'), 'full': args, 'id': tc.get('id')})
    return out, (msg.get('content') or '')
pool_tasks = {json.loads(l)['instance_id']: json.loads(l) for l in open(POOL / 'tasks.jsonl')}
REPORT = {'arms': {}, 'time_scale': TIME_SCALE}
for ARM in ARMS:
    OUT = W / 'student' / ARM
    res = {json.loads(l)['instance_id']: json.loads(l) for l in open(OUT / 'results.jsonl')} if (OUT / 'results.jsonl').exists() else {}
    tres = {json.loads(l)['instance_id']: json.loads(l) for l in open(OUT / 'task_results.jsonl')} if (OUT / 'task_results.jsonl').exists() else {}
    # state dir -> task: the sandbox makes a fresh git commit, so HEAD never equals base_commit (run 2). Match by the repo
    # name in the recorded target paths, then by start time (baseline vs the task's first request; 2 tasks run at once)
    arm_ids = [l.strip() for l in open(W / f'ids-{ARM}.txt') if l.strip()]
    first_t = {}
    for i in arm_ids:
        lg = OUT / 'requests' / f'{i}.jsonl'
        ts = [json.loads(l)['t'] for l in open(lg) if l.strip()] if lg.exists() else []
        first_t[i] = min(ts) if ts else None
    states, left = {}, set(arm_ids)
    for d in sorted((W / 'alt_state' / ARM).glob('alt_*')):
        try:
            b = json.loads((d / 'baseline_state.json').read_text())
            stj = json.loads((d / 'stage_state.json').read_text()) if (d / 'stage_state.json').exists() else {}
            paths = ' '.join(x for t in (stj.get('targets') or {}).values() for x in (t.get('sites') or []))
            tok = lambda i: i.split('__')[1].rsplit('-', 1)[0].replace('-', '_').lower()
            cands = [i for i in left if tok(i) in paths.lower()] or [i for i in left if first_t.get(i)]
            if not cands:
                continue
            iid = min(cands, key=lambda i: abs((first_t.get(i) or 0) - b['task_start_ts']))
            states[iid] = d
            left.discard(iid)
        except Exception:
            pass
    tasks_out = {}
    for iid in [l.strip() for l in open(W / f'ids-{ARM}.txt') if l.strip()]:
        log = OUT / 'requests' / f'{iid}.jsonl'
        calls = sorted((json.loads(l) for l in open(log) if l.strip()), key=lambda c: c['t']) if log.exists() else []
        inv = []  # stage invocations: consecutive calls of one stage
        for cl in calls:
            s = stage_of(cl)
            if s == 'other':
                continue
            if not inv or inv[-1]['stage'] != s or (cl['messages'] and len([m for m in cl['messages'] if m.get('role') == 'tool']) == 0
                                                    and inv[-1]['n'] > 0 and inv[-1]['last_tools'] > 0):
                inv.append({'stage': s, 'n': 0, 'calls': [], 'outputs': [], 'last_tools': 0, 'mem_ok': True, 'isolated': True, 'end': None})
            iv = inv[-1]
            tools_in_ctx = [m for m in cl['messages'] if m.get('role') == 'tool']
            if iv['n'] == 0:
                iv['isolated'] = len(tools_in_ctx) == 0 and not any(m.get('role') == 'assistant' for m in cl['messages'])
            elif len(tools_in_ctx) < iv['last_tools']:
                iv['mem_ok'] = False
            iv['last_tools'] = len(tools_in_ctx)
            iv['outputs'] = [text_of(m.get('content'))[:600] for m in tools_in_ctx]
            cs, txt = calls_of(cl['response'])
            iv['calls'] += [f"{x['name']}:{x['file_path'] or ''}" for x in cs]
            # the whole arguments object: run 3 keyed edit_file on its absent 'args', so 3 different edits counted as a loop
            iv.setdefault('sigs', []).extend(f"{x['name']}:{json.dumps(x['full'], sort_keys=True)}" for x in cs)
            iv.setdefault('raw_calls', []).extend(cs)
            iv['n'] += 1
            iv['end'] = 'tool' if cs else ('DONE' if 'DONE' in txt.upper() else 'text:' + txt.strip()[:60])
            iv['last_raw'] = cs
        for iv in inv:
            iv['marks'] = sorted({m for o in iv['outputs'] for m in MARK if m in o})
            reps = Counter(iv.get('sigs', []))  # the same call with the same args (run 1 counted nav.py search/read/write as one)
            iv['runaway_prereg'] = iv['n'] > 15 or any(v >= 3 for v in reps.values())  # the rule as registered for Step 1
            # counter fix (user, after run 4): eval_candidate.py takes no args, so edit -> FIX -> edit -> FIX -> edit ->
            # RECORDED (the designed repair path) looked like 3 identical calls. It counts as a loop only when it runs 3
            # times with no edit made in between; every other call keeps the whole-arguments rule.
            reps = Counter(x for x in iv.get('sigs', []) if 'eval_candidate.py' not in x)
            outs, run_, stuck = iv['outputs'], 0, False
            for k, x in enumerate(iv.get('raw_calls', [])):
                o = outs[k] if k < len(outs) else ''
                if '"stdout": "EDIT MADE' in o or (x['name'] == 'edit_file' and '"status": "ok"' in o):
                    run_ = 0
                if str(x['file_path'] or '').endswith('eval_candidate.py'):
                    run_ += 1
                    stuck = stuck or run_ >= 3
            iv['runaway'] = iv['n'] > 15 or any(v >= 3 for v in reps.values()) or stuck
            iv['edit_file_calls'] = sum(1 for x in iv.get('raw_calls', []) if x['name'] == 'edit_file')  # no stage declares it now
            stop = ('STAGE_COMPLETE', 'TIME_GATE_SKIP', 'RESERVE_BUDGET', 'RECORDED', 'PACKET WRITTEN') + (() if iv['stage'] == 'finalizer' else ('FINAL_LOCKED',))
            first = next((k for k, o in enumerate(iv['outputs']) if any(x in o for x in stop)), None)
            iv['calls_after_stop'] = max(0, len(iv['calls']) - first - 1) if first is not None else 0
            rc = iv.pop('raw_calls', [])
            iv['bad_tool_name'] = sum(1 for x in rc if x['name'] not in ('run_skill_script', 'edit_file', 'read_file', 'write_file', 'run_command', 'get_status', 'submit_patch', 'list_skills', 'load_skill', 'load_skill_resource', 'get_code_neighbors', 'search_similar_code', 'get_code_subgraph'))
            iv['nav_no_mode'] = sum(1 for x in rc if (x['file_path'] or '').endswith('nav.py') and not (isinstance(x['args'], dict) and 'mode' in x['args']))
            iv['script_not_found'] = sum(o.count('SCRIPT_NOT_FOUND') for o in iv['outputs'])
            iv.pop('sigs', None)
            iv['clean_end'] = iv['end'] == 'DONE' or (iv['stage'] == 'finalizer' and any('submit_patch' in x for x in iv['calls']))
            iv['first_call_enter'] = bool(iv['calls']) and iv['calls'][0].startswith('run_skill_script:scripts/enter_')
            del iv['last_raw']
        for k, iv in enumerate(inv):  # info: a text reply ends a stage and the next one starts (still an unclean end)
            iv['text_end_next_started'] = str(iv['end']).startswith('text:') and k + 1 < len(inv)
        r, tr = res.get(iid, {}), tres.get(iid, {})
        st, final, winner_diff = None, None, None
        if iid in states:
            d = states[iid]
            st = json.loads((d / 'stage_state.json').read_text()) if (d / 'stage_state.json').exists() else None
            final = json.loads((d / 'FINAL').read_text()) if (d / 'FINAL').exists() else None
            if final and final.get('winner') and (d / 'pool' / f"cand_{final['winner']}.diff").exists():
                winner_diff = (d / 'pool' / f"cand_{final['winner']}.diff").read_text()
        pf = OUT / 'patches' / f"{iid.replace('/', '__')}.patch"
        patch = pf.read_text() if pf.exists() else ''
        norm = lambda x: re.sub(r'^(index|diff --git) .*$', '', x or '', flags=re.M).strip()
        tasks_out[iid] = {
            'resolved': r.get('resolved'), 'ended_by': r.get('ended_by'), 'agent_min': r.get('agent_min'),
            'llm_calls': tr.get('total_llm_calls', r.get('llm_calls')), 'tool_calls': tr.get('tool_calls'),
            'patch_bytes': len(patch), 'state_found': iid in states,
            'n_candidates': len(list((states[iid] / 'pool').glob('cand_*.json'))) if iid in states and (states[iid] / 'pool').exists() else None,
            'deadline_stops': sum(1 for e in (st or {}).get('events', []) if e.get('kind') == 'deadline'),
            'locator_a_invocations': sum(1 for iv in inv if iv['stage'] == 'locator_a'),
            'final': final, 'patch_equals_winner': (norm(patch) == norm(winner_diff)) if winner_diff is not None else None,
            'stages': [{k: iv[k] for k in ('stage', 'n', 'calls', 'end', 'clean_end', 'runaway', 'runaway_prereg', 'mem_ok', 'isolated',
                                           'first_call_enter', 'marks', 'calls_after_stop', 'bad_tool_name', 'nav_no_mode', 'script_not_found',
                                           'edit_file_calls', 'text_end_next_started')} for iv in inv],
            'state_events': (st or {}).get('events', [])[-80:], 'calls_by_stage': (st or {}).get('calls_by_stage')}
    REPORT['arms'][ARM] = tasks_out
allt = [t for arm in REPORT['arms'].values() for t in arm.values()]
alliv = [iv for t in allt for iv in t['stages']]
ns = list(REPORT['arms'].get('nosubmit', {}).values())
mech = {
    '1_restart_final_lock': {
        'nosubmit_tasks': len(ns), 'restarted': sum(1 for t in ns if t['locator_a_invocations'] > 1),
        'final_written': sum(1 for t in ns if t['final']), 'patch_kept_after_restart': sum(1 for t in ns if t['patch_equals_winner']),
        'patch_compared': sum(1 for t in ns if t['patch_equals_winner'] is not None)},
    '2_budgets': {'max_tool_calls': max([t['tool_calls'] or 0 for t in allt] or [0]), 'max_llm_calls': max([t['llm_calls'] or 0 for t in allt] or [0]),
                  'tasks_hitting_caps': sum(1 for t in allt if t['ended_by'] in ('tool_cap', 'turn_cap', 'time_cap')),
                  'ended_by': dict(Counter(t['ended_by'] for t in allt))},
    '3_arming_isolation': {'stage_invocations': len(alliv), 'first_call_is_enter': sum(iv['first_call_enter'] for iv in alliv),
                           'isolated_context': sum(iv['isolated'] for iv in alliv), 'intra_stage_memory_ok': sum(iv['mem_ok'] for iv in alliv),
                           'unarmed_ERROR': sum('ERROR:' in iv['marks'] for iv in alliv),
                           'STAGE_COMPLETE_seen': sum('STAGE_COMPLETE' in iv['marks'] for iv in alliv)},
    '4_diff_preservation': {'tasks': len(allt), 'state_dirs_recovered': sum(t['state_found'] for t in allt),
                            'main_patch_equals_winner': sum(1 for t in REPORT['arms'].get('main', {}).values() if t['patch_equals_winner']),
                            'main_compared': sum(1 for t in REPORT['arms'].get('main', {}).values() if t['patch_equals_winner'] is not None),
                            'empty_patch_with_candidates': sum(1 for t in allt if t['patch_bytes'] == 0 and (t.get('n_candidates') or 0) > 0),
                            'deadline_stops': sum(t.get('deadline_stops') or 0 for t in allt)},
    '5_termination': {'clean_ends': sum(iv['clean_end'] for iv in alliv), 'runaway': sum(iv['runaway'] for iv in alliv),
                      'runaway_preregistered': sum(iv['runaway_prereg'] for iv in alliv),
                      'info_stages_over_15_calls': sum(iv['n'] > 15 for iv in alliv),
                      'info_text_end_next_started': sum(iv['text_end_next_started'] for iv in alliv),
                      'invocations': len(alliv)},
    '6_tool_use': {'packets_written': sum('PACKET WRITTEN' in iv['marks'] for iv in alliv),
                   'tasks_with_target_a': sum(1 for t in allt if any(iv['stage'] == 'locator_a' and 'PACKET WRITTEN' in iv['marks'] for iv in t['stages'])),
                   'candidates_recorded': sum('RECORDED' in iv['marks'] for iv in alliv),
                   'bad_tool_name_calls': sum(iv['bad_tool_name'] for iv in alliv), 'nav_calls_without_mode': sum(iv['nav_no_mode'] for iv in alliv),
                   'script_not_found': sum(iv['script_not_found'] for iv in alliv), 'calls_after_stop_signal': sum(iv['calls_after_stop'] for iv in alliv),
                   'builtin_edit_file_calls': sum(iv['edit_file_calls'] for iv in alliv)},
    'stage_marks': dict(Counter(m for iv in alliv for m in iv['marks'])),
    'time_gate_skips_by_stage': dict(Counter(iv['stage'] for iv in alliv if 'TIME_GATE_SKIP' in iv['marks'])),
    'resolved': {arm: sum(1 for t in v.values() if t['resolved']) for arm, v in REPORT['arms'].items()}}
corrupt = (mech['1_restart_final_lock']['patch_compared'] - mech['1_restart_final_lock']['patch_kept_after_restart']) + \
          (mech['4_diff_preservation']['main_compared'] - mech['4_diff_preservation']['main_patch_equals_winner'])
mech['STOP_RULE'] = {'workspace_corruption': corrupt, 'runaway_loops': mech['5_termination']['runaway'],
                     'runaway_loops_preregistered': mech['5_termination']['runaway_preregistered'],
                     'unclean_stage_ends': mech['5_termination']['invocations'] - mech['5_termination']['clean_ends'],
                     'restart_seen': mech['1_restart_final_lock']['restarted'] > 0,
                     'isolation_and_memory_all_ok': mech['3_arming_isolation']['isolated_context'] == len(alliv) == mech['3_arming_isolation']['intra_stage_memory_ok']}
mech['STOP_RULE']['PASS'] = (corrupt == 0 and mech['STOP_RULE']['runaway_loops'] == 0 and mech['STOP_RULE']['unclean_stage_ends'] == 0
                             and mech['STOP_RULE']['restart_seen'] and mech['STOP_RULE']['isolation_and_memory_all_ok'])
REPORT['mechanics'] = mech
(W / 'step1-report.json').write_text(json.dumps(REPORT, indent=1, default=str))
for arm, v in REPORT['arms'].items():
    print(f'\n=== {arm} ===')
    for iid, t in v.items():
        print(f"{iid}: resolved {t['resolved']} ended {t['ended_by']} {t['agent_min']} min llm {t['llm_calls']} tools {t['tool_calls']} "
              f"patch {t['patch_bytes']}B restarts {t['locator_a_invocations'] - 1} winner {(t['final'] or {}).get('winner')} same-as-winner {t['patch_equals_winner']}")
        for s in t['stages']:
            print(f"    {s['stage']:10} calls {s['n']:2} end {str(s['end'])[:24]:24} clean {s['clean_end']!s:5} iso {s['isolated']!s:5} "
                  f"mem {s['mem_ok']!s:5} {','.join(s['marks'])}")
print('\nMECHANICS', json.dumps({k: v for k, v in mech.items() if k != 'STOP_RULE'}, indent=1))
print('STOP RULE', json.dumps(mech['STOP_RULE']))'''

cell6 = r'''import tarfile
with tarfile.open(W / 'step1.tgz', 'w:gz') as tf:
    for n in ('student', 'alt_state', 'provenance.json', 'server_info.json', 'vllm.log', 'run-main.log', 'run-nosubmit.log',
              'ids-main.txt', 'ids-nosubmit.txt'):
        if (W / n).exists():
            tf.add(W / n, arcname=n)
''' + c[6]

cells = [c[0], cell1, cell2, cell3, cell4, cell5, cell6]
for s in cells:
    compile(s, "<cell>", "exec")
out = ROOT / "kaggle/colab/alt-step1"
out.mkdir(parents=True, exist_ok=True)
(out / "cells.json").write_text(json.dumps(cells))
print(f"wrote {out / 'cells.json'}: {len(cells)} cells, {sum(map(len, cells)) // 1000} kB | scale {a.scale}")
