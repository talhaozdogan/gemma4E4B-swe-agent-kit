"""Build the E4B LoRA trainer notebooks: `python kaggle/trainer/build.py --mode cpu-check|smoke|train`.

Embeds training/sft/train_lora.py, training/sft/convert.py, tools/serving_check.py, tools/agent_eval.py,
tools/scorer_env.py and the E014 bundle verbatim; installs the competition wheelhouse (torch, transformers 5.13.1,
compressed-tensors, vLLM 0.19.1) as the Getting Started notebook does. Writes kaggle/trainer/<mode>/.

cpu-check (CPU session, no GPU quota):
  1. Template fidelity: convert.py's jinja render vs transformers apply_chat_template on a synthetic agent
     conversation (tool calls with nested and quoted arguments, tool responses, thoughts, final answer), and
     tokenizers-library ids vs the HF tokenizer's.
  2. train_lora.py on CPU: QAT checkpoint decompressed to bf16, manual int4 unpack of one q_proj vs the
     decompressed weight, chunked-head logits vs the model's own, one 256-token LoRA step, adapter saved.
  3. Saved adapter keys and shapes vs serving_check.make_probe_adapter's (the format vLLM loaded on Oct 29).
smoke (4x L4, about 1.2 quota h):
  1. train_lora.py random-token steps at 4k-32k tokens: peak memory per GPU and seconds per step.
  2. Serving gate on that adapter (lora_B random, so outputs must change) in the E014 bundle as
     adapters/main_lora with `adapter: main_lora`, served with the scorer's flags (agent_eval.vllm_server):
     serving_check.checks (5 greedy diffs, ~28k-token prompt, tokens/s).
  3. Wire-format fidelity: vLLM's /tokenize on OpenAI-format messages (arguments as JSON strings; thoughts as
     `reasoning`, `reasoning_content`, both or none) vs convert.py's render, so we know what context vLLM builds.
train (4x L4): `--mode train --name NAME --data-dataset OWNER/SLUG [--hours 10 --lr 1e-4 --epochs 1 ...]`
  train_lora.py on the convert.py rows of a private Kaggle dataset (one or more *.jsonl), stopping after the step
  that crosses the deadline; then the same serving gate on the trained adapter, plus (since adapter v1 passed it
  while having stopped thinking) serving_check.parity (vLLM prompt logprobs vs train_lora's HF loss on 4 rows, base
  and adapter; gross mismatch > 0.15 nats fails) and serving_check.behavior_probe (48 turn starts: the adapter must
  think at >= 80% of base's rate and repeat its previous call at most 10 points more often, or the gate fails).
  Output train-run/adapter/ (PEFT files + training_meta.json), train_log.jsonl, parity_hf.json, report.json;
  attach the kernel to an A/B run via kernel_sources.
  Plan B Phase 2 (RL rows of training/b/rl.py): `--weights` (loss times each row's advantage; train_lora refuses
  weighted rows without it), `--order shuffle`, `--init-from OWNER/KERNEL:PATH:SHA256` (continue from a trained
  adapter, e.g. the B-SFT adapter: that kernel is attached and the adapter is found by its sha256).
"""
import argparse
import json
from pathlib import Path

HERE = Path(__file__).parent
ROOT = HERE.parent.parent
ap = argparse.ArgumentParser()
ap.add_argument("--mode", choices=("cpu-check", "smoke", "train"), required=True)
ap.add_argument("--name", help="train: kernel ozdogant/trainer-<name>")
ap.add_argument("--data-dataset", help="train: private Kaggle dataset OWNER/SLUG with convert.py rows (*.jsonl)")
ap.add_argument("--hours", type=float, default=10.0, help="train: no new step after this many hours of the session")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--epochs", type=int, default=1)
ap.add_argument("--rank", type=int, default=16)
ap.add_argument("--alpha", type=int, default=16)
ap.add_argument("--grad-accum", type=int, default=8)
ap.add_argument("--bundle", default="E014-check-patch-skill")
ap.add_argument("--smoke-lengths", default="4096,8192,16384,24576,32768")
ap.add_argument("--weights", action="store_true", help="train: RL rows, loss times each row's weight (advantage)")
ap.add_argument("--order", choices=("short-first", "shuffle"), default="short-first")
ap.add_argument("--init-from", help="train: OWNER/KERNEL:PATH:SHA256 of an adapter to continue from")
a = ap.parse_args()
INIT = None
if a.init_from:
    kernel, path, sha = a.init_from.rsplit(":", 2)
    assert "/" in kernel and len(sha) == 64, "--init-from OWNER/KERNEL:PATH:SHA256"
    INIT = {"kernel": kernel, "path": path, "sha256": sha}

FILES = {n: (ROOT / p).read_text() for n, p in {
    "train_lora.py": "training/sft/train_lora.py", "convert.py": "training/sft/convert.py",
    "serving_check.py": "tools/serving_check.py", "agent_eval.py": "tools/agent_eval.py",
    "scorer_env.py": "tools/scorer_env.py", "bcore.py": "training/b/bcore.py"}.items()}
BUNDLE = ROOT / "experiments" / a.bundle / "bundle"
BUNDLE_FILES = {str(p.relative_to(BUNDLE)): p.read_text() for p in sorted(BUNDLE.rglob("*"))
                if p.is_file() and "__pycache__" not in p.parts}
GPU = a.mode in ("smoke", "train")
if a.mode == "train":
    assert a.name and a.data_dataset, "--mode train needs --name and --data-dataset"

setup = r'''import glob, importlib, json, os, re, shutil, subprocess, sys, time
from pathlib import Path
T0 = time.time()
W = Path('/kaggle/working')
GPU = ''' + repr(GPU) + r'''
gpus = subprocess.run(['nvidia-smi', '-L'], capture_output=True, text=True).stdout if shutil.which('nvidia-smi') else ''
print(gpus or 'no GPU')
if GPU:
    assert gpus.count('L4') == 4, 'need 4x L4; wrong accelerator, stopping before any work'
for k, v in {'TRANSFORMERS_NO_TF': '1', 'TRANSFORMERS_NO_FLAX': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_HUB_OFFLINE': '1',
             'VLLM_NO_USAGE_STATS': '1', 'VLLM_WORKER_MULTIPROC_METHOD': 'spawn', 'VLLM_ENGINE_READY_TIMEOUT_S': '1200',
             'VLLM_MEMORY_PROFILER_ESTIMATE_CUDAGRAPHS': '1', 'NCCL_DEBUG': 'WARN', 'LITELLM_LOCAL_MODEL_COST_MAP': 'True',
             'LITELLM_TELEMETRY': 'False', 'LITELLM_LOG': 'WARNING', 'OPENAI_API_KEY': 'EMPTY', 'LOCAL_API_KEY': 'EMPTY',
             'PYTORCH_CUDA_ALLOC_CONF': 'expandable_segments:True', 'OTEL_SDK_DISABLED': 'true'}.items():
    os.environ.setdefault(k, v)
WHEELHOUSE_DIR = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent-wheelhouse', recursive=True))[0])
for pth in glob.glob('/usr/local/lib/python*/*-packages/*cutlass*.pth'):
    try: os.unlink(pth)
    except OSError: pass
tmp_whl = Path('/tmp/wheelhouse'); tmp_whl.mkdir(parents=True, exist_ok=True)
for w in WHEELHOUSE_DIR.glob('*.whl'):
    if 'cutlass' in w.name.lower(): continue
    name = w.name.replace('cu128', '+cu128') if ('cu128' in w.name and '+' not in w.name) else w.name
    if not (tmp_whl / name).exists(): os.symlink(w, tmp_whl / name)
wheels = sorted(str(w) for w in tmp_whl.glob('*.whl'))
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '--no-deps', '--force-reinstall', *wheels], check=True)
importlib.invalidate_caches()
(W / 'pip-freeze.txt').write_text(subprocess.run([sys.executable, '-m', 'pip', 'freeze'], capture_output=True, text=True).stdout)
MODEL_PATH = Path('/kaggle/input/models/google/gemma-4/other/gemma-4-e4b-it-qat-w4a16-ct/2')
if not MODEL_PATH.exists():
    MODEL_PATH = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-e4b-it-qat-w4a16-ct/*/config.json', recursive=True))[0]).parent
print('model', MODEL_PATH, sorted(p.name for p in MODEL_PATH.iterdir()), '| wheels', len(wheels), f'| setup {time.time() - T0:.0f} s')'''

write = "\n".join([
    "FILES = " + repr(FILES),
    "BUNDLE_FILES = " + repr(BUNDLE_FILES),
    r'''for n, src in FILES.items(): (W / n).write_text(src)
sys.path.insert(0, str(W))
BUNDLE = W / 'bundle'
for rel, src in BUNDLE_FILES.items():
    (BUNDLE / rel).parent.mkdir(parents=True, exist_ok=True); (BUNDLE / rel).write_text(src)
REPORT = {'mode': ''' + repr(a.mode) + r'''}
def save_report():
    (W / 'report.json').write_text(json.dumps(REPORT, indent=1, default=str))
import convert, train_lora, serving_check
assert train_lora.TARGET_REGEX == serving_check.TARGET_REGEX
convert.MODEL_DIR = MODEL_PATH  # template() and the tokenizer read the checkpoint's own files
TOOLS = [
  {'type': 'function', 'function': {'name': 'run_command', 'description': 'Run a shell command in /workspace.',
   'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'}, 'timeout': {'type': 'integer'}},
                  'required': ['command']}}},
  {'type': 'function', 'function': {'name': 'edit_file', 'description': 'Replace old_string with new_string.',
   'parameters': {'type': 'object', 'properties': {'path': {'type': 'string'}, 'old_string': {'type': 'string'},
                  'new_string': {'type': 'string'}}, 'required': ['path', 'old_string', 'new_string']}}},
  {'type': 'function', 'function': {'name': 'submit_patch', 'description': 'Submit the patch.',
   'parameters': {'type': 'object', 'properties': {'summary': {'type': 'string'}, 'files': {'type': 'array',
                  'items': {'type': 'string'}}}, 'required': ['summary']}}}]
EDIT = {'path': 'pkg/mod.py', 'old_string': "    return x.get('a')\n", 'new_string': '    return x.get("a", {"b": [1, 2]})  # é\n'}
def conversation(wire, thought_field):
    """A synthetic two-step agent run. wire: OpenAI format as the scorer's client sends it (arguments as JSON
    strings); else the normalised form convert.py renders (arguments as dicts, thoughts under 'reasoning')."""
    def call(i, name, args):
        return {'id': f'c{i}', 'type': 'function', 'function': {'name': name,
                'arguments': json.dumps(args) if wire else args}}
    def asst(thought, calls):
        m = {'role': 'assistant', 'content': '', 'tool_calls': calls}
        if thought and thought_field in ('reasoning', 'both'): m['reasoning'] = thought
        if thought and thought_field in ('reasoning_content', 'both'): m['reasoning_content'] = thought
        return m
    return [
        {'role': 'system', 'content': 'You are a coding agent.\nUse the tools; submit with submit_patch.'},
        {'role': 'user', 'content': "Fix pkg/mod.py: `f({})` returns None instead of {'b': [1, 2]}."},
        asst('Run the failing call first.', [call(1, 'run_command', {'command': 'python -c "import pkg.mod as m; print(m.f({}))"', 'timeout': 60})]),
        {'role': 'tool', 'tool_call_id': 'c1', 'name': 'run_command', 'content': json.dumps({'status': 'ok', 'output': 'None\n'})},
        asst('Edit the default, then submit.', [call(2, 'edit_file', EDIT), call(3, 'run_command', {'command': 'pytest -q tests/test_mod.py'})]),
        {'role': 'tool', 'tool_call_id': 'c2', 'name': 'edit_file', 'content': json.dumps({'status': 'ok'})},
        {'role': 'tool', 'tool_call_id': 'c3', 'name': 'run_command', 'content': json.dumps({'status': 'ok', 'output': '1 passed'})},
    ]
print('files written; bundle', len(BUNDLE_FILES), 'files')''',
])

fidelity = r'''# Template fidelity: convert.py's jinja environment vs transformers' apply_chat_template
from transformers import AutoTokenizer
from tokenizers import Tokenizer
hf = AutoTokenizer.from_pretrained(MODEL_PATH)
tk = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
render = convert.template()
msgs = conversation(False, 'reasoning')
final = {'role': 'assistant', 'content': 'Fixed: f() now returns the default dict.', 'reasoning': 'Tests pass.'}
fid = []
for label, m, gen in (('prompt', msgs[:2], True), ('mid-run', msgs, True), ('finished', msgs + [final], False)):
    for thinking in (True, False):
        ours = render(m, TOOLS, gen, thinking)
        theirs = hf.apply_chat_template(m, tools=TOOLS, add_generation_prompt=gen, tokenize=False, enable_thinking=thinking)
        ids_ours = tk.encode(ours, add_special_tokens=False).ids
        ids_hf = hf(ours, add_special_tokens=False)['input_ids']
        r = {'case': label, 'thinking': thinking, 'text_equal': ours == theirs, 'ids_equal': ids_ours == ids_hf,
             'tokens': len(ids_ours)}
        if ours != theirs:
            i = next((k for k, (x, y) in enumerate(zip(ours, theirs)) if x != y), min(len(ours), len(theirs)))
            r['first_diff'] = {'at': i, 'ours': ours[max(0, i - 80):i + 80], 'hf': theirs[max(0, i - 80):i + 80]}
        fid.append(r); print(r)
REPORT['template_fidelity'] = fid
REPORT['template_fidelity_ok'] = all(r['text_equal'] and r['ids_equal'] for r in fid)
print('sample render (mid-run, thinking):\n', render(msgs, TOOLS, True, True)[-1200:])
save_report()'''

cpu_train = r'''# train_lora.py on CPU: decompression, numerics, one LoRA step, adapter format
t = time.time()
p = subprocess.run([sys.executable, str(W / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(W / 'cpu-run'),
                    '--device', 'cpu', '--smoke-lengths', '256', '--smoke-trained', '64', '--smoke-steps', '1',
                    '--init', 'random', '--check-numerics'], capture_output=True, text=True)
print(p.stdout[-6000:]); print(p.stderr[-6000:])
REPORT['cpu_train'] = {'returncode': p.returncode, 'seconds': round(time.time() - t)}
if (W / 'cpu-run' / 'report.json').exists():
    REPORT['cpu_train']['report'] = json.loads((W / 'cpu-run' / 'report.json').read_text())
save_report()
assert p.returncode == 0, 'train_lora.py failed on CPU'
from safetensors import safe_open
def shapes(f):
    with safe_open(str(f), 'pt') as sf:
        return {k: tuple(sf.get_slice(k).get_shape()) for k in sf.keys()}
probe = serving_check.make_probe_adapter(MODEL_PATH, W / 'probe-adapter')
ours, theirs = shapes(W / 'cpu-run/adapter/adapter_model.safetensors'), shapes(W / 'probe-adapter/adapter_model.safetensors')
REPORT['adapter_format'] = {'ours': len(ours), 'probe': len(theirs), 'keys_and_shapes_equal': ours == theirs,
                            'only_ours': sorted(set(ours) - set(theirs))[:5], 'only_probe': sorted(set(theirs) - set(ours))[:5],
                            'probe_source': probe['source'], 'probe_modules': probe['n_modules']}
print(REPORT['adapter_format'])
save_report()'''

smoke_train = r'''# train_lora.py on 4x L4: random-token steps at increasing lengths
t = time.time()
p = subprocess.run([sys.executable, str(W / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(W / 'smoke-run'),
                    '--smoke-lengths', ''' + repr(a.smoke_lengths) + r''', '--smoke-steps', '2', '--init', 'random',
                    '--check-numerics'], capture_output=True, text=True)
print(p.stdout[-8000:]); print(p.stderr[-6000:])
REPORT['smoke_train'] = {'returncode': p.returncode, 'seconds': round(time.time() - t)}
if (W / 'smoke-run' / 'report.json').exists():
    REPORT['smoke_train']['report'] = json.loads((W / 'smoke-run' / 'report.json').read_text())
save_report()
assert p.returncode == 0 and (W / 'smoke-run/adapter/adapter_model.safetensors').exists(), 'smoke training failed'
ADAPTER = W / 'smoke-run/adapter'
print(subprocess.run(['nvidia-smi', '--query-gpu=memory.used', '--format=csv'], capture_output=True, text=True).stdout)'''

gate = r'''# Serving gate on the trainer's own adapter, in the bundle as the scorer would serve it
import agent_eval as ae
from swegemma.models import load_tasks
from swegemma.deduplication import resolve_task_snapshot_paths
DATA = Path(sorted(glob.glob('/kaggle/input/**/gemma-4-developer-agent/tasks.jsonl', recursive=True))[0]).parent
GB = W / 'bundle-lora'
shutil.rmtree(GB, ignore_errors=True); shutil.copytree(BUNDLE, GB)
shutil.copytree(ADAPTER, GB / 'adapters/main_lora', ignore=shutil.ignore_patterns('training_meta.json'))
ay = GB / 'agent.yaml'
txt = ay.read_text(); assert txt.count('model: gemma-4-e4b-it-qat-w4a16-ct\n') == 1
ay.write_text(txt.replace('model: gemma-4-e4b-it-qat-w4a16-ct\n', 'model: gemma-4-e4b-it-qat-w4a16-ct\nadapter: main_lora\n'))
server, model, adapters = ae.vllm_server(GB, MODEL_PATH)
REPORT['gate'] = {'cmd': server.build_cmd(), 'adapters': sorted(adapters.adapters)}
t = time.time()
try:
    server.start(); REPORT['gate']['startup_s'] = round(time.time() - t)
    task = next(x for x in load_tasks(DATA / 'tasks.jsonl') if x.instance_id == 'rich_3061')
    snap = resolve_task_snapshot_paths(DATA / 'snapshots', task.instance_id, task.repo)[0]
    REPORT['gate'].update(serving_check.checks('http://127.0.0.1:8000', 'main_lora', server.log_path, snap,
                                               (BUNDLE / 'prompts/system.md').read_text()))
    from tokenizers import Tokenizer
    if 'DATA_FILES' in globals():  # train mode: the behaviour probe, then parity with the trainer's HF loss
        base_id = next(m for m in REPORT['gate']['served'] if m != 'main_lora')
        rows = [json.loads(l) for f in DATA_FILES for l in open(f) if l.strip()]
        tk0 = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
        special = {n: tk0.token_to_id(n) for n in ('<|tool_response>', '<tool_response|>', '<turn|>')}
        try:  # on the scorer-config server, before parity (parity's prompt logprobs killed it on Nov 19)
            REPORT['gate']['behavior'] = serving_check.behavior_probe(
                'http://127.0.0.1:8000', base_id, 'main_lora', rows,
                lambda ids: tk0.decode(ids, skip_special_tokens=False), special)
        except Exception as e:  # a probe bug is reported, not counted as a behaviour failure
            REPORT['gate']['behavior'] = {'error': f'{type(e).__name__}: {e}'[:600], 'ok': None}
        print('behavior', json.dumps(REPORT['gate']['behavior'], default=str)); save_report()
        ks = sorted(glob.glob('/kaggle/input/**/keystep-states.json', recursive=True))
        if ks:  # plan B: held-out key steps (never trained) and a few training ones, base vs adapter (informational)
            import bcore
            states = json.loads(open(ks[0]).read())
            for split in ('heldout', 'train'):
                try:
                    REPORT['gate'][f'keystep_{split}'] = serving_check.keystep_probe(
                        'http://127.0.0.1:8000', base_id, 'main_lora', states[split], bcore.same_decision) \
                        if states.get(split) else {'states': 0}
                except Exception as e:
                    REPORT['gate'][f'keystep_{split}'] = {'error': f'{type(e).__name__}: {e}'[:600]}
                print(f'keystep_{split}', json.dumps(REPORT['gate'][f'keystep_{split}'], default=str)); save_report()
        # Parity on a second server at gpu_memory_utilization 0.70: at 0.90 the fp32 log_softmax of a 2048-token
        # prefill chunk over the 262k vocabulary (2 GiB) ran out of memory and the server died (Nov 19)
        shutil.copy(server.log_path, W / 'vllm-gate.log'); server.stop()
        server, _, _ = ae.vllm_server(GB, MODEL_PATH, gpu_memory_utilization=0.70)
        hf_path = W / 'train-run' / 'parity_hf.json'
        try:
            server.start()
            REPORT['gate']['parity'] = serving_check.parity('http://127.0.0.1:8000', 'main_lora', base_id, rows,
                                                            json.loads(hf_path.read_text()))
        except Exception as e:
            REPORT['gate']['parity'] = {'error': f'{type(e).__name__}: {e}'[:600]}
        print('parity', json.dumps(REPORT['gate']['parity'], default=str)[:3000]); save_report()
        REPORT['gate']['PASS'] = bool(REPORT['gate'].get('PASS') and REPORT['gate']['behavior'].get('ok') is not False
                                      and not REPORT['gate']['parity'].get('gross_mismatch'))
    # Wire-format fidelity: what context vLLM builds from the scorer's OpenAI-format messages
    from tokenizers import Tokenizer
    tk = Tokenizer.from_file(str(MODEL_PATH / 'tokenizer.json'))
    render = convert.template()
    norm_with = [convert.normalize(m) for m in conversation(True, 'reasoning')]
    norm_without = [convert.normalize(m) for m in conversation(True, 'none')]
    ours = {k: tk.encode(render(m, TOOLS, True, True), add_special_tokens=False).ids
            for k, m in (('with_thoughts', norm_with), ('without_thoughts', norm_without))}
    wire = []
    base_id = next(m for m in REPORT['gate']['served'] if m != 'main_lora')
    for field in ('reasoning', 'reasoning_content', 'both', 'none'):
        r = serving_check._post('http://127.0.0.1:8000/tokenize', {'model': base_id,
            'messages': conversation(True, field), 'tools': TOOLS, 'add_generation_prompt': True,
            'chat_template_kwargs': {'enable_thinking': True}})
        toks = r.get('tokens') or []
        wire.append({'field': field, 'count': r.get('count'), 'equals_ours_with_thoughts': toks == ours['with_thoughts'],
                     'equals_ours_without_thoughts': toks == ours['without_thoughts']})
        print(wire[-1])
    REPORT['wire_fidelity'] = wire
except Exception as e:
    REPORT['gate']['error'] = f'{type(e).__name__}: {e}'[-3000:]
finally:
    shutil.copy(server.log_path, W / ('vllm-gate-parity.log' if (W / 'vllm-gate.log').exists() else 'vllm-gate.log'))
    server.stop()
save_report()
print(json.dumps({k: v for k, v in REPORT['gate'].items() if k not in ('cmd', 'kv_cache_log')}, indent=1, default=str)[:5000])
assert REPORT['gate'].get('PASS'), 'serving gate failed'
print(f'gate PASSED at {(time.time() - T0) / 60:.0f} min')'''

train = r'''# train_lora.py on the attached SFT rows (only the SFT dataset's files, never other attached inputs)
DATA_FILES = sorted(glob.glob('/kaggle/input/**/''' + (a.data_dataset or "").split("/")[-1] + r'''/**/*.jsonl', recursive=True))
DATA_FILES = [f for f in DATA_FILES if not f.endswith('tasks.jsonl')]
print('SFT row files:', DATA_FILES)
assert DATA_FILES, 'no SFT rows attached'
for f in DATA_FILES:
    card = Path(f + '.card.json')
    if card.exists(): print(Path(f).name, json.loads(card.read_text()))
INIT = ''' + repr(INIT) + r'''
init_args = []
if INIT:  # continue from a trained adapter (attached kernel output), found by its sha256
    import hashlib
    hits = [Path(f).parent for f in glob.glob(f"/kaggle/input/**/{INIT['path']}/adapter_model.safetensors", recursive=True)
            if hashlib.sha256(Path(f).read_bytes()).hexdigest() == INIT['sha256']]
    assert hits, f"init adapter {INIT['path']} with sha256 {INIT['sha256'][:12]} not found in /kaggle/input"
    init_args = ['--init-from', str(hits[0])]
    print('init from', hits[0], INIT['sha256'][:12])
REPORT['init_from'] = INIT
t = time.time()
cmd = [sys.executable, str(W / 'train_lora.py'), '--model', str(MODEL_PATH), '--out', str(W / 'train-run'),
       '--deadline', str(T0 + ''' + repr(a.hours) + r''' * 3600), '--save-every', '25',
       '--lr', ''' + repr(str(a.lr)) + r''', '--epochs', ''' + repr(str(a.epochs)) + r''', '--rank', ''' + repr(str(a.rank)) + r''',
       '--alpha', ''' + repr(str(a.alpha)) + r''', '--grad-accum', ''' + repr(str(a.grad_accum)) + r''',
       '--parity-rows', '4', '--order', ''' + repr(a.order) + r'''] + init_args + ''' + repr(["--weights"] if a.weights else []) + r'''
for f in DATA_FILES: cmd += ['--data', f]
p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in p.stdout:  # streamed, so `kaggle kernels logs -f` shows each step while the session runs
    print(line, end='', flush=True)
p.wait()
REPORT['train'] = {'returncode': p.returncode, 'seconds': round(time.time() - t), 'data_files': DATA_FILES}
if (W / 'train-run' / 'report.json').exists():
    REPORT['train']['report'] = json.loads((W / 'train-run' / 'report.json').read_text())
save_report()
assert p.returncode == 0 and (W / 'train-run/adapter/adapter_model.safetensors').exists(), 'training failed'
import hashlib
REPORT['adapter_sha256'] = hashlib.sha256((W / 'train-run/adapter/adapter_model.safetensors').read_bytes()).hexdigest()
print('adapter sha256', REPORT['adapter_sha256']); save_report()
ADAPTER = W / "train-run" / "adapter"'''

title = {"cpu-check": "trainer cpu check", "smoke": "trainer smoke", "train": f"trainer {a.name}"}[a.mode]
md = (f"# {title}\nE4B LoRA trainer ({'4x L4' if GPU else 'CPU'}). Built by `kaggle/trainer/build.py --mode {a.mode}`; "
      + ("training rows from the attached private dataset (training-pool tasks only; convert.py refuses dev/eval)."
         if a.mode == "train" else "no task data: synthetic conversations and random tokens only."))
cells = [md, setup, write] + {"cpu-check": [fidelity, cpu_train], "smoke": [smoke_train, gate],
                              "train": [train, gate]}[a.mode]
out = HERE / (a.mode if a.mode != "train" else f"train-{a.name}")
out.mkdir(parents=True, exist_ok=True)
nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                   "language_info": {"name": "python"}},
      "cells": [{"cell_type": "markdown" if i == 0 else "code", "metadata": {}, "source": c,
                 **({} if i == 0 else {"outputs": [], "execution_count": None})} for i, c in enumerate(cells)]}
(out / "notebook.ipynb").write_text(json.dumps(nb, indent=1))
meta = {"id": f"ozdogant/trainer-{a.mode if a.mode != 'train' else a.name}", "title": title, "code_file": "notebook.ipynb", "language": "python",
        "kernel_type": "notebook", "is_private": True, "enable_gpu": GPU, "enable_tpu": False, "enable_internet": False,
        "dataset_sources": ["metric/gemma-4-developer-agent-wheelhouse"] + ([a.data_dataset] if a.mode == "train" else []),
        "competition_sources": ["gemma-4-developer-agent"],
        "kernel_sources": [INIT["kernel"]] if INIT else [], "model_sources": ["google/gemma-4/Other/gemma-4-e4b-it-qat-w4a16-ct/2"],
        "docker_image": "gcr.io/kaggle-private-byod/python@sha256:37c64f7dd9c54116ecd1bcc88817c5469b88387388fade02bfa8bf3fc647d461"}
if GPU:
    meta["machine_shape"] = "NvidiaL4"
(out / "kernel-metadata.json").write_text(json.dumps(meta, indent=2))
print("wrote", out, "|", len(cells), "cells |", "GPU 4x L4" if GPU else "CPU")
