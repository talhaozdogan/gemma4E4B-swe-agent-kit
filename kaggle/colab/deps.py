# Colab: the Kaggle image brings torch 2.10.0+cu128, litellm and the other requirements the --no-deps wheelhouse
# install leaves out. Install them at the Kaggle image's versions (/content/cells/kaggle-freeze.txt, from a Kaggle
# run's pip freeze), keeping every wheelhouse pin; then check that the harness imports.
import re, subprocess, sys
from pathlib import Path
from importlib.metadata import version, PackageNotFoundError
def _v(n):
    try:
        return version(n)
    except PackageNotFoundError:
        return None
def _pip(*a):
    r = subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', *a], capture_output=True, text=True)
    print('pip install', ' '.join(x for x in a if not x.startswith(('-c', '/'))), '->', 'ok' if r.returncode == 0 else
          'FAILED\n' + (r.stdout + r.stderr)[-3000:], flush=True)
    return r.returncode == 0
_KEY = ['torch', 'torchvision', 'torchaudio', 'vllm', 'transformers', 'litellm', 'google-adk', 'openai']
print('before:', {n: _v(n) for n in _KEY}, flush=True)
_pins = Path('/tmp/wheel-pins.txt')
_pins.write_text(''.join(f'{m.group(1)}=={m.group(2)}\n' for w in sorted(Path('/tmp/wheelhouse').glob('*.whl'))
                         if (m := re.match(r'([^-]+)-([^-]+)-', w.name))))
_cons = ['-c', str(_pins)] + (['-c', '/content/cells/kaggle-freeze.txt'] if Path('/content/cells/kaggle-freeze.txt').exists() else [])
if not (_v('torch') or '').startswith('2.10.0'):
    _pip('torch==2.10.0', 'torchvision==0.25.0', 'torchaudio==2.10.0', '--index-url', 'https://download.pytorch.org/whl/cu128')
_pip(*_cons, 'litellm==1.82.4')
for _ in range(3):  # requirements of installed packages still missing (the Kaggle image has them)
    _chk = subprocess.run([sys.executable, '-m', 'pip', 'check'], capture_output=True, text=True).stdout
    _miss = sorted(set(re.findall(r'requires ([A-Za-z0-9_.\-]+), which is not installed', _chk)))
    if not _miss:
        break
    print('missing:', _miss, flush=True)
    _pip(*_cons, *_miss)
print('after:', {n: _v(n) for n in _KEY}, flush=True)
_bad = []
for _mod in ['litellm', 'google.adk', 'adk_submission', 'swegemma', 'transformers', 'vllm']:
    _r = subprocess.run([sys.executable, '-c', f'import {_mod}'], capture_output=True, text=True)
    print('import', _mod, 'ok' if _r.returncode == 0 else 'FAILED: ' + (_r.stderr.strip().splitlines() or ['?'])[-1][:300], flush=True)
    _bad += [_mod] * (_r.returncode != 0)
assert not _bad, f'imports failing: {_bad} (see above)'
