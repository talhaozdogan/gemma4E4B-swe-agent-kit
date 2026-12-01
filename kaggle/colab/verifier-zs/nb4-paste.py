NB4_PAIRS = 240             # first N ranked Nebius pairs (2 rows each); ~3.0 h of training (it prints the estimate)
NB4_MAX_ROW_TOKENS = 16000  # 8000 = only pairs whose two prompts are <= 8,000 tokens (the benchmark's range); ~490 fit 3 h
NB4_PHASE2 = False          # True: + 0.5 epoch on the 262 Notebook 2 rows, from the last phase-1 adapter
NB4_MAX_TRAIN_HOURS = 3.2   # phase 1 stops after the step that passes this
NB4_RESUME = False          # True only after a dropped session
import json, subprocess
_r = subprocess.run([KG, 'datasets', 'download', 'ozdogant/b-r2-colab-cells', '-p', '/content/cells', '--unzip', '--force'],
                    capture_output=True, text=True)
assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]
get_ipython().run_cell(json.load(open('/content/cells/nb4-lora-nebius.json'))[-1])
