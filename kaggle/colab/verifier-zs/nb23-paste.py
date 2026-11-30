NB_RUN = 'nb2'      # 'nb2' = E4B winners vs E4B losers | 'nb3' = teacher winners vs the same E4B losers
NB_RESUME = False   # True only after a dropped session (continues from the output dataset)
import json, subprocess
_r = subprocess.run([KG, 'datasets', 'download', 'ozdogant/b-r2-colab-cells', '-p', '/content/cells', '--unzip', '--force'],
                    capture_output=True, text=True)
assert _r.returncode == 0, (_r.stdout + _r.stderr)[-2000:]
get_ipython().run_cell(json.load(open('/content/cells/nb23-verifier-lora.json'))[-1])
