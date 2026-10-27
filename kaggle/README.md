# Kaggle notebooks

Everything that counts runs in competition-attached Kaggle notebooks (internet off). Build notebooks from source
here, push them with the Kaggle CLI, poll, and pull outputs back into `eval/results/` or `training/`.

## Workflow

    kaggle kernels init -p kaggle/<name>          # creates kernel-metadata.json to fill in
    kaggle kernels push -p kaggle/<name> [--accelerator <ID>]
    kaggle kernels status <user>/<slug>
    kaggle kernels output <user>/<slug> -p eval/results/<experiment-id>/

kernel-metadata.json essentials (verify field names against `kaggle kernels init` output):
- `competition_sources`: `gemma-4-developer-agent`
- `dataset_sources`: the wheelhouse (`metric/gemma-4-developer-agent-wheelhouse` per a participant), plus your
  private datasets (wheels for training, trajectory sets, adapters)
- `model_sources`: the Gemma 4 E4B QAT checkpoint as listed on the competition's Models tab
- `enable_internet`: false; `enable_gpu`: true
- `kernel_sources`: the previous session's notebook when chaining long jobs

## Open item: L4x4 accelerator ID

The CLI accepts `--accelerator <ID>`. One public list includes `NvidiaL4`, `NvidiaL4X1`, `NvidiaTeslaT4`,
`NvidiaTeslaP100`, `NvidiaH100`, `TpuV5E8` and others, but not `NvidiaL4X4`. Find the right value from the
Getting Started notebook's settings or `kaggle kernels push --help`, record it here and in `docs/facts.md`.

## Quota reminders

- ~30 GPU hours/week; L4x4 counts double (a 12 h session uses 24).
- The daily submission is scored on Kaggle's side and doesn't use your quota; the zip-building notebook needs no GPU.
- CPU notebooks don't use GPU quota: use them for gold/empty calibration and data prep.
