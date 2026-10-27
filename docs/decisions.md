# Decisions

Newest first. Add a row for every decision that changes direction.

| Date | Decision | Why | Revisit when |
| --- | --- | --- | --- |
| 2026-10-27 | Calibrate and evaluate in scorer-like sandboxes (`tools/scorer_env.py`); per-task fixes (`sandbox_fixes.py`, `env_overrides.json`) removed | The overlays patched symptoms task by task (pins, hidden modules, a judge change) and drifted from the scorer. scorer_env reproduces the scorer instead: Python 3.13 base with the Dockerfile's packages, per-task venvs linked to it (never the host's site-packages, where google-adk's fastapi/starlette/pydantic/httpx would leak in), set up by swegemma's own Docker code path with the competition wheels. A task that fails there is excluded, not patched. Only emulation bugs are fixed: missing transitive deps of shipped wheels (EXTRA_WHEELS) and the dev repos' own packages shadowing the workspace | if a Docker run of Dockerfile.public disagrees |
| 2026-10-27 | Dev tasks are evaluation only: holdout ~50%, shadow ~25%, dev pool ~25% (pilots, debugging); none used for training; async (anyio) tasks dropped | More holdout power for small effects; training data comes from converted tasks and teacher runs | Nov 15 checkpoint |
| 2026-10-27 | Teacher API budget set by performance (no fixed ceiling yet) | User decision; pilot results decide the full-run spend | after the teacher pilot |
| 2026-10-27 | (superseded the same day by scorer_env) Calibrate and evaluate in the Kaggle subprocess sandbox; splits frozen from that environment | Our holdout evals run there; the scorer's python:3.13 Docker image differs (host packages leak into subprocess venvs) | if a Docker VM becomes available |
| 2026-10-27 | Solo (independent researcher) | User decision | before Nov 24 merge gate |
| 2026-10-27 | Focus only on the small-model bonus (E4B); no 31B entry | Main top is crowded (0.24 / many at 0.22) and noisy (±3 tasks on ~60 private); small-model best ~0.06; small models gain most from training; fits Mac + free Kaggle GPUs | If the small-model bar rises out of reach |
| 2026-10-27 | Both finals are E4B bundles, chosen Dec 1 by holdout + shadow | Only the better final counts; two diverse E4B bundles maximise the bonus chance | Dec 1 |
| 2026-10-27 | Teacher via API, not self-hosted | Teacher choice is an experiment (pilot for a few dollars each); pay per token while sandboxes run tests; no ops for 300B–1.6T MoE models | If rate limits block the full run |
| 2026-10-27 | Native in-harness teacher trajectories are the main training data; converted CoderForge/nebius only as an ablation | Every published SFT result used data from the harness it was tested in; harness switch cost 0.7–4.6 points (Open-SWE-Traces) | If converted-then-native beats native-only |
| 2026-10-27 | Infra: Mac as control centre + local E4B debug; Kaggle L4x4 for real evals and training; rent only a CPU VM (and optional GPU hours) | Mac can't run 31B or the CUDA vLLM build; Kaggle gives free L4x4 and a free daily full scoring run | — |
| pending | Paper track go/no-go | $35k; closes Nov 12; only if scoped to results ready by Nov 10 | 2026-11-01 |
| pending | Teacher choice | Pilot: DeepSeek V4 Flash vs Qwen3-Coder vs Gemma 4 31B | after the pilot |
