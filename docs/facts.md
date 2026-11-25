# Facts ledger

Every fact that drives a decision, with its source and the date checked. "Unofficial" = a participant repo or
forum post: re-verify against the official pages or the wheelhouse source before relying on it.

## Needs re-verification

- [2026-11-18 watch] Small-model leaderboard, pinned notebook run 2026-11-17 23:57 UTC (data "Last Updated: 2026-11-16 23:55 UTC", 1,143 rows): top 0.12 (2 teams), 30 teams at or above 0.10, 152 at or above 0.08. Ours ozdogant 0.10 at rank 28 (E014, ref 58400105); the Nov 17 mismatch (notebook showing 0.03) is resolved. Checked 2026-11-18 ~09:05 UTC.
- [2026-11-18 watch] Main public leaderboard: 6,040 teams, best 0.29 (Yurnero). Ours ozdogant 0.10 at rank 4850. Checked 2026-11-18.
- [2026-11-18 watch] No new host post since Nov 16 18:17 UTC (Ashley Oldacre, thread 747519, "looking into this"). 753973, 754594, 754783, 759388 still have no host reply. Thread 759848 "Host ruling" on SVD-derived PEFT LoRA is by Marco Pereira, role and body unverified. Checked 2026-11-18.
- [2026-11-18 watch] Wheelhouse metric/gemma-4-developer-agent-wheelhouse unchanged (lastUpdated 2026-10-12). Competition pages not re-read (kaggle MCP unauthenticated). Checked 2026-11-18.
- [2026-11-17 watch] Small-model leaderboard, pinned notebook data 2026-11-15 23:55 UTC (1,103 rows): top 0.12 (2 teams), 27 teams at or above 0.10, 142 at or above 0.08. Ours shows ozdogant 0.03 at rank 833, but our CLI submissions list has E014 (ref 58400105) at public 0.10, so the notebook row is stale or mismatched. Checked 2026-11-17 09:07 UTC.
- [2026-11-17 watch] Main public leaderboard: 5,952 teams, best 0.29 (Yurnero). Ours ozdogant 0.10 at rank 4,790 (E014, ref 58400105). Checked 2026-11-17 09:07 UTC.
- [2026-11-17 watch] Host post 747519 (Ashley Oldacre, Nov 16 18:15 UTC) says the team is looking into stuck submissions, no timeline. Not a scorer or rule change. Thread 753973, 754594, 759388 have no host reply; 754783 has none either (only a participant claim citing 748287 that hosts will not upgrade ADK v2, unverified). Checked 2026-11-17.
- [2026-10-30 watch] Small-model leaderboard, latest pinned-notebook data 2026-10-28 23:57 UTC (354 teams): top 0.10 (4 teams), 33 teams at or above 0.08, ozdogant 0.03 at rank 288 of 354. Supersedes the 2026-10-29 counts (25 at 0.08, 311 rows, 3 teams at top). Source: pinned notebook session output leaderboard.csv (unofficial data copy). Checked 2026-10-30.
- [2026-10-30 watch] Pending-submission limit: host post 747519 (Ryan Holbrook/Kaggle, Oct 8) says a new submission is rejected while the team's previous submission is still scoring, separately from the 1/day limit. Participants report pending for ~24 h (753989). Checked 2026-10-30.
- [2026-10-30 watch] Tool parser infinite loop on unquoted array argument containing "]" in wheelhouse vLLM 0.19.1 (UNOFFICIAL, forum thread 753973, participant, 2026-10-29; repro given). No host reply yet. Checked 2026-10-30 07:00 UTC.
- L4x4 accelerator ID for `kaggle kernels push --accelerator` (`NvidiaL4X4` is not in one public list of IDs)
- Small-model leaderboard (pinned notebook ryanholbrook/gemma-4-developer-agent-small-model-leaderboard, run 2026-10-28 23:57 UTC, data "Last Updated: 2026-10-27 23:59 UTC" per run log; checked 2026-10-29 08:55 UTC via kaggle kernels output): top 0.10 (3 teams: Amanie El-Hajj, Smart Manoj, Civitasmass), 25 teams at 0.08, 311 rows total. Our E001-stock-e4b (ref 57705122) scores 0.03; team name not confirmed in the list, so our rank is not identified (76 teams at 0.03). Note: the notebook's saved output still shows "Last Updated: 2026-10-20" and top 0.06; it is stale, not the latest run.
- vLLM 0.19.1 tool-call drop (UNOFFICIAL, forum thread 753521, Smart Manoj, 2026-10-28; MRE notebook smartmanoj/gemma-4-toolcall-in-thought-mre): tool calls emitted before `<channel|>` are returned as reasoning, so they are dropped on the non-streaming path. Says the fix is in vLLM 0.24.0 (PR #45588). Asks Ryan Holbrook (host) whether the scorer picks up the fix. Needs host confirmation of scorer vLLM version and any patch. Checked 2026-10-29 08:57 UTC.
- LoRA with scorer PEFT (UNOFFICIAL, forum thread 753388, Dhruv Pai Dukle, 2026-10-28): claims the scorer PEFT cannot handle Gemma4ClippableLinear. Conflicts with the rank-16 wheelhouse v28 serving note above (744331). Needs serving-gate verification. Checked 2026-10-29 08:57 UTC.
- Bonus prize rules (HOST post 751104, Elan Markowitz, author_type HOST, 2026-10-20; checked 2026-10-29 08:57 UTC): E2B/E4B must be one of the two final submissions; LoRA allowed; scores on private set. No new host post since Oct 27 in the topics list.
- (forum-watcher adds items here)

## Competition

| Fact | Value | Source | Checked |
| --- | --- | --- | --- |
| Deadlines (UTC) | Paper 2026-11-12; entry and merge 2026-11-25; final 2026-12-02 23:59 | https://github.com/Peoplerepabulic/kaggle-gemma4-developer-agent (unofficial) | 2026-10-26 |
| Prizes | Main $65k (37/18/10k); small-model bonus $10k; paper $35k (15/10/10k) | same; https://internshala.com/competitions/?p=12161 | 2026-10-26 |
| Small-model bonus | Highest-ranking submission using Gemma E2B or E4B; must be one of your 2 finals | https://www.kaggle.com/competitions/gemma-4-developer-agent; Peoplerepabulic | 2026-10-26 |
| Hidden set | ~120 tasks from private repos, 50/50 public/private | https://github.com/Utsav-X-bit/Gemma-4-Agent (unofficial) | 2026-10-26 |
| Dev set | 129 tasks: fastapi, rich, requests, httpx; 22.42 GB | Peoplerepabulic (unofficial) | 2026-10-26 |
| Allowed models | gemma-4-31b / 12b / e4b / e2b -it-qat-w4a16-ct; one per bundle | Peoplerepabulic; https://github.com/Fearoff5214/Gemma_4_Kaggle_hackathon (unofficial) | 2026-10-26 |
| Tools | run_command, read_file, edit_file, write_file, get_status, submit_patch, get_code_neighbors, search_similar_code, get_code_subgraph | https://www.kaggle.com/competitions/gemma-4-developer-agent | 2026-10-26 |
| Serving | 4×L4, vLLM TP 4, gpu_memory_utilization **0.90**, max_model_len 32,768, tool/reasoning parser gemma4 (corrects 0.80) | HARNESS_README §3.1 (official, competition data) | 2026-10-27 |
| Budget | 12 h total incl. setup, sequential; overrun gives no score | Utsav-X-bit; https://github.com/Maukthik/gemma4 (unofficial) | 2026-10-26 |
| Sample budget | eval_config.yaml: timeout_seconds 60, max_tool_calls 10, max_time_minutes 1, max_turns 50 | sample_submission/eval_config.yaml (official) | 2026-10-27 |
| Sandbox | 2 vCPU, 4 GiB RAM per task; offline | https://github.com/Gosling-dude/gemma4-developer-agent (unofficial) | 2026-10-26 |
| Templating | Only {problem_description} allowed in instructions | Maukthik; Gosling-dude (unofficial) | 2026-10-26 |
| Thinking | thinking_budget not enforced by the harness | Gosling-dude (unofficial) | 2026-10-26 |
| LoRA serving | --max-loras 8 --max-lora-rank 128; rank-16 adapter serves on wheelhouse v28 (vLLM 0.19.1) | https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744331 | 2026-10-26 |
| Submissions | 1 per day; 2 finals | Peoplerepabulic (unofficial) | 2026-10-26 |
| Open-source models for distillation | Allowed: user read rules section 2.6 on the official rules page | user report | 2026-10-27 |
| DeepSeek V4 Pro licence | Open weights, MIT (repository and weights): deepseek-ai/DeepSeek-V4-Pro (preview, HF release 2026-04-23) and DeepSeek-V4-Pro-0813 (the release; the API's pricing page names DeepSeek-V4-Pro-0813 as the served version). Training data not published, so open-weight rather than fully open-source | https://huggingface.co/deepseek-ai/DeepSeek-V4-Pro-0813 · https://dell.huggingface.co/models/deepseek-ai/DeepSeek-V4-Pro · https://api-docs.deepseek.com/quick_start/pricing | 2026-11-25 |
| External data/tools | "publicly available to all participants at no/minimal cost"; winners deliver training + inference code and environment description; OSI licence | https://github.com/sweeden-ttu/developer-agent (summary of rules 2.5, 2.6, 2.8) | 2026-10-27 |

## Harness (official: HARNESS_README.md and wheel source, swegemma 0.2.11 / adk-submission 0.2.13)

| Fact | Value | Source | Checked |
| --- | --- | --- | --- |
| Problem text | Sent in the first user message by the harness; the sample instruction has no `{problem_description}` | sample_submission/prompts/system.md; HARNESS_README §5.2 | 2026-10-27 |
| `!include ../x` | Allowed if it resolves inside the bundle; strict "no `..`" applies to config_path and skill paths only | adk_submission/yaml_loader.py:47, paths.py | 2026-10-27 |
| Sample adapters | 31B-shaped (r=4, q/o_proj); must be removed for E4B; the Getting Started notebook does this when MODEL_NAME != 31B | sample_submission/adapters; ryanholbrook/getting-started notebook | 2026-10-27 |
| Getting Started default | Current public version sets MODEL_NAME = gemma-4-12b-it-qat-w4a16-ct | ryanholbrook/getting-started-gemma-4-developer-agent (pulled) | 2026-10-27 |
| Context compaction | ADK EventsCompaction: interval 15, overlap 2, token_threshold 14,336, retain 5 events | HARNESS_README §7.2 | 2026-10-27 |
| Nudges | Up to 3 consecutive no-tool turns get a continuation nudge, then the loop ends | HARNESS_README §5.3 | 2026-10-27 |
| submit_patch / get_status | Free (not counted as tool calls); budget_warning when ≤ 10 calls remain (if cap ≥ 20) | HARNESS_README §6 | 2026-10-27 |
| Unsubmitted diff | Recovered and graded if non-empty | HARNESS_README §8.1 | 2026-10-27 |
| Judging | Whole test files from test_patch; pytest exit 0 and JUnit errors == 0, failures == 0, required nodes passed | swegemma/harness/verification.py:619; HARNESS_README §8.2 | 2026-10-27 |
| Dependencies | Scorer image python:3.13-slim + pytest; repo deps only from /wheels, highest version per package, py3.13-compatible only | docker/Dockerfile.sandbox; container_setup.py:107,318 | 2026-10-27 |
| Subprocess sandbox | Skips dependency install; venv inherits host site-packages | container_setup.py:529; sandbox/subprocess.py:37 | 2026-10-27 |
| CLI vs eval_config | `swegemma eval` ignores eval_config.yaml (defaults 60 min, no call cap); only scripts/inference.py reads it | swegemma/cli.py | 2026-10-27 |
| Model endpoint | CLI maps model aliases to any OpenAI-compatible endpoint via --models-yaml (path, api_base, api_key) | swegemma/cli.py `_build_cli_model_registry` | 2026-10-27 |
| Dev calibration (Kaggle subprocess) | Gold 75/129, empty 3/129, valid 72 (+34 pending test deps). fastapi: 34 gold failures are only `inline_snapshot` / `dirty_equals` missing (not in the competition wheels either); requests 12/13 gold fail (8 missing pytest-httpbin, 4 host-package shadowing); httpx 1/1 fails | ozdogant/gemma4-gold-empty-calibration v1; eval/calibration/kaggle-v1 | 2026-10-27 |
| Dev calibration v2 (with TEST_DEPS) | Gold 105/129, empty 3/129, valid 102; 31 of 34 pending fastapi tasks confirmed; rich_3782 flipped to fail (detects IPython) | ozdogant/gemma4-gold-empty-calibration v2; eval/calibration/kaggle-v2 | 2026-10-27 |
| Unsolvable-by-construction tasks | Async tests fail under the official `-p no:anyio`; required tests skipped by Python/pydantic version count as not passed; exact-output tests break with newer Pygments (rich_3064 gold passes on 2.15.1, fails on 2.21.0) | eval/calibration/ANALYSIS.md | 2026-10-27 |
| Public dev wheels incomplete? | Missing h11 (httpcore), typing-inspection (pydantic 2.13), annotated-doc (fastapi); unverified until a Docker run | wheel METADATA | 2026-10-27 |
| Dev calibration v4 (scorer_env) | Gold 55/129, empty 1/129, valid 54 (rich 38, fastapi 9, requests 5, httpx 1, 2 of them canaries). Invalid 75, all failures the scorer's own setup would produce: 35 test-only modules not shipped (inline_snapshot, dirty_equals, attr), 21 starlette 1.6.0 removed `on_startup`, 8 pytest-httpbin missing, 7 Pygments 2.21.0 output, 2 async under `-p no:anyio`, 1 Python >= 3.11 skip, 1 empty resolves | ozdogant/gemma4-gold-empty-calibration v4; eval/calibration/kaggle-v4; scorer_env sha 75ffc8dd | 2026-10-27 |
| One version per package, even in slow path | `_deduplicate_wheels` (container_setup.py:107) and setup.py's slow path both keep only the newest version; verify_task defaults to fast_path=True. The dev wheels ship ~60 starlette versions but every task gets 1.6.0 | container_setup.py; sandbox/setup.py:355-390 | 2026-10-27 |
| Repo's own package in wheels shadows the workspace | Injected wheels land in site-packages, which precedes setup.py's workspace_paths.pth and the editable install; the dev wheels contain fastapi, rich, requests, httpx, so on a literal emulation tests import the PyPI release. Hidden private repos cannot be in their wheels; scorer_env removes the task's own dist | scorer_env Mac check, httpx_3672 / rich_3061 | 2026-10-27 |
| Public wheels lack deps of shipped wheels | h11, typing-inspection, annotated-doc, blinker, greenlet (pathspec, trove-classifiers, shellingham come with the Dockerfile's pip line) | wheel METADATA vs wheels/ | 2026-10-27 |
| Dev calibration v6 (as-of-date deps) | Gold 120/129, empty 2/129, valid 118 (fastapi 61, rich 44, requests 11, httpx 1, incl. 2 canaries); 30 repo-month envs built in 158 s. Invalid 11: S5 1, S6 3, S7 2, plus R1 Pydantic-v1-only required test, R2 httpbin 0.10.1 vs Werkzeug 3 (2023-12), R3 expired test certificate, R4 Pygments 2.16.1 output, R5 Python 3.13 repr | ozdogant/gemma4-gold-empty-calibration v6; eval/calibration/kaggle-v6; scorer_env 7f9b2bd4 | 2026-10-27 |
| Month-start cutoff was too early | httpbin 0.10.2 (Werkzeug 3 fix) was uploaded 2024-02-20; requests tasks of 2024-02-22/23 need it. cffi 1.16.0 (no cp313 wheel) builds from source on 3.13 but fails to load (_PyErr_WriteUnraisableMsg) | PyPI upload times; v5 logs | 2026-10-27 |
| Subprocess sandbox install | In subprocess mode the harness skips both the editable install of /workspace and the /wheels dependency setup (by sandbox class name); src-layout repos (requests) and packages also on the host (httpx) are tested against the host's copy, not the patch. The ensurepip warning on Kaggle is unrelated | container_setup.py:512,529; host pip-freeze has requests 2.32.4, httpx 0.28.1 | 2026-10-27 |
| Network test fixtures | The hermetic conftest.py is only a header comment; `pytest_httpbin` is not in the scorer image or the dev wheels, so tests needing httpbin error on the scorer too | container_setup.py:864; docker/Dockerfile.sandbox | 2026-10-27 |
| Calibration helper | `run_sample_verification_sweep` exists but uses pytest exit codes only and hard-coded paths; we use the Evaluator instead (tools/calibrate.py) | swegemma/harness/sample_verification.py | 2026-10-27 |
| E4B checkpoint | model.safetensors 11.5 GB on Kaggle Models (README's "~3–4 GB" is wrong for this file) | kaggle models ... gemma-4-e4b-it-qat-w4a16-ct/2 file list | 2026-10-27 |
| Tokenizer | E4B and 31B tokenizer.json and tokenizer_config.json byte-identical (vocab 262,144; 24 added tokens) | sha256 of Kaggle Models files, v2 | 2026-10-27 |
| Chat template | Differs: 31B emits an empty `<|channel>thought ... <channel|>` block when thinking is off; E4B does not | diff of chat_template.jinja, v2 | 2026-10-27 |

## Kaggle resources

| Fact | Value | Source | Checked |
| --- | --- | --- | --- |
| GPU quota | ~30 h/week (P100 or 2×T4); L4x4 at 2× in competition notebooks | https://agentdeals.dev/vendor/kaggle; Utsav-X-bit | 2026-10-27 |
| Sessions | 12 h CPU/GPU, 9 h TPU; TPU up to 20 h/week | AgentDeals | 2026-10-27 |
| Storage | 20 GB /kaggle/working; datasets ≤ 200 GB each, 200 GB private total | AgentDeals | 2026-10-27 |
| L4 sessions | Internet cannot be enabled for this competition on L4 ("Internet cannot be enabled for this competition with the current accelerator"); prebuild envs in a CPU kernel and attach as kernel_sources | our push of e001-stock-e4b-baseline | 2026-10-29 |
| 4×L4 | `machine_shape: NvidiaL4` in kernel-metadata gave a 4×L4 session (nvidia-smi: 4 L4) | our kernel e001-stock-e4b-baseline | 2026-10-29 |
| Live logs | `kaggle kernels logs -f <kernel>` (CLI 2.2.5) streams a running session's output; plain `logs` is empty until it ends | our runs | 2026-10-29 |
| E4B LoRA serving | rank-16 PEFT LoRA on text-model q/k/v/o/gate/up/down (regex target, 258 modules; list form also matches 148 vision/audio ClippableLinear) loads in vLLM 0.19.1 with the scorer's LoRA flags; 90 vs 116 tok/s decode | eval/results/E001-stock-e4b/serving-run1 | 2026-10-29 |
| E4B LoRA routing | `adapter: <name>` on an agent reaches vLLM as model `<name>`: in wheelhouse v31, VllmServer adds `--enable-lora --max-loras N --max-lora-rank r --lora-modules name=path`, create_model_registry registers `<name>`, and resolve_swegemma_adapter gives each agent `openai/<name>` (root -> main_lora, analyzer -> tool_lora in a CPU compile of the E014 bundle). The scorer's own scripts/inference.py is not in the wheel; agent_eval mirrors the Getting Started notebook | harness/wheelhouse/src (adk_submission/server.py, resolvers/models.py; swegemma/harness/agent_runner.py); our CPU check 2026-11-16 | 2026-11-16 |
| Chat template render | training/sft/convert.py's jinja render equals transformers 5.13.1 apply_chat_template (the wheelhouse version) on a synthetic agent run, 6/6 cases (prompt, mid-run, finished x thinking on/off), text and token ids | our local check 2026-11-16 (kaggle/trainer cpu-check repeats it) | 2026-11-16 |
| Zip notebook | public zip-building notebook ran in 26 s (no GPU) | https://www.kaggle.com/code/chaitanyajamble/google-the-gemma-4-developer-11/log | 2026-10-27 |

## Gemma 4 E4B

| Fact | Value | Source | Checked |
| --- | --- | --- | --- |
| Size | 4.5B effective, 8B with per-layer embeddings; 128k native context | https://ai.google.dev/gemma/docs/core/model_card_4 | 2026-10-27 |
| Vocabulary | 262k for all Gemma 4 sizes (shared tokenizer likely; confirm files) | same | 2026-10-27 |
| Benchmarks vs 31B | LiveCodeBench v6 52% vs 80%; tau2 42.2% vs 76.9%; Codeforces 940 vs 2150 | same | 2026-10-27 |
| 4-bit size | ~2.5 GB (Q4_K_M) | https://www.mindstudio.ai/blog/gemma-4-e2b-e4b-edge-models-phone-local | 2026-10-27 |
| API | Fireworks $0.20/$0.20 per M (tool calling unconfirmed) | https://pricepertoken.com/pricing-page/model/google-gemma-4-e4b-it | 2026-10-27 |
| LoRA memory | ~17 GB (Unsloth figure) | Utsav-X-bit (unofficial) | 2026-10-26 |

## Leaderboards

| Fact | Value | Source | Checked |
| --- | --- | --- | --- |
| Main public LB | top 0.24 (4 teams), large cluster at 0.22 | https://clist.by/standings/google-the-gemma-4-developer-agent-competition-coding-artificial-intelligence-custom-metric-70662440/ | 2026-10-26 |
| Small-model best public | 0.10 (2 teams), 15 teams at 0.08, 52 at 0.06; 229 teams (data as of 2026-10-25 23:58 UTC) | ryanholbrook/gemma-4-developer-agent-small-model-leaderboard output | 2026-10-27 |
| Noise | identical bundles 0.12–0.22 public; same zip 0.10 and 0.15 | Utsav-X-bit | 2026-10-26 |
