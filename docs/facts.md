# Facts ledger

Every fact that drives a decision, with its source and the date checked. "Unofficial" = a participant repo or
forum post: re-verify against the official pages or the wheelhouse source before relying on it.

## Needs re-verification

- L4x4 accelerator ID for `kaggle kernels push --accelerator` (`NvidiaL4X4` is not in one public list of IDs)
- Whether the official sample instruction uses `{problem_description}`
- Exact rules text of section 2.6 (external data and tools) on the official rules page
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
| Serving | 4×L4, vLLM TP 4, util 0.80, max_model_len 32,768 | https://github.com/fatu/gemma4-dev-agent (unofficial) | 2026-10-26 |
| Budget | 12 h total incl. setup, sequential; overrun gives no score | Utsav-X-bit; https://github.com/Maukthik/gemma4 (unofficial) | 2026-10-26 |
| Sample budget | 1 min / 10 calls (scores near zero) | Maukthik (unofficial) | 2026-10-26 |
| Sandbox | 2 vCPU, 4 GiB RAM per task; offline | https://github.com/Gosling-dude/gemma4-developer-agent (unofficial) | 2026-10-26 |
| Templating | Only {problem_description} allowed in instructions | Maukthik; Gosling-dude (unofficial) | 2026-10-26 |
| Thinking | thinking_budget not enforced by the harness | Gosling-dude (unofficial) | 2026-10-26 |
| LoRA serving | --max-loras 8 --max-lora-rank 128; rank-16 adapter serves on wheelhouse v28 (vLLM 0.19.1) | https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744331 | 2026-10-26 |
| Submissions | 1 per day; 2 finals | Peoplerepabulic (unofficial) | 2026-10-26 |
| External data/tools | "publicly available to all participants at no/minimal cost"; winners deliver training + inference code and environment description; OSI licence | https://github.com/sweeden-ttu/developer-agent (summary of rules 2.5, 2.6, 2.8) | 2026-10-27 |

## Kaggle resources

| Fact | Value | Source | Checked |
| --- | --- | --- | --- |
| GPU quota | ~30 h/week (P100 or 2×T4); L4x4 at 2× in competition notebooks | https://agentdeals.dev/vendor/kaggle; Utsav-X-bit | 2026-10-27 |
| Sessions | 12 h CPU/GPU, 9 h TPU; TPU up to 20 h/week | AgentDeals | 2026-10-27 |
| Storage | 20 GB /kaggle/working; datasets ≤ 200 GB each, 200 GB private total | AgentDeals | 2026-10-27 |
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
| Small-model best public | ~0.06 | Utsav-X-bit (as of 2026-10-20) | 2026-10-26 |
| Noise | identical bundles 0.12–0.22 public; same zip 0.10 and 0.15 | Utsav-X-bit | 2026-10-26 |
