# Research findings

What the literature and other teams' measurements say, mapped to the small-model plan. Checked Oct 26–27, 2026.
Numbers are as reported by each source; "vendor" means self-reported.

## Training data and distillation

| Finding | Evidence | Implication for us |
| --- | --- | --- |
| Distilling verified trajectories from a stronger, different model works | SWE-Lego: SFT only, Qwen3-8B 42.2%, Qwen3-32B 52.6% on SWE-bench Verified; step-level error masking + length curriculum add ~3.8 points; 49.6% / 58.8% with test-time scaling. https://arxiv.org/html/2601.01426 | Assistant-only loss, mask turns whose tool call errored, short trajectories first |
| Large open trajectory sets exist | CoderForge-Preview: 258k test-verified trajectories (155k pass) over 51k tasks, Qwen3-Coder-480B in OpenHands; Qwen3-32B 23.0% → 59.4%. https://www.together.ai/blog/coderforge-preview | Useful only as an ablation here (different harness) |
| Published data is generated in the harness it is tested in | Agent Data Protocol converts datasets into each harness's format (Qwen2.5-Coder-32B 2.2% → 40.3% in SWE-agent, 10.6% → 36.8% in OpenHands) but trains and evaluates inside the same harness; doesn't say whether observations are re-executed. https://arxiv.org/html/2510.24702v1 | Generate natively in the competition harness |
| Switching harness costs a few points | Open-SWE-Traces: trained in one scaffold, tested in the other: −0.7 to −4.6 points on SWE-bench Verified / Multilingual. Thinking-mode distillation underperformed no-think. https://arxiv.org/html/2606.16038 | Converted data only as an ablation; teacher non-thinking, E4B thinking off by default |
| Foreign-format skills transfer with some native data | Kimi-Dev: agentless-trained prior adapted to SWE-agent with 5,016 SWE-smith trajectories (Claude 3.7 teacher) → 48.6%; a strong prior needs few in-scaffold tokens. https://arxiv.org/pdf/2509.23045 | Always finish on native data |
| Self-distillation alone is thin | graphComp: 280 own 31B attempts → 45 verified trajectories. https://github.com/SauravBellam/graphComp | Gemma's own runs only as a last round |
| On-policy distillation | Student samples in its own environment; teacher scores each sampled token (prefill only); needs a shared tokenizer. https://primeintellect.ai/rl-glossary/on-policy-distillation · https://thinkingmachines.ai/blog/on-policy-distillation/ | 31B → E4B in the exact harness; model card lists 262k vocab for all sizes (confirm files) |
| RL works but is expensive at 32B | DeepSWE: Qwen3-32B pure RL, 23% → 42.2% Pass@1 after 200 steps, 64 H100s × 6 days. https://together.ai/blog/deepswe | Plausible for E4B at small scale, after SFT |
| Mixed verification beats either alone | R2E-Gym: execution-based and execution-free verifiers each ~42–43%; combined 51%. https://nips.cc/virtual/2025/131676 | Inside the budget: repro + targeted tests + scripted patch review |

## Where conversion breaks (why we generate natively)

- The teacher's reasoning was conditioned on what it saw (e.g. OpenHands shows a whole file; our read_file caps
  at 150 lines). Re-executing gives correct observations but the next thought refers to the old ones.
- Filtering to 32k keeps mostly easy tasks: graphComp kept 36,442 of ~136k; SWE-Lego found trajectory length
  correlates r = −0.95 with resolve rate.
- Budget habits: successful CoderForge traces average 48–56 steps; our budget is far tighter.
- Thinking mismatch: Qwen3-Coder is non-thinking; ~10 turns per trajectory had no learnable text for a thinking
  Gemma template (graphComp).

## Competition-specific measurements (unofficial, other teams)

| Finding | Value | Source |
| --- | --- | --- |
| Localization hit@5 (file edited by gold patch in top 5) | embed 0.29, graph 0.30, grep 0.41, BM25 0.48, BM25 non-test 0.64 | https://github.com/aghasalim/gemma4-code-graph-localization |
| Graph data quality | no async functions; 21.9% duplicate vectors; only "calls" edges | same |
| Embedding tool input | accepts symbol names only; 57 of 129 issues match no node | same |
| 31B graph-tool use | 10.9% of tasks call any graph tool; forcing calls didn't help (8/23 vs 10/23) | graphComp |
| Context overflow | 16 dev tasks hit 16,384 input tokens, none resolved; output reserve 8,192 fixed it on E4B | graphComp |
| Noise | two runs of the same agent disagree on ~3 of 23 dev tasks | graphComp |
| Base 31B on dev | 38/103 valid (single-file 35/73, multi-file 3/30) | graphComp |
| LoRA serving | rank-16 adapter serves on wheelhouse v28 (vLLM 0.19.1); LoRA doubles CUDA-graph memory | https://www.kaggle.com/competitions/gemma-4-developer-agent/discussion/744331 |
| Adapter bug history | Unsloth-trained Gemma 4 adapters loaded but ignored in vLLM | https://github.com/vllm-project/vllm/issues/41754 |
| Templating | any `{word}` other than `{problem_description}` in instructions crashes ADK | https://github.com/Maukthik/gemma4 |
| Thinking budget | not enforced by the harness | https://github.com/Gosling-dude/gemma4-developer-agent |
| Skill sandbox | skill scripts once saw an empty directory in the official subprocess sandbox | Gosling-dude |
| Command timeout | a 120 s command timeout also capped the grading test run | Gosling-dude |

## Gemma 4 model card numbers (E4B vs 31B)

LiveCodeBench v6 52% vs 80%; tau2 (avg of 3) 42.2% vs 76.9%; Codeforces ELO 940 vs 2150; vocabulary 262k for
all sizes; E4B 4.5B effective / 8B with embeddings, 128k context. https://ai.google.dev/gemma/docs/core/model_card_4

## Open-weight teacher options (Morph, July–Sept 2026; vendor scores are upper bounds)

| Model | Params | SWE-bench Verified | License | Price in/out per M |
| --- | --- | --- | --- | --- |
| DeepSeek V4 Flash | 284B / 13B active | 79.0% vendor | MIT | $0.14 / $0.28 |
| MiniMax M3 | ~230B / ~10B | 80.5% vendor | community license | $0.30 / $1.20 |
| GLM-5.2 | 744B / 40B | ~78.7% Epoch AI estimate | MIT | $1.40 / $4.40 |
| DeepSeek V4 Pro | 1.6T / 49B | 80.6% vendor | MIT | $0.435 / $0.87 |
| Qwen3-Coder-480B | 480B / 35B | — | Apache 2.0 | $0.22–0.35 / $1.00–1.80 (OpenRouter) |
| Gemma 4 31B | 30.7B dense | — | Gemma terms | $0.10–0.20 / $0.34–0.51 (OpenRouter) |

https://www.morphllm.com/best-open-source-coding-model-2026 · https://openrouter.ai/qwen/qwen3-coder ·
https://openrouter.ai/models/google/gemma-4-31b-it
