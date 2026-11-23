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

## Scaffold and prompt levers for small models, checked against our traces (2026-10-31)

Sources checked 2026-10-31. "Ours" = E002 dev traces (eval/results/E002-edit-protocol/dev-s0, concurrency 1).

| Lever | External evidence | Ours | Verdict |
| --- | --- | --- | --- |
| Localize with lexical search, not embeddings | aghasalim hit@5: embed 0.29, grep 0.41, BM25 non-test 0.64 (above). Agentless localizes file → function → line (https://arxiv.org/abs/2407.01489); SWE-Fixer: BM25 top-30 then pick (https://arxiv.org/html/2501.05040v1) | system.md step 1 tells the model to use search_similar_code instead of grep when no path is given; its results contain a gold file in 7/29 calls; it is the first localization call in 7/31 tasks; wrong file 5-6/25 failures | test: E010 (prompt line) and E006 (BM25 skill) |
| One worked example in the prompt | SWE-agent ships a demonstration (https://arxiv.org/abs/2405.15793). Gemma 4 26B-A4B (3.8B active) in mini-swe-agent submitted only after unique-match str_replace + one few-shot example + re-view after a failed edit (practitioner, 1 task: https://ai-muninn.com/en/blog/dgx-spark-gemma4-swe-bench-scaffold-engineering) | no example in system.md | test: E011 (brace-free, short) |
| Linter on every edit | SWE-agent: edit-with-lint is the most important interface piece; failed edits in 51.7% of GPT-4T trajectories; P(eventual success) 90.5% → 57.2% after one failed edit (same paper) | 3 SyntaxError patches + 1 circular import of 25 failures; edit_file cannot be changed | E004 (one check before submit) in screen-1031; per-edit check only if E004 leaves broken patches |
| Gather context, validate, act on errors | Beyond Resolution Rates (9,374 trajectories, 19 agents): context gathering and validation predict success; framework matters less as models get stronger (https://arxiv.org/abs/2604.02547) | 9/25 failures never ran code; 3 tasks with no command: 0 resolved; all 6 resolved ran pytest | E009 in screen-1031 (biased against at concurrency 4); E012 = drop "under 8-10 turns" |
| Less thinking | Overthinking correlates with failure; reasoning models overthink ~3x (https://arxiv.org/abs/2502.08235) | completion tokens per call: median 222, p90 922, max 4478; budget 4096 rarely binds | ruled out for now: no data says E4B overthinks |
| Observation masking / summarization | Masking halves cost and matches summarization (https://arxiv.org/abs/2508.21433) | 4 dev overflows (input > 16k) | not possible in a declarative bundle; E005 (output reserve 8192, graphComp's fix) in screen-1031 |
| Two cheap attempts, pick one | Overthinking paper: 2 low-effort samples + selection, 27.3% at 43% less compute | harness runs one trajectory per task | ruled out (harness) |

## Distillation into small agents after adapter v1 looped (checked 2026-11-19)

| Finding | Evidence | Implication for us |
| --- | --- | --- |
| Off-policy SFT trains only on teacher states; the student drifts and compounds errors. Teacher labels on student-visited states fix it | Revisiting DAgger (2605.12913): Qwen3-4B-Instruct-2507 / Qwen3-8B, teacher Qwen3-Coder-30B-A3B, OpenHands, SWE-Gym. SWE-bench Verified 4B: base 11.2, SFT (684 verified trajectories, 3 epochs) 22.9, OPD 23.4, DAgger 27.3; 8B 7.7 / 23.4 / 26.2 / 29.8. Teacher labels every visited state; teacher turn prob β = max(0.6, 1 − 0.2(i−1)); 5 rounds × 512 rollouts at T 0.7. 44% of OPD's no-submit failures were loops. https://arxiv.org/abs/2605.12913 | Best evidence for a v3: one DAgger round on top of v2 (student rollouts in our harness, DeepSeek labels, actions-only loss) |
| A few teacher steps at student-reached contexts beat more full demos at equal budget | A Few Teacher Steps Go a Long Way (2607.04574): HotpotQA, ALFWorld, Terminal-Bench-Dev; short unfiltered continuations match success-filtered ones. https://arxiv.org/abs/2607.04574 | One-step labels (no teacher execution) can be done offline from the request logs |
| Teacher should correct only the student's first error | SCoRe (2509.14257, ICML 2026): student rollouts, teacher fixes earliest error, SFT then short-horizon RL from the verified prefix; 7B student closes the gap to a 72B teacher on 12 benchmarks. https://arxiv.org/abs/2509.14257 | Cheaper labelling variant; RL part out of scope before Nov 28 |
| Small students learn badly from strong teachers' reasoning | Small Models Struggle to Learn from Strong Reasoners (2502.12143, ACL Findings 2025): ≤3B models do better on short CoT or smaller teachers; Mix Distillation +8 points for Qwen2.5-3B. https://arxiv.org/abs/2502.12143 | Explains v1; style of thoughts must be checked before training (behaviour probe) |
| Targets the student already finds likely train better and forget less | I Learn Better If You Speak My Language (2402.11192, EMNLP 2024): lower target perplexity correlates with better fine-tuning. SDFT (2402.13669, ACL 2024): model rewrites targets in its own words, less forgetting. https://arxiv.org/abs/2402.11192 · https://arxiv.org/abs/2402.13669 | Option: E4B writes its own thoughts at teacher states, keep samples whose action matches the teacher's |
| OPD needs compatible thinking patterns and a teacher that adds knowledge | Rethinking OPD (2604.13016, ICML 2026 workshop): a stronger teacher alone does not help; fix with a short SFT cold start. https://arxiv.org/abs/2604.13016 | 31B → E4B OPD only after SFT, not before the freeze |
| Multi-turn OPD for small agents is active work | ATOD 2606.27814, Guided-OPD 2606.15912, SOD 2605.07725, OG-OPD 2609.35319, Harness-Aware Distillation 2610.02858 (fewer unproductive loops than OPD); mostly ALFWorld/WebShop with Qwen3 students | Watch only; nothing SWE-specific at E4B scale |
| LoRA matches full FT on small SFT data if set up right | LoRA Without Regret (Thinking Machines, 2025): all layers incl. MLP, LR ~10× full FT, rank barely moves the optimal LR, LoRA dislikes large batches (keep < 32). LoRA Learns Less and Forgets Less (2405.09673): gap remains for code continued pretraining, closes for instruction tuning at high rank. https://thinkingmachines.ai/blog/lora/ · https://arxiv.org/abs/2405.09673 | Our r16, all linear layers, LR 1e-4, batch 8 fit; trained on the decompressed QAT weights, as served. Open: 1 vs 3 epochs |
| Thinking models repeat under near-greedy decoding | Qwen3 docs: thinking mode T 0.6, top-p 0.95, top-k 20; no greedy (endless repetitions). https://qwen.readthedocs.io/en/latest/getting_started/quickstart.html | E014 runs T 0.2 with 1% repeats, so no case for base; check adapters at the bundle's T |

## Teacher corrections on the student's own runs (approach B, checked 2026-11-20)

| Finding | Evidence | Implication for us |
|---|---|---|
| On-policy data matches teacher-trace SFT in-domain and protects out-of-domain skills | Opera (2609.33987): Qwen3.5-9B, full SFT on 67 hard SWE-Bench Pro tasks; held-out repos base 28.7, teacher rollouts 39.5, critic-guided student rollouts 38.9; Terminal-Bench 2.1 base 23.6, teacher-trained 7.9, critic-guided 25.8. Critic notes removed from context; 4.9% of turns rewritten as the student's reasoning. https://arxiv.org/html/2609.33987v1 | B's main advantage is lower risk of breaking E4B (v1-style), not a larger in-domain gain; the hidden set is the same task type on unseen repos |
| Teacher-only distillation can hurt transfer; a stronger cross-family teacher is not a better teacher | SWE-growth (2611.23876): Qwen3-Coder-30B; teacher distillation SWE-Pro 27.7 -> 30.8 but TB2.1 11.0 -> 9.8; DeepSeek-V4-Pro as teacher (51.2 itself) gives a student of 31.1 vs 31.7 with Qwen3.6-35B. https://arxiv.org/html/2611.23876 | Our DeepSeek -> Gemma gap is a recurring negative; keep teacher-written tokens to a minimum |
| Correct only the earliest error, let the student resume, train the corrected (mostly student-written) trajectory | SCoRe (2509.14257, ICML 2026): Qwen2.5-7B, teacher Qwen2.5-72B, math/QA/search (no SWE); BC 43.0, correction SFT 46.1, + short-horizon RL 52.3 (teacher 51.1); the student's success after the fix verifies it; most tasks need 1 correction. https://arxiv.org/html/2509.14257v3 | SFT-only gain over BC is +3.1; the big gain is from RL, which we cannot do before the freeze |
| A few teacher steps at student-reached contexts beat full demos at equal budget; filtering by success is not needed | Few Teacher Steps (2607.04574): switch turn uniform over the student's trajectory, K teacher turns, loss on teacher turns only; K=3 best (HotpotQA, TB-Dev), K=5 on ALFWorld; TB-Dev Qwen3-8B (teacher GLM-4.6) at 10% of the BC corpus: BC 11.4, K=3 16.0/19.0; recommends SFT on demos first. https://arxiv.org/html/2607.04574v2 | Switch points need not be "first error"; K>1 needs the teacher to act in the sandbox (CPU kernel with internet, no GPU quota) |
| LLM step critics are inaccurate, yet masking flagged steps still helps | SRFT (2605.10674): Claude 4 Sonnet critic on SWE-smith trajectories, harmful-step precision 0.60 recall 0.28; Qwen2.5-Coder-32B SWE-bench Verified naive 28.5, RFT 30.9, critic-masked 32.2 (7 runs); only up to 24% of steps in unresolved runs are mistakes. https://arxiv.org/html/2605.10674v1 | "First error" found by a teacher will often be wrong; disagreement is not error |
| Hindsight (seeing the outcome) makes intervention labels better | HiSentinel (2609.39957): 1.7B sentinel, SWE-bench Verified Mini 34% without distillation, 36% causal teacher, 44% hindsight teacher. https://www.alphaxiv.org/abs/2609.39957 | Give the judge the gold patch and test results (training-pool tasks only) |
| Splice at the first error teaches revision and avoids loops | Agent-R (2501.11425): MCTS, self-generated correct branch, +5.59% over baselines on 3 interactive environments, fewer loops. https://arxiv.org/abs/2501.11425 | Recovery rows (keep the error, train the fix) are an alternative to prevention rows |

## Making corrections work for a small student (checked 2026-11-22, after S2 and S2-j2 failed G3)

Our failure: a hindsight correction at one step mid-run is rarely taken by E4B (2% own, 26% with a hint) and
rarely rescues the run (2/19, 1/7 resolved). The methods that work deliver guidance differently.

| Finding | Evidence | Implication for us |
|---|---|---|
| Hint at the start beats the same hint mid-run | Hindsight Hint Distillation (2605.11556): a stronger model sees the problem, gold patch and the compressed failed run and writes a 2-3 sentence hint ("must NOT mention the trajectory, ground truth patch, or agent actions"); the hint is appended to the problem statement, fixed for the whole re-rollout; train on resolved, fully self-generated runs. SWE-bench Verified pass@1: Qwen2.5-72B RFT 44.0, HHD 51.2, same hints injected mid-trajectory (HHD-M) 47.2; GLM-4.5-Air 38.0 / 42.0 / 41.0. One run each, no model under 10B, no yield or leakage numbers. https://arxiv.org/html/2605.11556v1 | Re-run E4B from the start with a persistent hint instead of injecting one step; train only E4B-written tokens |
| A critic that coaches the whole run, notes persistent until resolved | Opera (2609.33987): review every 5 turns from turn 3 plus at finish attempts, when stuck (3 repeats/failed commands) or after 6 actions without a successful edit; at most one open note (operator, evidence, location, required change, how to verify), inserted before the next turn and kept until an audit finds its criterion met; a note at a finish attempt replaces the submit. Training: every resolved critic-guided student run on 67 SWE-Bench Pro tasks, notes removed, the note's diagnosis rewritten as the model's own reasoning on 4.9% of turns; full SFT 3 epochs. Qwen3.5-9B held-out SWE-Pro 28.7 -> 38.9 (27B-teacher rollouts 39.5); Terminal-Bench 23.6 -> 25.8 (teacher data 7.9). Critic has no gold patch. https://arxiv.org/html/2609.33987 | The strongest SWE evidence for a small student; needs a live critic in the rollout (internet + key in the GPU session) |
| Hints as privileged context for the same policy, bounded effect | AHEAD (2608.24114): LLM analyzer marks error steps in failed runs; the policy with hint vs without gives a per-token log-prob gap that scales the GRPO advantage (x0.9-1.1, decays to 0 by step 50); no imitation of the hint. Qwen 1.7B-7B on ALFWorld/WebShop/search: +10-26 points over GRPO; nothing on SWE. https://arxiv.org/html/2608.24114 | An RL-stage option later; does not solve "E4B ignores the hint" |
| Related | Steer, Don't Solve (2606.21811): small critics for large code agents, +5.6-16.0 resolved. Guided-OPD, Stochastic Teacher Intervention (2610.10878), SteerDistill (2611.13410), FutureBridge-OPD (2608.01953): teacher turns mixed into student rollouts. SWE-Bench++ (2512.17419): hint injection on failed tasks, 145 trajectories. | Same direction; not read in full |
| Failures as negatives: DPO on failed vs successful runs of the same task | ETO "Trial and Error" (2403.02502, ACL 2024): agent explores, failed trajectories paired with successful ones on the same task (only pairs with different rewards), DPO, several explore-train rounds; reported better than success-only SFT, also in self-play without expert runs. SCoRe: the stage that uses failures (RL) gave +6.2 on top of +3.1 from correction SFT. https://arxiv.org/abs/2403.02502 | Parked 2026-11-22 (user: after the main approach): E4B's S1 failures + its hinted/plain successes are ETO pairs (~40 now, ~100 after the next data round); DPO from the SFT adapter (--init-from), reference = base with the adapter off; gate on held-out pairs (prefers success > 50%?) before any eval |
