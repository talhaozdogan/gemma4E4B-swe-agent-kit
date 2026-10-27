# Handoff briefing

From the planning session with the user on Oct 26–27, 2026. Written so the next Claude session can
continue without re-deriving anything. Living playbook (Claude Doc): https://claude.ai/artifact/FkxR4nKniCq16MxaUQcNJG

## 1. Who you're working with

- An AI/LLM researcher. Wants honest, evidence-based answers, and wants unverified claims flagged as such.
  They push back on weak evidence (they caught that converting foreign trajectories is unproven); answer
  with sources and say what is measured versus estimated.
- Hardware: MacBook Pro, base M2, 16 GB unified memory. No local NVIDIA GPU.
- Kaggle: joined the competition, accepted the rules, downloaded the data and the wheelhouse, ran the
  official Getting Started notebook unchanged and submitted it as a probe. The solo-or-team decision has
  been made; ask which.
- Focus decided Oct 27: **the small-model bonus only**. Do not spend effort on a 31B entry.

## 2. The competition in brief (details: `docs/facts.md`)

- Kaggle "Google – The Gemma 4 Developer Agent Competition". Post-train an open Gemma 4 model into an offline
  coding agent that fixes hidden Python issues; a task counts only if its hidden tests pass after the patch.
- Prizes: main $65k (37/18/10k), small-model bonus $10k (best E2B/E4B entry), paper track $35k (15/10/10k).
- ~120 hidden tasks from private repos, 50/50 public/private. 12 hours total, sequential; over 12 h = no score.
- Submission: `submission.zip` with `agent.yaml` at root; declarative Google ADK config; prompts, skills,
  sub-agents, optional PEFT LoRA adapters; ≤ 3 GiB. Built in a Kaggle notebook. 1 per day, 2 finals.
- Scorer: 4×L4, vLLM TP 4, 32k context shared by input and output; internet off.

## 3. Why the small-model bonus (decision of Oct 27)

- **The main track is crowded and noisy.** Public top 0.24, dozens of teams at 0.22 (Oct 25). On ~60 private
  tasks a 0.23 agent swings about ±3 tasks (binomial). Beating one 0.24 rival 95% of the time needs about 8
  more tasks (~0.37 true), and dozens of rivals sit near the top.
- **The small-model bar is low.** Best public E2B/E4B score was about 0.06 on Oct 20. If a trained E4B reaches
  0.15 (an assumption to test) it beats a 0.06 entry about 95% of the time.
- **Small models gain most from training.** SWE-Lego took an 8B model to 42.2% on SWE-bench Verified with
  fine-tuning alone. Most E4B entries will be cheap hedges ported from 31B setups.
- **It fits the user's resources.** E4B LoRA trains free on Kaggle L4x4 (~17 GB), runs locally on the Mac for
  debugging, and RL or distillation is affordable at this size.
- Rough odds (planning-session guesses, not measurements): bonus perhaps 30–50% with serious E4B training.

## 4. Strategy

1. **Reliability first.** No-patch endings, context overflow, loops, timeouts.
2. **Scripted E4B harness.** Fixed flow: localize (BM25 skill) → read top 3 ranges → reproduce in /tmp →
   edit (first edit early) → targeted tests → check-patch skill → submit_patch. Skills carry decisions.
   E4B is fast on 4×L4, so give it more calls than a 31B would get; the 32k context is its real limit.
3. **Native training data.** An open-weight teacher, called over API, drives the competition harness with the
   same tools, 32k context and call budget. Tools, context and budget match by construction.
4. **Train E4B.** LoRA fine-tuning on Kaggle L4x4 → if it wins, on-policy distillation from the 31B (31B scores
   E4B's own tokens) or GRPO-style RL with an execution reward.
5. **Prove everything.** Paired eval set (87 tasks, scores only), ≥ 8 discordant pairs and ≥ 75% won, then the
   daily Kaggle submission confirms. Debug on the dev set (31) only.
6. **Finals.** Two diverse E4B bundles, chosen Dec 1 by eval-set results, public score as a tiebreak.

## 5. Research findings that drive the plan (details and links: `docs/context/research.md`)

- Distilling verified trajectories from a stronger, different model is the proven recipe (SWE-Lego, CoderForge,
  SWE-smith, Open-SWE-Traces). But **every published result generated its data in the harness it was tested
  in**. Converting traces from another harness is unproven; switching harness cost 0.7–4.6 points in
  Open-SWE-Traces. Hence: native data first, converted data only as an ablation.
- Kimi-Dev: skills learned in another format transfer after in-scaffold fine-tuning on ~5k trajectories.
- On-policy distillation avoids format and exposure mismatch; it needs a shared tokenizer (likely: model card
  lists a 262k vocabulary for every Gemma 4 size; confirm with `tools/compare_tokenizers.py`).
- Competition measurements: the shipped graph tools rarely help (embedding hit@5 0.29 vs BM25-over-source 0.64);
  context overflow is the largest single loss for the 31B (16 dev tasks hit 16k input tokens, none resolved).
- Teacher traces from Qwen3-Coder (non-thinking) left ~10 turns per trajectory without learnable text for a
  thinking-mode Gemma; Open-SWE-Traces found thinking-mode distillation underperformed no-think. Run the teacher
  in non-thinking mode with a one-line rationale before every tool call; deploy E4B with thinking off unless an
  A/B says otherwise.

## 6. Teacher plan

- Pilot first (this week): 30 training-pool tasks × 3 samples per teacher inside the harness. Compare resolve
  rate, calls used, trajectory length. Each pilot costs a few dollars.
- Candidates: DeepSeek V4 Flash ($0.14/$0.28 per M, MIT), Qwen3-Coder-480B ($0.30/$1.00, cached $0.10, Apache),
  GLM-5.2 ($1.40/$4.40, MIT, expensive), and **Gemma 4 31B** ($0.10–0.20 in / $0.34–0.51 out). The 31B is a
  weaker teacher but same family and chat template, and likely the same tokenizer (to confirm); whether a smaller capacity gap helps E4B imitate
  it is a hypothesis for the pilot to test.
- Full run: ~10k attempts ≈ $580–1,340 on the cheap teachers (assumes ~30 calls/attempt, 14k-token average
  prompt, 250 output tokens/call). Needs a CPU VM with Docker for ~25–30 parallel sandboxes.
- Generation settings: loosen wall-clock caps (API streams are slow), keep the call cap binding; pin one
  provider; log model/provider/date per trajectory; check rate limits; MIT/Apache weights and hosts whose
  terms allow training on outputs.

## 7. Infrastructure (details: `docs/context/infra.md`)

- **Mac:** control centre (Claude Code, repo, Kaggle CLI, skills, analysis); runs the official harness via its
  subprocess sandbox; runs E4B locally (llama.cpp or MLX, ~2.5 GB 4-bit) for debugging. Can't run the 31B.
- **Kaggle:** daily submission = the only true score (scored on Kaggle's side, not your quota). L4x4 notebooks
  (2× quota, ~15 real hours/week) for E4B evals, E4B training, adapter serving checks. CPU notebooks for
  calibration. TPU (20 h/week, separate) only if working in JAX.
- **Rent:** a CPU VM (32–64 vCPU, 128–256 GB RAM, Docker) for a few days during the full teacher run. Optional
  1×H100 for distillation/RL if Kaggle sessions are too short.
- **Budget:** roughly $700–1,700 total: teacher $580–1,340, a CPU VM for a few days, maybe $50–300 of GPU hours.

## 8. Status (as of Oct 27)

Done: rules accepted, data and wheelhouse downloaded, baseline probe submitted, team decision made, this kit built.
Not done (this week): gold/empty calibration and frozen splits; harness running locally; skill-sandbox check;
prompt-only E4B probe submission; teacher pilot; paper go/no-go (Nov 1).

## 9. Open questions to resolve early

1. Accelerator ID / settings for L4x4 when pushing notebooks with the Kaggle CLI (`--accelerator`); check the
   Getting Started notebook settings and `kaggle kernels push --help`. `NvidiaL4X4` is not in one public list.
2. Can skill scripts read `/workspace` inside the official sandbox? (One team saw an empty directory at first.)
3. Does the official sample instruction use `{problem_description}`? If so, keep it in our prompt.
4. Do E4B and 31B tokenizers match exactly (needed for on-policy distillation)?
5. Does Gemma 4 E4B tool calling work through llama.cpp/MLX servers on the Mac with the harness?
6. Which teacher wins the pilot? Does the 31B-as-teacher hypothesis hold?
7. Rules section 2.6 wording on paid API teachers: read the official rules page; ask on the forum if unclear.
8. Paper track go/no-go by Nov 1, scoped to results available by Nov 10.
9. Where does the small-model leaderboard stand now? (pinned notebook, updates daily)

## 10. Working agreements

- One variable per experiment; paired statistics; lab notebook entry for every run.
- Ask before spending more than $20 on an API run or renting GPUs.
- Never submit without the validation marker; one submission per UTC day; nothing new after Nov 28.
- Label unofficial facts; re-verify against official sources before relying on them.
