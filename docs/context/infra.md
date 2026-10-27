# Infrastructure

## What Kaggle gives you

| Resource | What you get | Use it for |
| --- | --- | --- |
| Daily scored submission | 1/day: full ~12 h run on 4×L4 over ~120 hidden tasks, scored on Kaggle's side; the zip-building notebook needs no GPU (a public one ran in 26 s) | The only true score; public half only; queues of 14–33 h reported |
| L4x4 notebooks | 4×24 GB, competition-attached only, internet off, 12 h sessions, charged at 2× quota | E4B evals that count, E4B training, adapter serving checks |
| T4×2 or P100 | 16 GB per GPU, same 30 h/week pool at 1× | Quick E4B experiments (note: different GPU than the scorer) |
| TPU | up to 20 h/week (separate quota), 9 h sessions, 330 GB host RAM | Only if working in JAX; adapters must end as PEFT safetensors for vLLM |
| CPU notebooks | 4 cores, 30 GB RAM, no GPU quota | Gold/empty calibration, data prep, zip building |
| Storage | 20 GB saved output per notebook; datasets ≤ 200 GB each, 200 GB private total | Adapters, trajectory sets, chained sessions (`kernel_sources`) |
| Attached assets | competition data, wheelhouse (`metric/gemma-4-developer-agent-wheelhouse` per a participant), Gemma 4 QAT checkpoints | No downloads inside Kaggle |

Quota math: ~5 weeks × 30 h = 150 quota hours = at most 75 hours on L4x4. A 12 h L4x4 session costs 24 quota
hours. Don't rehearse full runs in notebooks — the daily submission is the rehearsal. Linking Colab Pro/Pro+ adds
15/30 h/week (limited-time promotion); each teammate has their own quota.

Internet is off in competition L4x4 notebooks: training libraries not in the Kaggle image (e.g. TRL, PEFT
versions you need) must be uploaded as a private dataset of wheels.

Sources: https://agentdeals.dev/vendor/kaggle · https://aimultiple.com/free-cloud-gpu ·
https://github.com/Fearoff5214/Gemma_4_Kaggle_hackathon · https://github.com/Utsav-X-bit/Gemma-4-Agent

## What the Mac (M2, 16 GB) can do

| Task | Verdict |
| --- | --- |
| Claude Code, repo, Kaggle CLI, skills, validator, analysis | Yes — the control centre |
| Official harness end to end | Yes via its subprocess sandbox (one team ran it on macOS); Docker Desktop works but is heavy and may emulate x86 |
| E4B locally (llama.cpp or MLX, ~2.5 GB 4-bit) | Yes, for debugging prompts/skills; scores are not comparable to the scorer |
| E4B via API | Fireworks lists Gemma 4 E4B at $0.20/$0.20 per M; tool-calling support unconfirmed |
| 31B locally | No — ~17 GB+ in 4-bit; macOS lets the GPU use ~75% of 16 GB |
| Teacher pilot (API teacher + local sandbox) | Yes, slowly (2–3 tasks in parallel) |
| Full teacher run, real training, adapter serving check | No |

## Local E4B on the Mac (for debugging only)

Option A, llama.cpp (OpenAI-compatible server, tool calls via the model's chat template):

    brew install llama.cpp
    # download a Gemma 4 E4B instruct GGUF (Q4_K_M) from Hugging Face (accept the Gemma terms first)
    llama-server -m <path>/gemma-4-E4B-it-Q4_K_M.gguf --jinja -c 32768 --port 8080

Option B, MLX:

    pip install mlx-lm
    mlx_lm.server --model mlx-community/gemma-4-E4B-it-qat-4bit --port 8080

Then point the harness at `http://localhost:8080/v1` (see HARNESS_README in the wheelhouse for the endpoint
setting). Verify tool calls come back as structured tool calls before trusting a run. Leave headroom: macOS +
Docker + model must fit in 16 GB; prefer the subprocess sandbox locally.

## Rentals (only these)

- **CPU VM for the full teacher run (a few days):** 32–64 vCPU, 128–256 GB RAM, 1–2 TB disk, Docker. Each
  sandbox takes 2 vCPU / 4 GB, so 64 vCPU ≈ 25–30 parallel rollouts.
- **Optional 1×H100 (or 2×) for distillation/RL** if Kaggle's 12 h sessions are too limiting: $1.99–3.99 per
  GPU-hour on specialist clouds. https://intuitionlabs.ai/articles/h100-rental-prices-cloud-comparison
- **Optional scorer replica:** GCP g2-standard-48 (4×L4, 48 vCPU, 192 GB) at $4.00/h on-demand, $3.29 spot,
  for serving checks outside Kaggle quota. https://calculator.holori.com/gcp/vm/g2-standard-48/us-central1

If a university cluster is available: fine for training (no Docker needed), but the official sandbox needs Docker,
which HPC clusters usually forbid — keep rollouts and evals on Kaggle or a cloud VM.

## Budget (estimate)

| Item | Estimate |
| --- | --- |
| Teacher pilot | < $20 |
| Full teacher run (~10k attempts) | $580–1,340 on DeepSeek V4 Flash or Qwen3-Coder; cheaper with Gemma 4 31B |
| CPU VM | a few days |
| Optional GPU hours for distillation/RL | $50–300 |
| **Total** | **roughly $700–1,700** |
