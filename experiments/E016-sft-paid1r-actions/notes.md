# E016-sft-paid1r-actions

## Hypothesis

Adapter v2 (trainer-paid1r-actions) on the main agent of the E014 bundle resolves 1-4 more eval tasks than E014
(16/87, screen-skills). Same rows as E015 (154 teacher-resolved training-pool tasks, DeepSeek V4 Pro in this bundle),
but the loss is on the tool calls only: the teacher's thoughts are masked, so E4B keeps its own thinking (v1 learned
the teacher's silent reads, stopped thinking and looped). Expected: the teacher's tool choices and arguments (fresh
views before edits, short calls, check-patch before submit) without the loss of reasoning. Off-policy covariate shift
is not addressed here; DAgger is the next step (docs/context/research.md, 2026-11-19).

## Planned diff

- `bundle/agent.yaml`: `adapter: main_lora` after `model:` (the only file change against E014's bundle; the bundle is
  byte-identical to E015's).
- `adapter-source.json`: trainer kernel ozdogant/trainer-paid1r-actions, `train-run/adapter`, sha256 dbb3af2dbbc3...
- Gate: behaviour probe at the start of the DAgger rollout session (kaggle/dagger-rollout --probe-data): if it fails,
  that session falls back to E014 as the student and E016 is dropped without a dev run.
- Run 1 (dev timing gate, only if the probe passes): `python kaggle/ab-run/build.py E016-sft-paid1r-actions --splits dev
  --name e016-dev --hours 1.5`, concurrency 1; compare with E014 dev (screen-skills, 4/31): resolved, ended_by, minutes
  per task (/budget-check), calls and output tokens per call, exact-repeat rate, check-patch before submit.
- Run 2 (only if run 1 passes the stop rule): eval with an in-session E014 control arm, paired stats.

## Results

- Trainer (ozdogant/trainer-paid1r-actions v1, Nov 19): 52/52 steps, 4.4 h session. HF loss on trained (action)
  tokens of 4 parity rows: base 0.28/0.51/0.66/0.45 -> adapter 0.18/0.26/0.37/0.25. Serving gate checks pass (adapter
  listed, 5/5 greedy outputs differ, 24k-token prompt answered with a tool call; decode 90.2 vs 116.7 tok/s). vLLM
  parity: the server ran out of GPU memory computing prompt logprobs (2 GiB log_softmax over a 2048-token chunk with
  the 262k vocabulary at gpu_memory_utilization 0.9) and died, so the behaviour probe did not run.

## Referee verdict

## Failure classes (top 3)

## Decision
