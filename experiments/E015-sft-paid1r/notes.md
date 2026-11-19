# E015-sft-paid1r

## Hypothesis

The first LoRA adapter (trainer-paid1r v1) on the main agent of the E014 bundle resolves 2-6 more eval tasks than
E014 (16/87, screen-skills). The training rows are DeepSeek V4 Pro trajectories inside this same bundle (same tools,
prompts, check-patch skill), resolved by the hidden tests, with calls that break the bundle's rules masked (stale
edits, unchecked submits, tool errors). So the adapter should learn the habits E4B lacks: viewing a file right before
editing it, short outputs, a check before submit. Prompt changes E004-E014 stayed within noise, which points at the
model, not the instructions. Risks: decode 23% slower (90 vs 116 tok/s, serving gate) against the 4 min cap; fewer
tool calls; 154 tasks may be too little data.

## Planned diff

- `bundle/agent.yaml`: `adapter: main_lora` after `model:` (the only file change against E014's bundle).
- `adapter-source.json`: trainer kernel ozdogant/trainer-paid1r, `train-run/adapter`, sha256 e50b18d7b797...;
  the A/B notebook copies it into `bundle-E015-sft-paid1r/adapters/main_lora/` after checking the sha256.
- Run 1 (dev timing gate): `python kaggle/ab-run/build.py E015-sft-paid1r --splits dev --name e015-dev --hours 1.5`,
  concurrency 1. Measure resolved, ended_by, minutes per task (/budget-check), calls and output tokens per call,
  edit failure rate, check-patch before submit; compare with E014 dev (screen-skills, 4/31).
- Run 2 (only if run 1 passes the stop rule): eval with an in-session E014 control arm, paired stats.

## Results

## Referee verdict

## Failure classes (top 3)

## Decision
