# Plan B: teacher corrections on E4B's own runs, then short-horizon RL (2026-11-20)

User decisions (Nov 20): approach B over v2/v3; performance over the internal Nov 28 freeze; the limit is the final
submission deadline (Dec 2 23:59 UTC) and 1 submission per day. Evidence: docs/context/research.md, "Teacher
corrections on the student's own runs". E014 stays the fallback final throughout.

## Idea in one paragraph

E4B (E014) attempts the 154 training-pool tasks. For each failed run, DeepSeek V4 Pro, with hindsight (gold patch and
test results; pool tasks only), finds the first decisive error and proposes a correction that is justified by what
was visible at that step. E4B's recorded steps are replayed up to the error, the correction is applied, and E4B
continues on its own; the tests verify the correction. Training data is almost entirely E4B's own text: verified
corrected runs (one teacher-chosen action each, phrased with an E4B-written thought) and E4B's own resolved runs.
Phase 2 adds SCoRe-style short-horizon RL from the pre-error states (where SCoRe's gain came from: BC 43.0 -> correction
SFT 46.1 -> + RL 52.3).

## Problems and how each is handled

| # | Problem | Mitigation | Checked at |
|---|---|---|---|
| W1 | Teachers misplace "the first error" (critic recall 0.28 in SRFT) | Hindsight judge: gold patch, FAIL_TO_PASS results, full student run incl. thoughts; typed errors only; verification by E4B's own continuation; 10 judged runs read by hand before resuming | G2, G3 |
| W2 | Little data (~100 failed tasks) | Rows also from E4B's continuations after the fix and E4B's own resolved runs; optional 2nd correction round on failed continuations; RL reuses each state G times | G3 |
| W3 | SFT-only gain is modest | Phase 2 RL from the pre-error states, rewards as in SCoRe | Phase 2 |
| W4 | Disagreement is not error | Judge must name one of: wrong_localization, wrong_hypothesis, broken_edit, skipped_check, loop, premature_submit, gave_up; "read a different file" is not an error unless the needed file is never read | G2 |
| W5 | Hindsight leaps ("edit B" only because the gold patch does) | Judge writes the visible justification; static checks (label_problem: unknown tool, bad arguments, edit of unseen text, rule breaks); identifiers in the correction must occur in the context; E4B's own samples first (4 unhinted; one matching becomes the step, fully E4B-written); hinted thoughts kept only if about as likely without the hint (prompt logprobs, server at 0.70 memory) | S2 |
| W6 | One correction round | Optional 2nd round; RL starts from later states too | G3 |
| W7 | Adapter tax (decode 90 vs 117 tok/s, 4 min cap): small. E014 dev logs: 88% of task time is LLM time, so ~+26% per task; on E014 eval (82 tasks, concurrency-4 timings) 15 tasks would newly reach the cap but only 1 of them is resolved now; the 12 h total has slack (5.4 h -> ~6.6 h for 120 tasks) | Dev counts time caps; if they cost tasks, raise max_time_minutes to 5 (budget-check first; a separate variable) | G5 |
| W8 | Pool tasks are teacher-solved (easier) | G1 measures E014 on the pool; RL focuses on hard states | G1 |
| W9 | Cross-family teacher (DeepSeek -> Gemma; SWE-growth: stronger teacher != better student) | Only one action per task is teacher-chosen; all thoughts are E4B's | rows |
| W10 | Replay diverges (non-deterministic tools, compaction and sub-agent calls) | Proxy serves every recorded call in order (main, sub-agent, compaction), compares each request with the recorded one, marks divergence and hands over to live E4B there; canary on the first 2 tasks | S2 canary |
| W11 | Eval noise (+3 tasks undetectable on 87) | Held-out agreement metric (15% of pool repos never trained) before dev; dev gate; eval with E014 control; daily submission as a probe | G4-G6 |

## Phase 0: build and test locally (now, before the reset)

1. Rollout: `kaggle/b-rollout` (built by kaggle/dagger-rollout/build.py) for E017-caps-5min = E014 with caps 5 min /
   60 calls / 70 turns (user OK, Nov 20; B student and control arm), concurrency 4, time-scale 1.6, 3.25 h. Built,
   compile-checked, embedded caps verified; not pushed.
2. Judge `training/b/judge.py` (DeepSeek; the user runs it with `!`): JSON output {k, error_type, evidence, correction
   (one tool call), visible_justification}; validation (k in range, tool and arguments valid, differs from the
   student's action, static checks, identifier check); `--dry-run` cost estimate and `--mock`; spend cap.
3. Replay proxy `training/b/replay.py`: OpenAI-compatible server between ADK and vLLM; per task a plan (recorded
   responses up to k, the step-k action, then live); divergence detection; tested on recorded runs with a mock vLLM.
4. Step-k thoughts: 4 unhinted E4B samples at the pre-error state; hint fallback with the likelihood filter.
5. Rows `convert.py --b`: verified corrected runs (loss on E4B's tokens and the step-k action, not on recorded steps
   before k that were errors), E014's resolved runs; static checks as in convert; card counters.
6. Hold-out: 15% of pool repos excluded from all training; agreement metric on their states in the gate.
7. Trainer: unchanged for SFT (worked 52/52 steps); gate already fixed (probe before parity, parity at 0.70).
8. Phase 2 code (built during Phase 1): `train_lora.py --weights` (advantage-weighted loss, CPU-checked), the RL
   rollout loop on the proxy (states, G samples, rewards), vLLM runtime LoRA reload to avoid restarts.

## Phase 1: data and SFT (week-1 quota, ~22 of 30 quota h)

| Step | What | Cost (estimate) | Gate (pre-registered) |
|---|---|---|---|
| S1 | E017 (E014 + caps) rollout on the 154 pool tasks, request logs | ~3 h session, ~6 quota h | G1: request-log canary passes; pool resolve rate 10-60% |
| J | Hindsight judge on failed runs (Mac, user runs) | ~$5 | G2: >= 60 valid corrections; 10 read by hand, <= 2 bad |
| S2 | Step-k thoughts + replay + E4B continuation | ~2 h, ~4 quota h | G3: replay divergence < 20%; >= 25 verified corrections (else 2nd round) |
| S3 | SFT on B rows (small data) | ~2 h, ~4 quota h | G4: loop probe pass; held-out agreement above base |
| S4 | Dev run (31 tasks, concurrency 1) | ~1.5 h, ~3 quota h | G5: no stop rule; >= 7/31 (E014 4/31) |
| S5 | Eval with E014 control | ~3.5 h, ~7 quota h | G6: stats-referee REAL, then a daily submission |

## Phase 2: short-horizon RL (week-2 quota from ~Nov 27, or a rented H100)

- States: pre-error states of the B tasks (solved after the fix, and the hard ones), plus later states of failed
  continuations. Start from the B-SFT adapter if G4-G5 passed, else from E014.
- Rollouts: G = 4 per state from the replayed prefix, horizon 8 steps or until submit, under E017's caps.
- Reward (SCoRe): 1.0 resolved; else 0.5 if the first action matches the verified correction; 0.1 if well-formed and
  different from the original error; 0 otherwise; a repeated call counts as not well-formed.
- Update: group-normalised advantages, one on-policy LoRA step per batch (ratio 1, no clipping needed), low LR.
- Cost per iteration (estimate): Kaggle ~4 h session (~8 quota h) or H100 ~1-1.5 h. 2-3 iterations; after each the
  loop probe and held-out agreement; then dev and eval as in Phase 1.

## Calendar (estimates; each step waits for its gate)

- Nov 20: Phase 0 items 1-6. Reset tonight: S1.
- Nov 21-22: J, S2, S3. Nov 22-24: S4, S5, submission probe.
- Nov 23-27: Phase 2 code and tests. Nov 27-Dec 1: RL iterations, dev, eval, submission probes.
- Dec 1-2: choose the two finals (E014 + the best verified E4B bundle).

## Stop rules

- G1 fails (E014 resolves > 60% or < 10% of the pool): stop B; the pool does not fit the method.
- G3 fails after a 2nd round: stop before training (too few teachable corrections).
- G4/G5 fail: no eval; read dev traces (dev only), decide between Phase 2 from E014 and stopping.
- Any adapter that loops or hits more time caps than E014 on dev is dropped.
