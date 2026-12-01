# Lab notebook

One dated entry per experiment or decision, newest first. Numbers always carry their run ID.

<!--
## YYYY-MM-DD — E001-baseline
- Variable: none (reproduce public baseline)
- Holdout s0/s1/s2: x/38, y/38, z/38 | Shadow: a/30
- Referee: n/a | Budget: P(>11 h) = 0.4%
- Top failure: NO_PATCH (n)
- Decision: keep as parent for E002
-->

## 2026-10-31 — Teacher smoke: DeepSeek flash and v4-pro drive the harness (not training data)

- tools/teacher_smoke.sh, E002 bundle, Mac subprocess sandbox, 3 dev tasks (rich_3061, httpx_3672, requests_6644),
  40 calls / 20 min. Models served by the key: deepseek-flash, deepseek-v4-pro.
- Both teachers run cleanly: no harness or tool-call errors, a patch on every task. flash: 13-29 LLM calls,
  40-140 s per task; v4-pro: 22-33 calls, 91-258 s. Resolved 0/3 each, but the local gold check resolves only
  rich_3061 (httpx/requests gold fail on Mac deps), so only rich_3061 counts: flash, v4-pro and E4B all fail it.
- Cost: flash ~$0.01/task, v4-pro ~$0.04/task (balance 4.97 -> 4.85 for 3 pro tasks). Spend so far ~$0.15.
- Fixes: local venv litellm 1.106.4 -> 1.83.14 (1.106 imports mcp>=2 types, google-adk pins mcp<2; Kaggle uses
  its own image); script reads DEEP_SEEK_API_KEY, takes SUBMISSION_DIR, BSD-safe mktemp for parallel runs.
- Next for the pilot: scorer-like sandboxes (scorer_env, Linux) so resolved counts mean something; training-pool
  tasks only (never dev/eval).

## 2026-10-30 — E002-edit-protocol: eval 10/87, dev 6/31 (NOISE); edit errors 49% -> 32%; kept

- Run: kernel ozdogant/e002-edit-protocol (git a3fbba9, bundle a4e95e7b…), 4xL4, seed 0, concurrency 1, 4.2 h.
- Variable: Editing Protocol section in system.md (one variable vs E001).
- Eval 10/87 vs E001 9/87 (discordant 2 vs 3); dev 6/31 vs 5/31 (1 vs 2). Referee-style verdict: NOISE.
- Mechanism (dev): edit errors 27/84 (32%) vs 52/107 (49%); "occurs N times" 0 vs 20; identical retries 3 vs 14.
  Eval edit errors 98/235 (42%; E001 not counted). Costs: median eval calls 14 vs 9; dev overflows 4 vs 1;
  1 dev and 2 eval tool calls dropped (a 7k-char edit_file call written inside the thought; E001: 0).
- Budget: 120-task agent time median 4.02 h (E001 3.70 h), SAFE.
- Decision: keep; parent of the next screens (greedy forward). E004/E005 re-parented onto E002 before running;
  E008-edit-anchors and E009-reproduce-first built from the E002 dev analysis (tuning-campaign.md log).
- E003-no-analyzer: dev 4/31, overflows 5; cancelled mid-eval for quota; dropped for now.

## 2026-10-29 — E001-stock-e4b baseline run 2: eval 9/87, dev 5/31

- Run: kernel ozdogant/e001-stock-e4b-baseline v2 (git 8b85b32), 4xL4, stock E001 bundle, seed 0, 4.05 h session.
- Eval 9/87 (10.3%), dev 5/31 (16.1%). Endings on eval: 79 submitted, 6 context overflow, 2 call cap.
- No dropped tool calls (0 thoughts with call markup across 1975 thoughts); 0 failed submits.
- Budget (eval, agent + setup + verify): 5.18 h median, p99 5.64 h for 120 tasks: SAFE, ~6 h unused.
- Decision: parent for all E4B A/B runs. Candidates surfaced: max_output_tokens 16384 -> smaller (7 overflows),
  larger time/call budget (6 h headroom). One variable each.

## 2026-10-29 — E001-stock-e4b baseline run 1: serving PASS, dev/eval invalid (sandbox git bug)

- Serving check PASS: rank-16 LoRA on text-model attention + MLP (regex targets) loads in vLLM 0.19.1 with the
  scorer's flags; 5/5 greedy diffs; 24k-token prompt OK; 90 vs 116 tok/s decode (adapter vs base).
- Dev 0/31, eval 0/87 are void: submit_patch failed in every task because our sandbox kept the snapshot's file
  owner and git refused the repo. Fixed in tools/scorer_env.py; fail-fast guard in tools/agent_eval.py.
- Kept findings: no dropped tool calls on dev; max_output_tokens 16384 caps input at 16k (14/118 tasks hit it).
- Decision: rerun steps 2–3 after the fix (needs a scorer-env pack rebuild for the sha check).
  Results: eval/results/E001-stock-e4b-run1-invalid/.

## 2026-10-27 — setup, E001-stock-e4b, calibration plumbing

- E001-stock-e4b (probe, not an experiment with a parent): official sample_submission, model -> E4B (root and
  sub-agent), 31B sample adapters removed, eval_config 4 min / 40 calls; nothing else. Bundle sha256
  ea6450c6b265…; our validator GO, official validate_directory + compile_submission OK
  (tools/official_check.py); Kaggle notebook ozdogant/e001-stock-e4b-submission v1 rebuilt the identical zip.
  Worst case 9.0 h (validator projection). Public score: pending submission.
- Calibration plumbing (tools/calibrate.py, official Evaluator, Phase 2 unchanged), Mac smoke on 3 tasks,
  subprocess sandbox: gold 1/3 (rich_3061), empty 0/3. requests_6592 gold fails with 185 errors (missing
  `httpbin` fixture), httpx_3672 imports the host's httpx. Mac numbers are plumbing checks only.
  Results: eval/calibration/mac-smoke/{gold4,empty}.
- Full gold/empty calibration on 129 dev tasks pushed to Kaggle CPU: ozdogant/gemma4-gold-empty-calibration v1.
- Tokenizers E4B vs 31B identical; chat templates differ (31B adds an empty thought block when thinking is off).
- Small-model LB (as of 2026-10-25 23:58 UTC): top 0.10.
- Decision: freeze holdout from the Kaggle calibration; shadow set needs converted tasks (docs/task-format.md).
- E001-stock-e4b submitted 15:09 UTC (Kaggle ref 57705122, CLI from notebook v1 output). Score pending.
- Calibration v1 (ozdogant/gemma4-gold-empty-calibration v1, eval/calibration/kaggle-v1): gold 75/129, empty 3/129,
  valid 72. Gold failures: fastapi 34 only on missing test modules `inline_snapshot` / `dirty_equals` (marked
  pending), 2 other fastapi; requests 12 (8 missing pytest-httpbin, 4 host `requests` shadowing the src layout); httpx 1
  (host httpx); rich 5 (Pygments 2.20 colour output, 1 required node). Verification time: median 12 s, max 79 s.
  The subprocess sandbox never installs the workspace (skipped by design, container_setup.py:512); flat-layout
  repos (fastapi, rich) still import from cwd, src-layout ones don't.
- Splits frozen (tools/freeze_splits.py, seed 2026-10-27, stratified repo × single/multi-file): holdout 38
  (rich 15, fastapi 23 of which 14 pending), train 68, invalid 23. Holdout has no requests/httpx tasks.
- Calibration v2 pushed: same notebook plus pinned inline-snapshot 0.36.1, dirty-equals 0.11, executing 2.3.0
  (--no-deps, internet on). Pending tasks that still fail gold in v2 move to invalid.txt.
- Calibration v2 (kernel v2, eval/calibration/kaggle-v2): gold 105/129, empty 3/129. Of the 34 pending fastapi
  tasks, 31 now valid; fastapi_14186 (required node fails), fastapi_14356 (validation-error shape) and
  fastapi_15745 (3 router tests) still fail gold. rich_3782 passed gold in v1 and fails in v2 (rich detects IPython;
  environment-sensitive). All 4 moved to invalid.txt, no re-draw. Final: holdout 36 (fastapi 21, rich 15),
  train 66, invalid 27. Eval notebooks use the v2 environment (TEST_DEPS installed).
- Gold-failure analysis (eval/calibration/ANALYSIS.md): of 24 v2 gold failures, 5 are judge/test design
  (async tests under -p no:anyio, version-skipped required tests), 4 Pygments too new (rich_3064 passes on 2.15.1,
  fails on 2.21.0, Mac check), 7 Kaggle-sandbox only (src layout not installed, host extras), 8 missing
  pytest-httpbin. invalid.txt now carries a class column.
- Replaced the per-task overlays (sandbox_fixes, removed) with scorer-like sandboxes, tools/scorer_env.py (decisions.md):
  Python 3.13 base with the Dockerfile's packages; per-task venvs linked to it, set up by swegemma's own Docker path
  with the competition wheels. Two emulation bugs fixed before the run: missing deps of shipped wheels (EXTRA_WHEELS:
  h11, typing-inspection, annotated-doc, blinker, greenlet) and the dev repos' own packages from wheels/ (and rich
  via typer in the image layer) shadowing the workspace. Mac smoke (scratch-only): rich_3061, httpx_3672 valid.
- Calibration v4 (kernel v4, eval/calibration/kaggle-v4, scorer_env 75ffc8dd, sandbox Python 3.13.13, swegemma
  0.2.11): canaries passed; gold 55/129, empty 1/129, valid 54 (run 2: 102). All 75 invalid are scorer-would-fail
  (invalid.txt classes S1-S7): 35 test-only modules not shipped, 21 starlette 1.6.0 `on_startup`, 8 pytest-httpbin,
  7 Pygments 2.21.0, 2 async, 1 Python skip, 1 empty resolves. No emulation bugs found, so no re-run.
- Splits re-frozen (no experiment had used the old ones): holdout 26, shadow 13, dev 15 (canaries in dev), 2:1:1 of
  the 52 non-canary valid tasks; mostly rich (38/54). Too small for small effects: converted tasks needed.
- Package rule changed (user): the scorer never runs dev tasks, so "scorer would fail too" exclusions were wrong.
  scorer_env now gives each task its repo's declared deps + test requirements from PyPI as of the task date
  (RECIPES per repo, cached per repo-month), replacing the public wheels' keep-newest injection; own package removed.
- v5 (cutoff = 1st of month): gold 117, empty 2, valid 115. Two rule bugs: month-start cutoff missed httpbin 0.10.2
  (2024-02-20) for three 2024-02-22/23 requests tasks; cffi 1.16.0 compiled from source on 3.13 and failed to load.
- v6 (cutoff = month's latest task date; source-built compiled packages exempted; scorer_env 7f9b2bd4): canaries
  passed, gold 120/129, empty 2/129, valid 118 (v4: 54, v2: 102). Invalid 11: rich_3486 (Python < 3.11), 3 async
  fastapi, 2 empty-resolves, fastapi_14186 (Pydantic v1 only), requests_6592 (httpbin vs Werkzeug 3 as of 2023-12),
  requests_6757 (expired test certificate), rich_3130 (Pygments 2.16.1), rich_3472 (Python 3.13 repr).
- Splits re-frozen from v6 (nothing had used v4's): holdout 58 (fastapi 31, rich 22, requests 5), shadow 29,
  dev 31 incl. canaries. Nothing goes to training.
- Sets simplified (user): eval = former holdout + shadow (87; scores only, never inspect individual tasks), dev = 31
  (debugging, pilots, canaries). The daily Kaggle submission confirms changes that win on eval. tools/freeze_splits.py
  is now two-way and reproduces the same 87/31 from calibration v6. Trace reading and failure labelling: dev only.
- User confirmed: the 0.03 probe (57672077) used the 31B; rules 2.6 (read by the user) allow open-source models
  for distillation.

## 2026-10-31 — screen-1101 (E010 grep-localize, E011 worked example vs E004)

Kernel ozdogant/screen-1101, concurrency 4, --time-scale 1.6, seed 0; results eval/results/<arm>/screen-1101/.
Control E004: dev 3/31, eval 13/87. E010: dev 5, eval 12 (discordant 4 vs 5, NOISE); search_similar_code 35 -> 14,
gold file touched unchanged; hold. E011: dev 5, eval 11 (0 vs 2, NOISE); edit errors 46% -> 32%, overflows 3 -> 0;
stop rule met, dropped. E004 stays the parent. Next: E012-test-verdict (pre-submit test reading rule).
Pool validity (CPU): v2 11/49 (old tasks fail on 3.13), v3 21/50 (2022+, newest-versions fallback), v4 15/50
(SWE-rebench V2 clean, PR statements); v5 (build backends) running. Pool quality plan: training/PLAN.md 6b.

## 2026-10-31 E002 public score

E002-edit-protocol (sha a4e95e7bc862, ref 57811776) scored 0.03 public, equal to E001-stock-e4b (0.03, ref
57705122). Local eval was 10/87 (11.5%) for E002. At ~60 public tasks, 0.03 is about 2 tasks, so one submission
cannot separate the two, and local eval runs well above the public score (private repos are harder, or our
scorer-like env differs). Decision: no change to the screening plan; keep public scores as coarse confirmation only.

## 2026-10-31 screen-1101b: E012-test-verdict dropped; pool validity v7

- screen-1101b (kernel ozdogant/screen-1101b v2; v1 failed the scorer-env-pack sha assert after the pool edits to
  tools/scorer_env.py; kaggle/ab-run/build.py now embeds the pack's dd1d160 version). Control E004: dev 4/31, eval
  16/87. E012: dev 3/31, eval 15/87, discordant 4 vs 5, NOISE. Dev: no pytest after the last edit 12 -> 4, red last
  pytest at submit 8 -> 13. Stop rule met: drop. E004 stays the parent. Results eval/results/<arm>/screen-1101b/.
- Pool validity v7 (kernel ozdogant/pool-validity v7, 50 tasks from data/pool/candidates.jsonl): VALID 25/50 (V1
  15/26, V2 10/24); estimate ~1,580 valid of 3,155 candidates (training/PLAN.md 6c).
- E002 public 0.03 (ref 57811776), equal to E001.
- Decision: prompt-only screening is at its resolution limit; next work is the teacher pilot on the pool (needs the
  user's OK for spend) and the 3-seed concurrency-1 confirmation of E004 after the quota reset.

## 2026-10-31 deterministic skills: infrastructure and model-free checks

- Skills now run at concurrency > 1: ADK runs a skill as `cd <workspace> && python3 <wrapper>` in the task's sandbox,
  so agent/skills/*/scripts find the repo through $PWD (no /workspace link); tools/agent_eval.py allows such bundles.
- run-tests v2: auto targets (test_<module>.py, then files using the edited function/class names, then importers),
  every failure rerun on the original code from a saved diff (restored and verified; healed on the next call if
  interrupted), 50 s budget. Verdicts: PASS, FIX (error raised inside an edited file), CHECK (a passing test now sees
  different behaviour), WRONG TARGET / NO TARGETS, UNKNOWN. check-patch: import check of edited modules.
- tools/skill_check.py, kernel ozdogant/skill-check v6 (CPU, 31 dev tasks, concurrency 4, no model): gold patch ->
  run-tests PASS 23 / CHECK 5 / FIX 0, check-patch OK 31/31; gold + injected raise -> FIX 14 / CHECK 4 / PASS 7 /
  NO TARGETS 2; edit intact 58/58; max 30 s. localize: gold file in top 5 for 19/31 (title only).
- E013-run-tests-skill and E014-check-patch-skill (parent E004) built and validated. Notebooks screen-skills-dev
  (E013 + E014, dev only, ~1.2 h session) and screen-skills (control + both, dev + eval, ~5 h) built, not pushed:
  GPU quota is the constraint.

## 2026-10-31 skills v3 (model-free, dev only)

- Pushed screen-skills-dev (E013 + E014, dev, concurrency 4) at 21:08 UTC with skills v2 (61baff9).
- run-tests target selection measured statically on the 31 dev tasks (public repos cloned at base, gold patch
  applied, no repo code run): auto targets include the grader's test file 18/25 (v2) -> 21/25 (v3). Causes fixed:
  hunk headers picked names from docstring examples (fastapi `class Item`), common names (`FastAPI`) outweighed rare
  ones, generic module names and plurals (`applications` vs test_application, `dependencies` vs test_dependency_*).
  v3 takes edited names from the AST, weights file-name keys and name uses by rarity (IDF), and adds callers one hop
  away at low weight.
- run-tests v3 also: line trace of the changed lines during the test run (sys.monitoring, settrace fallback; the
  note `NOT RUN` before a PASS tells the agent the tests never executed its change); SyntaxError raised in an edited
  file -> FIX (was CHECK); no PASS when no test could run (requests_6644: the file fails to collect on both
  versions); `--continue-on-collection-errors`; a timeout with several targets reruns the top one alone.
- check-patch v3: undefined names on changed lines and truncation. False alarms on 897 source files from 600 human
  commits of the dev repos: undefined name 3 (real), truncation 1 (setup.py cleanup).
- skill-check v9 (kernel ozdogant/skill-check): gold run-tests PASS 24 / CHECK 6 / WRONG TARGET 1 / FIX 0 /
  UNKNOWN 0 (v6: PASS 23 / CHECK 5 / UNKNOWN 1 / NO TARGETS 2); gold check-patch OK 31/31; mutants FIX 17 / CHECK 3 /
  PASS 6 / WRONG TARGET 1 (v6: FIX 14, NO TARGETS 2); edit intact 58/58; max 29 s.
- localize: gold file in top 5 for 20/31 with the full statement (13/31 top 1); misses are mostly thin statements.
  Rare-def-name matching gave no gain and was reverted.
- Decision: E013/E014 bundles carry v3 for screen-skills and the teacher pilot; the dev screen tells whether E4B
  follows the verdicts (mechanism), v2 vs v3 differences are in target choice and the extra notes.

## 2026-10-31 screen-skills-dev: E013 4/31, E014 4/31 (dev only; mechanism pass)

- Kernel ozdogant/screen-skills-dev v1 (skills v2, 61baff9), 4xL4, concurrency 4, 23 min per arm. dev: E013 4/31,
  E014 4/31; E004 in screen-1101b 4/31. Resolution can't separate them on 31 tasks; eval needed (screen-skills).
- Mechanism (tools/skill_usage.py): E4B calls the skills and obeys hard verdicts. E013: run-tests on 27/31 tasks, 0
  call errors, FIX -> edit 5/5, no submit after FIX, direct pytest 22 -> 5. E014: check-patch on 23/31, FIX -> edit
  6/6 (empty diff 3, syntax 2, debug print 1). Soft verdicts are the weak point: CHECK 19 -> edit 14, submit 5, and
  loops (4-5 CHECK in a row on 2 tasks). PASS -> submit 14, 2 resolved: regression tests don't show the issue is fixed.
- v2 defects found in the traces and fixed (v3.1, skill-check v10 OK): 6/19 CHECK were syntax errors in the edit (now
  FIX); 13/19 CHECK outputs hid the error line (now repo frames only, head + tail); fixed /tmp state path could lose an
  edit at concurrency > 1 (now per repo path); run-tests now stamps the diff it judged and check-patch flags a submit
  after a later edit or on a FIX (handoff 17/17 on injected bugs).
- Context overflows: E014 5, E013 1, E004 1 (main agent; 16,384 output tokens reserved). E014 ran raw pytest 29 times.
- Next: screen-skills (E004 + E013 + E014 with v3.1, dev + eval, ~5 h session, ~10 quota hours) when quota allows.

## 2026-10-31 harness ceiling: DeepSeek v4-pro resolves 17/31 dev in the E013 harness (E4B 4/31)

- Kernel ozdogant/teacher-ceiling v2 (CPU, scorer-like sandboxes, concurrency 4), bundle E013-run-tests-skill unchanged
  except that its model alias is served by deepseek-v4-pro (tools/agent_eval.py --teacher-base); 40-call cap as E4B,
  wall-clock cap x5 for API latency. Diagnostic only, not training data (dev tasks never train).
- dev 17/31 (55%) vs E4B 4/31 in the same harness (screen-skills-dev): teacher-only wins 13, E4B-only 0. Every solved
  task stayed under 24k prompt tokens (E4B's window is 32k), used <= 40 calls, and 16/17 finished within 4 min.
- The teacher used run-tests on 19 tasks (PASS 19, CHECK 1, 7 NOT RUN notes), 0 skill errors, direct pytest 10.
- Tokens: 10.0M prompt (largely cached by DeepSeek), 0.34M completion; cost estimate ~$1-3 (check the balance).
- Decision: the harness (tools, skills, budget, context) is not the cap; E4B's ability is. Prompt and skill tuning
  stops being the main lever; the teacher pilot on pool tasks goes ahead with the E013 harness. The local-vs-public
  gap (11.5% vs 0.03) is still unexplained and stays on the list.
- Key handling: Kaggle secrets fail for CLI-pushed runs, so the key was embedded in the private kernel at push time
  from .env (never printed); agent_eval removes it from the environment before any sandbox starts; outputs checked,
  no key in them. Rotate the key after the teacher runs.

## 2026-11-01 teacher ceiling variants: no gain from 80 calls or from dropping the "under 8-10 turns" line

- Kernels ozdogant/teacher-ceiling-calls80 (max_tool_calls 40 -> 80, max_turns 50 -> 100, wall x8) and
  ozdogant/teacher-ceiling-noturns (system.md line 4 without "in the minimum number of tool calls (under 8-10 turns)"),
  each otherwise the E013 bundle served by deepseek-v4-pro on the 31 dev tasks. Both runs were cut off by the
  DeepSeek balance (402 Insufficient Balance); comparison on tasks that finished cleanly, paired with the 17/31 run.
- calls80: 17 clean tasks, baseline 9 vs variant 8 (wins 1, losses 2); median 20 calls, so the cap rarely binds when
  the model is free to go on. noturns: 22 clean tasks, baseline 11 vs variant 8 (wins 0, losses 3, one of them a rate
  limit). rich_4070 and rich_4075 flipped to unresolved in both variants: teacher run-to-run noise is a few tasks on 31.
- Decision: no evidence that the call cap or the turn-count line limits the teacher; keep the E013 harness for the
  pilot. Spend: the key's balance (~$4.85 on Oct 31) is used up by the three teacher runs (~$1.5 per 31-task run,
  ~$0.05 per task); the pilot needs a top-up.

## 2026-11-15 screen-skills: E013 eval 14/87, E014 eval 16/87, E004 control 10/87 (NOISE vs E004's other runs)

- Kernel ozdogant/screen-skills (pushed 11:15 UTC, done ~15:58; concurrency 4, seed 0, time scale as in screen-1031;
  skills v3.1; ~10 quota hours). Results eval/results/<arm>/screen-skills/{dev,eval}-s0.
- Eval (87): E004 10, E013 14, E014 16. Dev (31): 3, 3, 4. tools/paired_stats.py on eval:
  E013 vs E004 discordant 3/7, NOISE (p 0.34); E014 vs E004 2/8 (80%), REAL by the rule (p 0.11); E014 vs E013 5/7, NOISE.
- The REAL is against E004's lowest eval run of four (screen-1031 13, screen-1101 13, screen-1101b 16, this 10). E014
  against the other three: 5/8, 4/7, 4/4, all NOISE. Not a proven gain; E014 never loses on discordant pairs (+0 to +6).
- Mechanism (dev, tools/skill_usage.py): run-tests in 27/31 tasks, FIX -> edit 17/18, PASS -> submit 19/19;
  check-patch before 30/30 submits, 6 submits despite FIX. Skills work as designed; resolves barely move, as the
  ceiling test predicted (the cap is E4B's ability).
- ended_by sandbox_error (eval 4/3/5, dev 4/2/1) is ContextWindowExceededError every time (16,384 output tokens reserved,
  prompt > 16,384). E005 (8k output) removed these in screen-1031 but scored 10 vs 13 (hold), so no change here.
- Decision: E014 is the provisional prompt-only finalist 1 (best point estimate, never behind its parent); confirming
  it needs two more eval seeds of E014 and E004 together (~10 quota hours) or the public score. Prompt tuning stays
  closed; the training lane (teacher pilot, LoRA) is the lever.

## 2026-11-15 teacher pilot dry runs (training pool, no API key)

- Kernel ozdogant/teacher-pilot, CPU, 200 pool tasks (one per repo, 2022+, seed 3; no dev/eval repo).
  v1 crashed after 1.8 h of deps builds: one repo's requirements file includes a missing `-r requirements.txt`. Fixed in
  scorer_env (skip a missing include; unparseable requirements -> failed env, not a crash) and per-repo error capture in
  the parallel builds (d4ec50a).
- v2 (done 18:35 UTC): converted 200/200; deps envs 9,071 s with 4 workers (46 failed, 59 on the newest-versions
  fallback); gold/empty 36 min; VALID 79/200 (gold 79, empty 0); by year 2022 11/43, 2023 22/57, 2024 28/70,
  2025 18/30. Teacher step skipped as designed (no key). ~3.3 h before the teacher; the teacher on 79 tasks adds ~2 h
  (estimate), ~$4 at ~$0.05/task.
- Found before spending: ATIF traces omit ADK compaction summaries and ranges (dev trace fastapi_13713: 3 compactions,
  0 entries), so the teacher's real context per call was unrecoverable. agent_eval --log-requests now records every
  LLM request/response per task (no api_key/api_base; a line containing the key is refused); training/sft/convert.py
  turns those logs into E4B SFT rows (format-tested on a synthetic log from one dev trace: 4 examples for 3
  compactions, 39k tokens, 8% trained; no row written, dev refused).
- Next: push the real pilot with the key when credits arrive (same 200 tasks; ~$4, under the $20 line).

## 2026-11-16 E014 public 0.10; LoRA routing verified; trainer CPU check passed

- E014-check-patch-skill probe (ref 58400105, sha 8ac71358b2b1): public 0.10, up from 0.03 for E001 (57705122) and
  E002 (57811776). One submission each, on ~60 public tasks (about 6 vs 2 solved), so a single sample, not a
  verdict. It is the small-model leaderboard's second tier: best 0.12 (2 teams), 26 teams >= 0.10 (data Nov 14).
  Local eval 16/87 (18%) vs public 10%: the gap seen with E001/E002 (11-18% local vs 3%) mostly closed.
- LoRA routing (CPU compile of the E014 bundle with dummy adapters, wheelhouse v31): root -> openai/main_lora,
  analyzer -> openai/tool_lora, vLLM gets --enable-lora --lora-modules. With serving-run1 (Oct 29: vLLM applies a
  rank-16 adapter, 5/5 greedy diffs), routing is not why forum 759514's LoRA probes scored identically (unofficial).
- training/sft/train_lora.py (no peft): Kaggle CPU check (ozdogant/trainer-cpu-check v1):
  - QAT checkpoint decompressed to bf16 in 92 s; one q_proj vs a manual int4 unpack (symmetric, group 32): max abs
    diff 4.9e-4, rel 1.4e-3 (bf16 rounding). Chunked-head logits vs the model's: max diff 0.12 at softcap 30
    (the model's bf16 softcap rounding).
  - 258 LoRA modules, 34.9M params; adapter keys and shapes equal the Oct 29 probe adapter's (516/516).
  - convert.py render == transformers 5.13.1 apply_chat_template, 6/6 cases, text and ids.
  - One 256-token step on CPU took 2.7 h (CPU only; no quota). Decompressed Linears keep a quantization_scheme,
    so compressed-tensors may still wrap their forward: watch speed in the GPU smoke run.
- Next: GPU smoke (kaggle/trainer/smoke, ~1.2 quota h, needs the user's OK): memory and s/step at 4k-32k tokens
  (head_dim 512 global layers may push SDPA to the math kernel), serving gate on the trainer's own adapter,
  wire-format check of what vLLM renders from the scorer's messages.

## 2026-11-16 trainer smoke on 4x L4 (ozdogant/trainer-smoke v1, ~0.7 quota h): PASS; converter fixed to vLLM's render

- train_lora.py, random tokens, 2048 trained tokens per example, balanced device map (GPUs 1-3 hold the layers):
  4k 6.7 s/step (peak 13 GiB), 8k 16.7 s (14), 16k 46 s (15), 24k 88 s (16), 32k 142 s (18 GiB). 32k fits; time
  grows faster than length (likely the head_dim 512 global layers, which flash attention does not support). Estimate:
  ~30 s per average 10-15k-token example, so ~1,000 examples per 8-9 h session (16-18 quota h on L4x4).
- Serving gate on the trainer's own adapter (E014 bundle + adapters/main_lora, scorer LoRA flags): PASS. Startup
  344 s, 5/5 greedy outputs differ, 24k-token tool prompt completes with a tool call, decode 90 vs 116 tok/s
  (adapter 22% slower, as on Oct 29: re-run /budget-check on any adapter bundle).
- Wire format (vLLM /tokenize on OpenAI-format messages vs convert.py): one token off (463 vs 462 with thoughts, 440
  vs 439 without). Cause, reproduced locally with transformers 5.13.1: vLLM passes string content as text parts, and
  the template then puts a space between the system prompt and the tool declarations. convert.normalize now does the
  same (counts 463/440 match; fixture contexts +1 token each, trained tokens unchanged). Thoughts reach the template
  only as `reasoning`, which the scorer sends (adk_submission install_litellm_reasoning_patch mirrors
  reasoning_content into reasoning when include_thoughts is on, as in E014), so training contexts keep prior thoughts.
- Ready for data: kaggle/trainer --mode train (private SFT dataset -> train -> gate), A/B arms with an adapter from
  the trainer kernel (experiments/<id>/adapter-source.json), training/sft/stage_dataset.py.

## 2026-11-16 quality-selected pool: 144/300 valid (ozdogant/teacher-pilot v3, CPU, no key)

- Input: the 300 tasks from training/pool/select.py (one per repo, 2023+, permissive licence, py-only gold, clear
  spec, aligned tests, no thin/leaked/implicit-name statements). Validity: gold twice, empty once, as-of-date deps.
- Outcome: 144 valid; 99 gold fails (exit 1: 43, exit 2: 27, exit 4: 19, timeouts 3), 49 deps environment failed,
  7 slow (gold > 120 s), 1 flaky. The notebook's own column says 146; two of those had a failed environment build
  and are excluded (an agent in a half-built environment hits import errors unrelated to the task).
- The 144 (144 repos): 2023 22, 2024 75, 2025 47; V1 87, V2 57; issue 30, PR 114; gold lines p25/p50/p75 4/9/19;
  gold verification p50 20 s, p90 69 s; 18 above the agent's 60 s command limit (full grading run; the agent runs
  targeted tests), kept.
- Pass rates are flat across year, source, statement kind and difficulty (42-56%), so validity did not skew the mix.
- List: data/pool/select/valid.txt (md5 3411dd07), from training/pool/validity_report.py. The paid run re-validates
  in-notebook before the teacher starts. Estimate ~$7 at the pilot's per-task cost.
- Download note: `kernels output` with a broad --file-pattern lists files one request each and hit a 429 that lasted
  over 30 min; fetch the CSV alone or from the Output tab.

## 2026-11-18 pool batch 2: 102/262 valid; 246 valid tasks in all (181 repos); validity session 11.3 h

- Batch 2 = select.py --exclude batch 1 --per-repo 3 (same filters; 262 tasks, 50 repos new, no overlap).
  ozdogant/pool-validity-b2 (CPU, no key): 102 valid (stricter rule; notebook 105, 3 with a failed env build),
  99 gold fails (exit 1: 46, exit 4: 19, exit 2: 18, timeouts 11), 48 env failed, 13 slow, 0 flaky.
- All valid (batch 1 + 2): 246 tasks, 181 repos (132 with 1, 33 with 2, 16 with 3); 2023 53, 2024 118, 2025 75;
  V1 132, V2 114; issue 55, PR 191.
- Session: 40,613 s (11.3 h of the 12 h limit). Deps builds 30,636 s with 6 workers (45 failed), gold/empty/gold2
  158 min. Consequence: the paid notebook (rebuild envs, re-check three times, then the teacher) cannot fit 246 tasks
  in one session. Next: shard the paid run and replace the three re-check passes with one gold check.
- Fixed on the way: pool-validity cut explicit id lists to one per repo (would have dropped ~100 of batch 2);
  teacher-pilot outputs are now one .tgz per folder (loose logs made `kernels output` rate-limit us for ~16 h; with
  --page-size 200 the single-file fetch works).
- Paid run ready (1a1930d): data/pool/paid1/ids.txt = the 246 valid tasks, split by whole repos into two kernels
  (teacher-pilot-s1/-s2: 123 tasks, 90/91 repos, ~118 deps envs each). Each rebuilds its envs (estimate ~4-5 h,
  half of batch 2's 8.5 h and without its 45 failing builds), re-checks gold once (~30 min), then the teacher runs
  3 canary tasks; the rest run only if each canary task logged >= 3 calls with messages and response, a results row
  and no requests/_unknown.jsonl. HTTP 402 at the reachability check stops before any task. Output is packed even
  when the teacher fails, and the session then ends in error. Tested locally with stubs (good canary, calls without
  a task, too few calls, 402). GPU quota: user reports 20 h left of 30 (Nov 18).
- Paid run pushed 2026-11-18 23:08 UTC (credits confirmed by the user): ozdogant/teacher-pilot-s1 and -s2 v1, both
  RUNNING; teacher deepseek-v4-pro, bundle E014-check-patch-skill (5426d71e0b7c), 123 tasks each. Key embedded in
  the private kernels only; local notebooks rebuilt without it (checked). Expect the teacher to start ~03:30-04:00
  UTC after env builds (estimate) and the 11 h deadline at ~10:08 UTC Nov 19. Rotate the DeepSeek key after.
- 2026-11-19 paid run result (teacher-pilot-s1/-s2 v1, both COMPLETE after ~3 h, not the 11 h deadline): envs 0
  failed; gold re-check 245/246 valid (1 slow); canary PASS in both (1/3 resolved each, 17-46 logged calls per task,
  no _unknown). Main runs ran until DeepSeek returned "Insufficient Balance": 36 tasks hit it (s1 27, s2 9; all
  unresolved or not submitted). Teacher deepseek-v4-pro: 136/245 resolved (55.5%), 5,386 LLM calls. Convert
  (training/sft/convert.py, 4 runs) -> data/sft/paid1.jsonl: 131 tasks used, 360 examples, 4.82 M tokens, 0.50 M
  trained; drops 109 unresolved, 1 not submitted, 2 patch bloat, 2 no gold file, 2 examples over 32k. Next: re-run
  the 36 balance-hit tasks after a top-up (estimate ~$2-3), stage the dataset, train (needs GPU quota OK).
- Re-run pushed 2026-11-19 (user topped up): ozdogant/teacher-pilot-r1 v1, data/pool/paid2/ids.txt = the 39 paid1
  tasks whose agent errors were DeepSeek "Insufficient Balance" (36) or its low-balance concurrency limit (3); all
  were unresolved or not submitted, so none is in paid1.jsonl. Same bundle, teacher, gold re-check and canary.
  Key embedded in the private kernel only; local notebook rebuilt without it (checked).
- 2026-11-19 quality check of paid1.jsonl (131 tasks, 2,935 teacher calls; scratchpad qc.py/qc2.py/qc3.py, read-only).
  Good: 122/131 patches touch exactly the gold files (size ratio to gold p50 1.0); all 131 submit; check-patch after
  the last edit 123/131, a test or python run after it 119/131; no full-suite pytest, pip install, write_file
  overwrite, repeated identical call, CJK text or unparsable tool args; 109 repos, max 3 per repo, top 10 tasks hold
  21% of trained tokens. Loss masks: labels equal input_ids on 2,710 trained spans, each starting at a thought, tool
  call or final answer and ending at <|tool_response> or <turn|>; no tool output inside a trained span.
  Issues: (1) search_similar_code errors on every training repo (143/143 calls, 96 tasks; no embeddings index for
  pool repos): masked, but the context shows it failing and the teacher falls back to grep, while it works in the
  scorer. (2) 53/247 edits (21%) had no view of the file since its last read, against the bundle's re-read rule
  (teacher edit errors 4%). (3) Thinking is terse: 26% of turns empty, p50 18 tokens. (4) Median 20 calls per task,
  p90 37 (E4B cap 40 calls, 4 min): budget-check the adapter. (5) 72 masked run_command calls are failing
  repro/test runs, some deliberate. (6) 34/131 statements name a gold file; none contain a diff.
- 2026-11-19 issue analysis for paid1 (scratchpad qc4.py; E4B evidence from all dev-split traces in eval/results,
  1,537 edit_file calls): E4B edit failures 28% right after a read_file of the file, 39% from an older view, 49%
  right after an edit of it (includes retries); old_string <= 5 lines 29% vs > 5 lines 41%. Teacher edits: stale
  (no view since the last read of another file) 52/247 = 21% vs E4B's own 12% (45 copyable from an earlier output in
  context, 7 not); old_string > 5 lines 30% vs E4B's own 38%; 8/131 submits without check-patch after the last edit.
  Teacher thinking sits at decisions (reasoning tokens p50/p90: edit 52/725, run_command 33/441, read_file 11/162,
  final answer 0/19). Output tokens per call: teacher p50 117 vs E4B (E014 dev) 393; per task 3.9k vs 6.5k. Time
  per call estimate for a teacher-like adapter ~4.8 s (E014 6.9 s at 393 tokens; adapter decode 90 tok/s): p50 20
  calls ~1.6 min, p90 37 calls ~3.0 min vs the 4 min cap; with E4B's own verbosity p90 ~4.9 min. Masked failing
  run_command calls (72): 30 bug-reproducing tracebacks, 9 failing tests, 10 grep no match, ~13 real mistakes (path,
  import, own script), 10 mixed. Statement kind: teacher resolves PR 107/190, issue 29/55; calls p50 19 vs 22.
  E010 (grep-localize) earlier cut search_similar_code use 35 -> 14 with no score change.
- 2026-11-19 data fixes from the issue analysis (user: "do the best solution for all these problems"):
  convert.py rule_breaks masks (context, no loss) an edit_file of a file not viewed since other files were read
  (stale_edit) and a submit_patch without a check-patch OK since the last edit (submit_unchecked). paid1 ->
  data/sft/paid1-rules.jsonl: masked_stale_edit 51, masked_submit_unchecked 8; trained spans 2,710 -> 2,651, trained
  tokens 499,596 -> 469,062 (-6%); 131 tasks, 360 examples; mask integrity re-checked (labels equal input_ids on
  trained spans, no tool output inside one); spot checks of 3 stale edits and 2 unchecked submits correct. Kept
  unchanged, by decision: search_similar_code calls (already masked), terse thinking, failing-command masks, PR
  statements. Timing gate after training added to docs/context/plan.md. paid1.jsonl kept for comparison.
- 2026-11-19 re-run result (ozdogant/teacher-pilot-r1 v1, COMPLETE ~1 h): 39/39 valid (envs 0 failed, gold 39/39);
  canary PASS (0/3 resolved, logs OK); main 23/36 resolved; no balance errors, no _unknown. Teacher over the 245
  unique tasks (the 39 counted from r1 only): 158 resolved (64%) = 135 from paid1 + 23 from r1; 4 of them dropped by
  the weak-fix filters.
  Convert (6 runs, rule masks on) -> data/sft/paid1r.jsonl: 154 tasks in 127 repos (max 3 per repo), 415 examples,
  5.55 M tokens, 536,131 trained; masked stale_edit 63, submit_unchecked 9, tool_error 260; no task from two runs;
  one teacher (deepseek-v4-pro), one bundle sha. This is the training set unless the user decides otherwise.
- 2026-11-19 training pushed (user OK): dataset ozdogant/e4b-sft-paid1r (private; paid1r.jsonl, 154 tasks, 415
  examples) -> kernel ozdogant/trainer-paid1r v1 (4x L4): LoRA r16 alpha16, lr 1e-4 cosine, 1 epoch, grad-accum 8
  (52 optimizer steps), short-first order, no new step after 5 h, then the serving gate. Estimate from smoke s/step
  over the real lengths: ~4.1 h training, ~5-5.5 h session, ~10-11 quota h (user had 20 h). 1 epoch, not 2, leaves
  quota for the paired eval this week. Builder fix first: data glob limited to the SFT dataset (any other attached
  *.jsonl would have been read as rows).
- 2026-11-19 training result (ozdogant/trainer-paid1r v1, COMPLETE 15:23 CET; session 4.40 h, ~8.8 quota h,
  estimate from the log span): 52/52 steps, 1 epoch, no deadline stop, no non-finite loss; train 4.21 h (s/step
  69 -> 434 with short-first order); peak 15.1 GiB on one L4. Loss (token-weighted per quarter of steps) 1.133,
  1.156, 1.170, 1.193; mean grad norm 0.45, 0.30, 0.25, 0.22. One epoch means every batch is unseen, but the order
  puts longer examples later, so this curve says nothing about learning either way; no held-out split (next run:
  hold out ~5% of tasks for an eval loss). Adapter: 258 modules, 34.9 M params, 69.8 MB, sha256 e50b18d7b797...
  Serving gate PASS (vLLM, exact QAT checkpoint): adapter listed, greedy output differs on 5/5 prompts, 24,020-token
  prompt OK for both; there the base called read_file and the adapter answered in text (57 tokens; the prompt
  allows either, one sample; watch the tool-call rate on dev). Decode 89.8 tok/s adapter vs 116.1 base (-23%, as in
  the smoke). Next: adapter experiment (parent E014, one variable: this adapter), dev timing check and
  /budget-check, then the paired eval.
- 2026-11-19 E015-sft-paid1r created (parent E014; one variable: `adapter: main_lora` on the main agent, adapter
  from trainer-paid1r v1, sha256 e50b18d7b797). Dev timing run pushed (user OK): kernel ozdogant/e015-dev v1 at
  14:30 UTC, dev only, concurrency 1 (scorer timings), seed 0, no new task after 1.5 h (session <= ~1.6 h, <= ~3.2
  quota h). Stop rule before eval: /budget-check not SAFE at 4 min, calls per task below half of E014 dev, or more
  no-patch endings than E014 dev.
- 2026-11-19 e015-dev v1 ERROR after 24 min (~0.8 quota h): the notebook's guard stopped it (none of the first 8
  tasks produced a patch). Harness bug, not the scorer: at concurrency 1 the /workspace symlink (scorer_env since
  dd1d160) makes swegemma's read_file resolve to /tmp/swegemma_sandbox_<id>/workspace/<f>, which copy_from maps into
  the sandbox's tmp dir, so 48/48 read_file calls failed ("Source path ... not found in sandbox") while find showed
  the file. No concurrency-1 task run since dd1d160 (screens and teacher runs used 2-6, link off), so earlier data
  and training rows are unaffected. Fix: agent_eval disables the link at every concurrency (skills find the repo
  via $PWD; the blind-skill check now runs at every concurrency). Separately, the adapter looped on those errors
  and on good results (the same `find` 39 times after it returned the path; one trace paged read_file over a
  missing file 40 times). A loop on a broken tool is not a verdict on the adapter; v2 shows whether it persists.
- 2026-11-19 e015-dev v2 ERROR after 24 min (~0.8 quota h; dev runs total ~1.6): the read fix works (read_file
  ok again), but the guard stopped it again: 0/8 patches; endings ContextWindowExceeded 4, turn cap 3. The adapter
  loops. Over v1 + v2 traces (dev): exact repeat of the previous call 36% of calls (E014 base dev 1%, teacher
  training tasks 0/3,462); agent steps with no text 32% (E014 0%, teacher turns with no reasoning and no text 22%).
  Repeats in empty steps 53%, in steps with a thought 23% (v1 copied its previous thought verbatim after the tool
  result had changed). Examples: the same out-of-range read_file 48 times after "start_line (700) cannot be greater
  than end_line (100)"; routing.py paged in 150-line reads to 4,600 lines until the context overflowed; 22 identical
  edits to a test file. Training rows checked: no repeated model turns (0/415), trained span already in context
  4/3,041, its tool call 10/3,041; layout matches the serving render. So the copying is not in the data.
  Not yet checked: whether the training forward (transformers 5.13.1, no KV cache, E4B's shared-KV layers) equals
  vLLM's forward, and whether vLLM applies the adapter as trained (the serving gate only checks that outputs differ).
  Decision: E015 (adapter v1) dropped before eval. Next: train/serve parity check before any retrain.

## 2026-11-19 Why adapter v1 loops: it learned the teacher's silent reads (investigation, no GPU)

- Ruled out, with evidence:
  - Harness: fixed (/workspace link); v2 reads work.
  - Training rows: no duplicated turns (0/415); trained call already in context 10/3,041; teacher exact repeats 0/3,462.
  - Prompt format at serving = training: argument order (template dictsort; base E4B already generates sorted
    keys: 182 `end_line filepath start_line` reads in E014), thoughts in history (LiteLLM 1.83.14 keeps `reasoning`
    in the body sent to vLLM, captured offline), no new turn after a tool response (template), `<|think|>` on
    (adk_submission sends chat_template_kwargs.enable_thinking + thinking_token_budget 4096).
  - Training forward (transformers 5.13.1 source from PyPI, sha256 53f0ea8a...): KV sharing via shared_kv_states,
    sliding-window masks for local layers (SDPA skip only below the window), PLE from input_ids; text-only input
    takes create_masks_for_generate.
  - Gross adapter misapplication: vLLM gate log ignores only vision/audio tower modules (136 lines), loads
    main_lora without warnings; adapter 516 bf16 tensors, 258 modules, ||BA|| 0.04-0.24, no anomalies. (vLLM's
    GitHub v0.19.1 gemma4_mm.py lacks SupportsLoRA, unlike the deployed build, so source reading there is not
    authoritative; numerical parity HF vs vLLM is still unmeasured.)
- Cause (best supported): the teacher's style. DeepSeek V4 Pro reports 0 reasoning tokens on 716/3,266 turns (22%),
  concentrated on reads (483/1,249 = 39%; run_command 8%, final 0%); median reasoning on the rest 33.5 tokens.
  E4B base thinks on every call (median thought 695 chars). The served adapter copies the teacher's pattern by
  tool: no thought on 88/174 reads (51%) and 1/85 commands, median thought 41 chars. Without its own reasoning E4B
  continues surface patterns (paging, the previous call) instead of reading results: 36% exact repeats. Low
  temperature (0.2) amplifies the majority choice. The Nov 19 issue analysis flagged terse thinking (26% empty,
  p50 18 tokens) and kept it; that call was wrong for a 4B student.
- Not excluded: a subtle HF-vs-vLLM numeric difference on top. Measure it inside the next training run (vLLM
  prompt_logprobs vs HF loss on a few rows, base and adapter), no separate session.
- 2026-11-19 adapter v2 prepared (option 1, user OK; not pushed, needs quota): convert.py --loss-on actions masks
  the thought channel and the think-or-act choice (loss starts after <channel|>, or after the leading <|tool_call>
  of a turn without a thought; thought-less final answers masked whole). Same runs -> data/sft/paid1r-actions.jsonl:
  410 rows, identical input_ids to v1 (5 rows left with no trained token dropped), trained tokens 536,131 -> 170,205
  (68% of v1's loss was teacher thinking); trained spans 2,917, none containing a thought marker; default mode
  reproduces paid1r.jsonl byte for byte (sha256 2494de1a...). Dataset ozdogant/e4b-sft-paid1r-actions (private).
  Kernel ozdogant/trainer-paid1r-actions: v1's settings (r16, alpha 16, lr 1e-4, 1 epoch, grad-accum 8, 5 h cutoff),
  ~4.4 h session, ~8.8 quota h (estimate). New gate checks (would have failed v1 before any dev run): behaviour
  probe at 48 turn starts (adapter think rate >= 80% of base, repeats <= base + 10 points), and train/serve parity
  (vLLM prompt logprobs vs HF loss on 4 rows, base and adapter; > 0.15 nats fails). Offline test with a fake
  server: teacher next turns think 0.90 / repeat 0; a v1-like adapter 0 / 1.0 -> fail.
- 2026-11-19 trainer-paid1r-actions v1 pushed (user: 9 h 40 min quota left): v1 timeline (last step start 4.15 h,
  training end 4.27 h, gate end 4.39 h) + ~8 min of new checks -> ~4.52 h session, ~9.05 quota h (estimate). Step
  cutoff 4.25 h instead of 5 h: a normal run still trains all 52 steps; worst case ~4.63 h (~9.26 quota h) < 9.67.

## 2026-11-19 DAgger pipeline (user: "yes to both, build the DAgger pipeline")

- Why (docs/context/research.md, "Distillation into small agents"): SFT trains only on the teacher's states; v1 looped
  where the student left them. Revisiting DAgger (2605.12913; Qwen3-4B, SWE-bench Verified): SFT 22.9 -> DAgger
  27.3, OPD 23.4. User approved ~$15-30 of DeepSeek labels for one round and a rented GPU for training.
- Design: the student acts in every turn (DAgger with the student in control, beta = 0); the teacher's next turn at
  each state the student reached is labelled offline from the request logs (L4 sessions have no internet, and API
  latency costs no quota this way). Task set: the 154 SFT tasks (data/dagger/ids.txt; teacher-resolved, so its
  labels come from a policy that solved the task). Rows (convert.py --labels, --loss-on actions as v2): where the
  teacher agrees (same tool calls and arguments) the student's own action is trained in place in its trajectory;
  where it disagrees, a row of the student's context + the teacher's action, at most 4 per task: the first
  disagreement, then states where the student repeated its previous call, then the rest. Teacher labels are not
  executed, so they are checked statically: text answers, unknown tools, edits whose old_string the context does
  not contain, and the bundle rules (stale_edit, submit_unchecked) on the student's history + the label.
- Pieces: kaggle/pool-env-pack (CPU, 2 shards pushed 21:55 CET as ozdogant/pool-env-pack-s1/-s2: pool layout, deps
  envs with the paid runs' FALLBACK/BUILD_REQUIRES, one gold pass, packed for offline GPU kernels);
  kaggle/dagger-rollout (4xL4: student bundle + adapter, agent_eval --split pool --log-requests, concurrency 4,
  time-scale 1.6, canary stops the session if request logs are missing); training/dagger/label.py (same client
  path as the paid teacher runs: litellm, openai/deepseek-v4-pro, the logged messages, tools and params; per-task
  order for cache hits; usage-based cost, hard cap $30, resumable; key from DEEPSEEK_API_KEY, never written);
  convert.py --labels. agent_eval: --log-requests now also for vLLM runs on --split pool (refused on dev/eval).
- Tests: label.py dry run on paid-s1 main (stand-in student): 96 tasks, 2,381 states, ~$5 estimate, so ~$8-10 for
  154 student runs (estimate); mock run (litellm mock_response) 56 states, format OK. convert.py on synthetic labels
  (4 tasks; every 4th state labelled with the next call's response): 94 states, 68 agree, 26 disagree, 5 skipped
  (teacher text answers), 14 disagreement rows; decoded: context ends at the student's state, only the teacher's
  tool calls are trained, no thought marker in any trained span, 0 straddling tokens.
- Key: loading .env from this session was refused by the permission classifier; the paid labelling step is run by
  the user (`!` command). Raw teacher runs copied from the session scratchpad to data/teacher/ (gitignored).
- Next: env packs finish (CPU, free); v2 result tonight decides the student (v2 if its gate passes, else E014
  base); the rollout needs ~2.5-3 h of 4xL4 (~5-6 quota h, estimate) after the weekly reset, with the user's OK.

## 2026-11-19 adapter v2 trained; its loop check moved into the DAgger rollout session

- ozdogant/trainer-paid1r-actions v1 COMPLETE (4.4 h session, ~8.8 quota h; ~0.9 quota h left by my count, below a
  separate probe session's need). Training: 52/52 steps, 410 rows, 170k trained (action) tokens; HF loss on the
  trained tokens of the 4 parity rows base 0.28/0.51/0.66/0.45 -> adapter 0.18/0.26/0.37/0.25. Adapter sha256
  dbb3af2dbbc3. Serving checks pass: adapter listed, 5/5 greedy outputs differ, a 24k-token prompt gets a tool call,
  decode 90.2 vs base 116.7 tok/s.
- Bug (mine): the vLLM parity check ran out of GPU memory and killed the server, so the behaviour probe (the check
  that would have caught v1's loops) never ran. vLLM computes prompt logprobs as an fp32 log_softmax over each
  2048-token prefill chunk x 262k vocabulary (2 GiB); at the scorer's gpu_memory_utilization 0.9 only 1.4 GiB was
  free (vllm-gate.log, OutOfMemoryError in _get_prompt_logprobs_dict). The report says PASS because the probe's
  `ok: None` (error) is not counted as a failure; v2 is NOT gated yet.
- Fixes: trainer gate runs the behaviour probe first on the scorer-config server, then parity on a second server
  at gpu_memory_utilization 0.70 (agent_eval.vllm_server takes the value; default stays 0.90).
  kaggle/dagger-rollout: with an adapter, the session starts with the behaviour probe (48 turn starts from the
  paid1r-actions rows; checked offline: 48 contexts from 24 rows); if v2 fails it or the probe errors, the server
  restarts on E014 (no adapter) and E014 is the student. Pre-registered here; the choice and the numbers go to
  provenance.json. No extra session needed for the gate.
- E016-sft-paid1r-actions created (parent E014, variable: adapter v2 on the main agent; bundle identical to E015's).
- pool-env-pack-s1 COMPLETE: 77/77 tasks valid (gold resolves), 74 deps envs, pool-env.tar.gz 2.9 GB +
  pool-data.tar 0.8 GB, scorer_env sha 6e5f59e2 = tools/scorer_env.py. s2 still running.
- 2026-11-20 pool-env-pack-s2 COMPLETE: 77/77 valid, 76 deps envs, pool-env.tar.gz 5.7 GB + pool-data.tar 0.6 GB,
  same scorer_env sha. Both shards: 154/154 SFT tasks valid for the DAgger rollout (~9.9 GB of packs to extract at
  the start of that session, a few minutes of GPU time).

## 2026-11-20 plan B adopted; Phase 0 built and tested (no GPU, no API spend)

- User chose approach B after a literature check (docs/context/research.md, 2026-11-20) and dropped the internal
  Nov 28 freeze (performance first; Dec 2 deadline). Plan, gates, mitigations: docs/context/plan-b.md.
- E017-caps-5min (user OK): E014 with caps 5 min / 60 calls / 70 turns; budget SAFE (p99 6.0 h, worst case 11.0 h).
  B student and control arm. Time tax measured: 88% of E014 dev task time is LLM time; on E014 eval 15 tasks would
  newly reach a 4-min cap with a +26% adapter slowdown but only 1 of them is resolved now.
- Phase 0 pieces and their local tests: plan-b.md "Phase 0 status". The replay works inside ADK's LiteLLM client
  (same hook as the request logger; no HTTP proxy); ModelResponse round trip exact on 35 recorded responses.
- Next: S1 (kaggle/b-rollout) after tonight's quota reset, with the user's OK.

## 2026-11-21 S1 pushed; Phase 2 RL code built and tested (no GPU, no API spend)

- S1 (ozdogant/b-rollout v1, E017 on the 154 pool tasks with request logs) pushed 09:56 UTC after the quota reset
  (user: "limit reset. go on"). Results and G1 to follow.
- Phase 2 pieces and their local tests: plan-b.md "Phase 2 code" (commit bc88b17). Reward, advantage (r - group
  mean, no std division) and horizon (8 live main calls; the working tree is graded at the stop) are as pre-registered
  in plan-b.md Phase 2; G, horizon and concurrency get fixed from S1/S2 timings before the first RL push.

## 2026-11-21 S1 result: vLLM hung 44 min in; watchdog + guarded rerun added; S1b pushed

- S1 ozdogant/b-rollout v1 COMPLETE (3.36 h session). Clean part: the first 77 tasks in 44 min (concurrency 4,
  time-scale 1.6): 25 resolved, 47 submitted unresolved, 5 sandbox_error, 0 genuine time caps. Then vllm.log stops
  at 10:59:38 in the middle of normal 200 OKs (no error, no shutdown); the next 68 tasks each waited out the 8 min
  cap with 0 LLM calls, and the 4 in flight at the freeze ended time_cap with truncated logs. The HEALTH line only
  counted finished tasks, so nothing stopped the session. Cause unknown: the logs fit a killed TP worker (host OOM
  from sandbox test runs is the leading guess; no pkill or similar in the agents' last commands). This was the
  first E4B vLLM run on pool tasks; dev/eval repos have lighter suites.
- Fix (commit abac922), in agent_eval, used by the S1, S2 and RL notebooks:
  - A watchdog thread sends a 1-token probe every 60 s and writes host memory, /dev/shm and the vLLM process list
    to health.jsonl.
  - After 3 failed probes, the touched tasks are set aside (files to _hang/, hang: true in results.jsonl).
    Touched means unfinished, or finished after the last good probe without submitting. hang.json gets
    diagnostics (top RSS processes, lost vLLM pids, nvidia-smi, dmesg), and the run exits 75.
  - A run that ends inside a failing streak gets one more probe.
  - run_guarded kills the process group and every vLLM process, restarts the server (at most 2 times) and
    reruns the set-aside tasks. It merges them back into one run dir and returns normally even if hang rows are
    left, so the output cell always runs.
  - Tests: 4 scenarios on the Mac against a mock server that hangs on demand (one hang; a second hang in the rerun;
    restarts used up; a hang caught only at the end of a run). The same tests pass on a Kaggle CPU kernel
    (ozdogant/wd-test v2), which also checked vLLM process discovery (renamed workers, multiprocessing children,
    unrelated processes excluded) and kill on Linux /proc.
- S1b (ozdogant/b-rollout-s1b v1, same arm and settings, the 72 hang-ruined tasks) pushed 18:41 UTC under the
  user's standing instruction to poll and process without asking (2026-11-21). Its output is merged into
  data/b/s1/student; the 72 ruined S1 runs stay under _hang/ (backup: data/b/s1-pre-merge).

## 2026-11-21 S1b merged, G1 + G2 pass, S2 pushed

- S1b (ozdogant/b-rollout-s1b v1, 72 hang-ruined S1 tasks): 69 submitted, 2 sandbox_error, 1 time_cap; watchdog
  53/53 probes ok, no restart, min host mem avail 168 GB. Merged into data/b/s1/student (ruined runs in `_hang/`).
- G1 (merged S1): resolved 45/149 ran (30.2%), PASS; every ran task has a request log and LLM calls.
- J (user ran; DeepSeek V4 Pro): 97 failed runs, $0.89, 10 min. 81 ok, 12 same_as_student, 2 unseen_target, 2
  unparsed. Error types: wrong_localization 39, wrong_hypothesis 32, broken_edit 7, skipped_check 2,
  premature_submit 1; median step 4. 10 verdicts read: evidence cites what E4B saw (truncated reads not continued,
  listed file never opened, repro not run); corrections are concrete next actions. G2 PASS.
- The judge now also takes DEEP_SEEK_API_KEY (bba257a). S2/RL notebooks read S1 from the private dataset
  ozdogant/b-s1-merged (the original S1 kernel output lacks the reruns: 34 of the 68 replay plans are S1b tasks).
- S2 (ozdogant/b-replay v1, judge ozdogant/b-judge-s1): 68 plans after 13 held-out verdicts excluded; plan code
  checked locally on the real data. Pushed 20:27 UTC.

## 2026-11-21 S2 result: G3 FAIL (2 verified corrections, need 25)

- S2 (ozdogant/b-replay v1): 0.67 h session, no hang, no restart. Output in data/b/s2/replay (training/b/check_s2.py).
- Step k on 68 judged states: E4B's own samples matched the judge's decision in 35 of 272 samples (13%); states with
  0/1/2/3/4 of 4 matching: 53/3/7/2/3. 15 "own", 4 "hinted"; of the 49 "none", 32 never produced the hinted action
  without leaking the hint (2 tries) and 17 produced it only much less likely than E4B's own turns (off-policy guard).
  39 of the 49 "none" are run_command corrections (4 of 43 run_command states succeeded vs 11 of 23 read_file).
- Replay: 19 injected, 0 diverged, 2 resolved (1 own, 1 hinted); the other 17 continued and failed again.
- G3: divergence 0% PASS, verified 2 (>= 25) FAIL. Not a bug: even with step k on all 68 states, ~10% verify rate
  gives ~7. A single corrected step rarely turns a failed E4B run into a fix. RL signal is thin too: only 12 states
  have mixed groups (1-3 of 4 matching). Per plan-b, stop before training; decision to the user.

## 2026-11-21 Judge v1 audit (training/b/audit_judge.py; pool tasks only)

- Effort is not the problem: judge reasoning median 22k chars (p10 9k).
- Clipped view: every run went in at the 1,500-char result cap; the judge saw a median 45% of the tool-result text
  E4B saw. 3 of the 10 verdicts that say E4B "did not see" something are artifacts of that clip. apiflask-659
  confirmed: E4B's read (4,373 chars, not truncated) contained the failing `__dict__` line; the judge's clip hid it,
  so it called it a localization gap and asked E4B to re-read lines it had seen (real error: wrong hypothesis).
- No system prompt: E4B is told to prefer search_similar_code over grep/find, to finish in 8-10 turns, and that it
  may submit when the targeted test cannot run. The judge's corrections are mostly run_command (43 of 68 plans);
  E4B matched 4 of 43 run_command vs 11 of 23 read_file. skipped_check only 2 verdicts, though E4B often submits
  after "collected 0 items" (seen in apiflask-659 and anta-1113).
- No harness facts: search_similar_code fails in every pool run that calls it (53/53 SimilaritySearchError: no
  code index for pool repos; E4B's prompt makes it the first choice). read_file returns at most 150 lines. 73 of 97
  runs used the code_analyzer sub-agent (283 calls); the judge sees only its final answer.
- Early-step bias: 85% of verdict steps are at or before E4B's first edit, but 64% of the judged failed patches
  already touched a reference-fix file. In S2 the corrections raised "touched a reference-fix file" from 11/19 to
  17/19 and resolved 2/19: where to look is rarely the decisive problem; the hypothesis/edit/verification is.
- Verdict accuracy where it had the view: good (anta-1113: the duplicated sort key found, precise grep). 33/81
  corrections name no reference-fix file but are mostly sensible repro/test commands.
- Pipeline (not judge): same_decision matches on file only (apiflask "own" match read lines 80-105, the
  correction was 25-55); hinted actions are not logged.

## 2026-11-21 Judge v2 built (3eb1b73); compaction finding

- Correction to the v1 audit: the "73 runs / 283 hidden calls" were all non-main calls. Two kinds: ADK compaction
  summaries (tool-less "summarize the conversation" calls by E4B) and code_analyzer sub-agent calls (17 of the 97
  judged runs). Compaction: 135 compactions in 72 of 97 judged runs. After one, E4B's context holds only its own
  summary plus the last few steps; the task message itself is gone (apiflask-659 from step 11; the summary restates
  the wrong belief). The v1 judge never saw this.
- S1 (149 ran): compacted runs resolved 18/92 (20%) vs 27/57 (47%) uncompacted; first compaction after main step 9
  (median; p25 8, min 5). Confounded by task difficulty/run length, not causal evidence. Harness setting
  (HARNESS_README 7.2: token_threshold 14,336, retain 5 events), same in the scorer. Lead for an agent experiment
  (smaller reads / fewer tokens before the fix), not acted on.
- Judge v2 (default): E4B's system prompt, full tool descriptions, full results (20k chars/result cap, run budget
  600k chars), sub-agent steps nested, compactions marked with the summary and the steps still in context, harness
  facts (offline, 150-line reads, no code index, caps, grading); asks for the decisive error with why_decisive;
  validation also rejects code-index tools and re-reads of a region still in context (on v1 verdicts: 3 ok ->
  already_read incl. apiflask, 2 ok -> unavailable_tool, 3 same_as_student -> ok under the finer matcher).
  max_tokens 32000. Prices: DeepSeek list, peak $0.044/$1.32/$3.96 per M (v1 recomputed: $1.70 off-peak, not $0.89).
  Dry run: 97 runs, ~2.38M prompt tokens (largest ~68k), estimate $6.61 peak / $3.30 off-peak.
- bcore.same_decision: reads match only on a shared line region (half of the shorter span), searches on a shared
  pattern; 14 regression cases pass. stepk logs hinted actions, matches and leaks.

## 2026-11-21 Judge v2 result; S2-j2 pushed

- J2 (user ran; data/b/judge/s1-v2): 97 runs, 13 min, $5.63 at peak list prices (weekend: off-peak, ~$2.8
  billed, estimate). 87 ok at judge time.
- Hindsight leak found on reading: v2 sometimes greps for code only the reference fix shows (sphinx-autodoc-
  typehints-468: "line_no - 2"). New check unseen_pattern (literal pieces of search patterns must be visible;
  a leading def/class/import is ignored). --revalidate: 77 ok, 10 unseen_pattern (9 of the 10 missing terms are
  in the reference fix), 7 unseen_target, 3 same_as_student. Repro scripts: 11 of 30 contain names visible only
  in the fix/tests, mostly generic Python names; not filtered, but the step-k hint for a Python snippet now names it
  instead of showing the judge's script.
- v1 vs v2 (74 both ok): same step 25, v2 later 33, v2 earlier 16; same error type 44. Steps at or before E4B's
  first edit 68% (v1 85%). skipped_check + premature_submit 14 (v1 2). Read by hand: apiflask-659 now right (E4B
  saw the buggy line at step 3, committed to the wrong theory at step 6; correction a repro that shows the
  KeyError); anta-1113 same good verdict with a clear why_decisive; xsdata, jax, crosstl later and more plausible.
  No verdict mentions compaction.
- S2-j2 (ozdogant/b-replay-j2 v1, judge ozdogant/b-judge-s1v2, new matcher, hinted logging): 65 plans
  (read_file 20, run_command 45: search 20, python 18, git 5). Pushed 22:50 UTC.

## 2026-11-22 S2-j2 result: G3 FAIL again (1 verified); the bottleneck is E4B, not the judge

- S2-j2 (ozdogant/b-replay-j2 v1, judge v2, strict matcher): 65 states; step k own 2, hinted 5, none 58. Own samples
  matched the v2 decision 5/260 (2%: v2 picks the decisive moment, where E4B is set on editing/submitting). Hinted:
  33/126 samples matched (26%), 11 leaked the hint, 15 states rejected by the likelihood floor. E4B ignores hints
  (git diff -> submit_patch; grep -> edit_file); hinted Python repros 0/18. Replay: 7 injected, 1 resolved.
- Two S2 runs, two judges: one corrected step rarely flips an E4B run (2/19, 1/7) and E4B rarely takes the
  corrected step on its own. G3 (>= 25 verified) is out of reach with ~65-80 states.
- Verification gap (S1, all non-sandbox-error runs): failed runs ended with no working verification in 45%
  (no tests ran 24%, never ran a test/repro 19%, collection error 3%) vs 19% of resolved runs; 10% of failed runs
  submitted right after a failing test. E4B's prompt lets it submit when the test "cannot run for pre-existing
  reasons"; it reads "collected 0 items" (usually its own wrong test path) as that. check_s2 --tag needs "=" for
  values starting with "-".

## 2026-11-22 Hinted re-runs built (b374d45); pilot pre-registered

- Why: research.md 2026-11-22. HHD (2605.11556): the same hindsight hint at the start of a fresh run beats it
  mid-run (Qwen-72B 51.2 vs 47.2; RFT 44.0); Opera (2609.33987): persistent guidance over the whole run, resolved
  student runs with notes removed, 9B 28.7 -> 38.9 held-out SWE-Pro. Our S2s gave a one-off mid-run note.
- Pieces: training/b/hints.py (DeepSeek V4 Pro sees issue, fix, grading tests, final patch + test output, judge v2
  diagnosis, compressed run; writes a 2-4 sentence hint for a fresh attempt; rejects hindsight words, line numbers,
  code or identifiers that only the fix's added lines contain). agent_eval --hints: the hint is appended to the
  main agent's system message on every call (survives compaction; sub-agent and compaction calls untouched);
  request logs keep ADK's hint-free messages (flag "hinted"), so a resolved hinted run converts to rows with no
  hint in any context. dagger-rollout --hints-dataset: arms hinted then plain on the same tasks in one session.
  check_hinted.py: per-arm and paired results, hint mentions in thoughts (E4B says "hint" in ~1% of unhinted
  turns: "the user's hint", "provided hints"; such turns are dropped from rows anyway).
- Tests: install_hints unit test (main-agent calls of hinted tasks only; ADK's list unchanged; log hint-free +
  flagged); hint leak checks 9 cases; hints.py dry run 82 failed non-held-out runs, ~0.53M prompt tokens, $2.65
  peak / $1.33 off-peak (estimate); mock run; notebook build with mock hints (cells parse, metadata, flags).
- Pilot (pre-registered): the 82 tasks (or those with an ok hint), arms hinted + plain, E017, concurrency 4, time
  scale 1.6. Gate H: hinted arm resolves >= 20% of the tasks it ran AND hinted-only > plain-only among tasks run in
  both arms. If it passes: second sample + round-2 hints, then rows (E4B's own resolved runs, hint-free) and SFT.
  If it fails: E4B cannot use even persistent guidance; next lever is an Opera-style live critic.

## 2026-11-22 Hints generated; b-hinted pilot pushed

- H (user ran; data/b/hints/s1): 82 failed non-held-out runs, ~$0.9 at peak list prices (Sunday: off-peak).
  At generation 72 ok. Read by hand: concrete, directional, with a verification step, but some named the hidden
  grading tests ("tests/test_cli.py, which includes the new encoding tests"; test_assign_shift_right,
  test_issue_515, custom_field). New checks: test_leak (test names/files only the test patch adds) and "new
  tests/cases" phrases; sentence-level repair drops failing sentences if the rest passes as a whole (>= 2
  sentences, >= 150 chars). Final: 76 ok (18 repaired), 6 rejected. Prompt updated for later rounds.
- Pilot ozdogant/b-hinted v1 (dataset ozdogant/b-hints-s1): 76 tasks, arms hinted then plain, E017, concurrency 4,
  time scale 1.6, HOURS 3.0. Pushed 10:25 UTC. Gate H as pre-registered.

## 2026-11-22 Pilot result: gate H PASS (hinted 23/76 vs plain 10/76)

- ozdogant/b-hinted v1: 1.81 h session (~3.6 quota h), no hang. 76 tasks E4B failed in S1. Hinted 23/76 resolved
  (30%), plain 10/76 (13%); 63 tasks ran in both arms without a sandbox error: both 6, hinted only 15, plain only 3,
  neither 39 (sign test on 15 vs 3: p ~0.008). Gate H (>= 20% and hinted-only > plain-only): PASS. Yield: 27 tasks
  solved in at least one arm.
- E4B uses the hint and quotes it in its thoughts ("as suggested by the hint", "The instructions also provide a
  hint: ..."): 33 hinted runs, 64 turns (plain baseline 11 runs, 23 turns). Rows must drop those sentences from
  targets and histories (as Opera does). Solved hinted runs: median 6 tool calls (same tasks' failed S1 runs: 13).
- Round 2 (pre-registered plan): hints.py --prev-hints on the 48 tasks the hinted arm still failed (no sandbox
  error); dry run ~0.29M tokens, $0.76 off-peak (estimate).

## 2026-11-22 Round 2 result; dataset e4b-sft-bhint1; trainer-bhint1 pushed

- ozdogant/b-hinted-r2 v1 (round-2 hints, 44 tasks the pilot's hinted arm failed): 15/44 resolved (34%), 0.76 h
  session (~1.5 quota h). Round-2 hints are more prescriptive than round 1 (some name a key or method to use);
  their rows carry the run path (hinted2) so they can be dropped in an ablation.
- Rows (convert.py --strip-hint-mentions --exclude data/b/heldout.txt; S1 + pilot hinted + pilot plain + round 2):
  144 examples, 77 tasks (39 solved only by re-runs), 1.76M tokens, 295k trained; 27 hint-mention turns stripped;
  0 rows with the hint header, 0 mentions in trained tokens, 0 held-out tasks. Sources: S1 69, hinted 31, plain 15,
  round 2 29. keystep-states.json from judge v2: 12 held-out + 20 train states.
- trainer-bhint1: E017 bundle, LoRA r16 alpha 16, lr 1e-4, 2 epochs (literature used 3; 2 to keep quota for this
  week's eval: ~1.3 h per epoch by adapter v2's token rate, estimate), --hours 4.0 cutoff; gate as for v2
  (serving checks, parity, behaviour probe) + keystep_heldout/keystep_train.

## 2026-11-22 trainer-bhint1 gate PASS; E018 created; eval notebook built

- ozdogant/trainer-bhint1 v1: 36 steps in 9,206 s, session ~3.03 h (~6.1 quota h). Adapter sha256 c9b30f4200a3.
  Gate PASS: listed, 4/5 greedy differ, 24k prompt -> tool call, decode 89.5 vs 115.8 tok/s; behaviour probe think
  0.979 vs 0.979, repeats 0 vs 0, call rate 0.958 vs 1.0; parity: HF and vLLM loss gains match (4 rows, base 0.20-0.34
  -> adapter 0.09-0.21 nats on trained tokens). Key-step: held-out 12 states fix 0.042 -> 0.083 (original mistake
  0.448 -> 0.562), train 20 states fix 0 -> 0.037 (too few states to read much into either).
- E018-sft-bhint1 (parent E017; variable: the adapter). Eval notebook kaggle/ab-run/screen-bhint1: E017 + E018,
  eval only, concurrency 4, time scale 1.6, --hours 2.5; ~2.9 h session, ~5.8 quota h (estimate). Quota by my
  count ~22.8 of 30 h used this week, so it is not pushed until the user confirms what Kaggle shows.
- User: 7 quota h left -> screen-bhint1 v1 pushed 17:35 UTC.

## 2026-11-22 screen-bhint1: E018 = E017 on eval (13/87 each, NOISE); E018 dropped

- ozdogant/screen-bhint1 v1 (eval only, seed 0, concurrency 4, time scale 1.6; results eval/results/<arm>/screen-bhint1/
  eval-s0): E017 13/87 (submitted 73, time_cap 4, sandbox_error 10), E018 13/87 (74, 5, 8). tools/paired_stats.py:
  discordant 10, 5 vs 5, McNemar p 1.0, NOISE. Stop rule -> drop. Median task time 2.57 vs 2.10 min (adapter decode
  ~23% slower); total agent time 4.44 vs 3.64 h at these settings.
- Reading (aggregate only): the adapter changes outcomes on ~11% of eval tasks without a net gain. The hinted
  re-run pipeline works as a data generator (39 new tasks solved), but 144 rows from 77 pool tasks (LoRA r16, 2 epochs)
  do not move eval. Opera's 9B gain used ~8,400 turn samples (full SFT, 3 epochs); ours had ~1,000 trained turns.
- Quota: ~1.2 h left this week (user: 7 h before this session). Next GPU work after the weekly reset.

## 2026-11-22 E018 probe prepared; agent fixes E019 + E020 built

- E018 public probe (user: "submit e018, there is not a bad side"): adapter files from trainer-bhint1 (sha256
  c9b30f42 verified) in the bundle (adapters/ now gitignored), validate_bundle GO, dist/E018-sft-bhint1.zip sha256
  5fae42aa773b; budget_model on the screen durations SAFE (P(>11 h) 0%, median 6.18 h). kaggle/submission/build.py
  now handles LoRA bundles (binary from the trainer kernel, sha256-checked); ozdogant/e018-sft-bhint1-submission v1
  rebuilt the zip on Kaggle: sha256 MATCHES. Submission itself: the user runs /submit-kaggle (model invocation off).
- Agent fixes (user: "start with agent fixes"):
  - E019-verify-tests: "a test that did not run is not a pass" + where tests live; submit condition reworded.
  - E020-issue-in-instruction: {problem_description} at the end of system.md. HARNESS_README 5.1 + agent_runner.py:
    session state problem_description; checked with the installed ADK (LlmAgent + fake model + Runner): substituted,
    no placeholder left; the instruction is rebuilt per call, so compaction cannot drop it. Pool issue length median
    ~120 tokens, max ~1,500.
  - Both GO. Eval notebook kaggle/ab-run/screen-fixes (E017 + E019 + E020, eval, concurrency 4, time scale 1.6,
    --hours 4.0; ~4.3 h session, ~8.6 quota h, estimate) waits for the weekly quota reset (~1.2 h left).

## 2026-11-23 E018 public probe submitted

- /submit-kaggle (user), probe requested by the user: harness-validator GO (official_check compiles; root ->
  openai/main_lora, sub-agent on base; adapter 258 modules under language_model; zip rebuilds byte for byte).
  Submitted 08:15:55 UTC from notebook ozdogant/e018-sft-bhint1-submission v1 (CLI -k/-v/-f submission.zip),
  ref 58768428, sha 5fae42aa773b. Public score pending; compare with E014's 0.10 (ref 58400105).

## 2026-11-23 Data round prep: packs for the 92 other valid pool tasks (CPU)

- 246 gold-valid pool tasks exist (data/pool/select{,2}/valid.txt); the first 154 (data/dagger/ids.txt) are the
  teacher-resolved ones. The other 92 (data/b/pool2/ids.txt; no dev/eval, no held-out) are packed by
  ozdogant/pool-env-pack-x-s1/-s2 v1 (CPU, internet on, no GPU quota), pushed 10:23 UTC. pool-env-pack got --name so
  new packs never overwrite pool-env-pack-s1/-s2, which every pool notebook attaches.
- E018 probe (ref 58768428): PENDING at 10:21 UTC.
- pool-env-pack-x-s1 v1: 45/46 valid (1 invalid); -s2 v1: 46/46. data/b/pool2/valid-ids.txt: 91 tasks, ready for an
  S1-style run after the quota reset (packs attach next to pool-env-pack-s1/-s2). E018 still PENDING at 12:09 UTC.

## 2026-11-23 Batch 3 of pool tasks (CPU, full validity)

- select.py batch 3 (parquets re-downloaded to data/pool/src from the pool-validity URLs; candidates sha e63dd639 as
  before): with batches 1 + 2 excluded, every repo was already at the per-repo cap of 3 (0 selected). Yields by cap:
  5 -> 91 (54 repos), 8 -> 152 (54 repos, <= 5 new per repo), 20 -> 229 (sqlglot/moto/cfn-lint 17 each). Chosen: 8
  (data/pool/select3-p8; diversity over volume, eval and hidden repos are unseen). No dev/eval, held-out or earlier ids.
- pool-env-pack --full-check keeps pool-validity's rule (gold twice, empty fails, gold <= 120 s, concurrency 2).
  ozdogant/pool-env-pack-y-s1..s3 v1 (51/51/50 tasks, CPU) pushed 12:41 UTC. Expect ~40-48% valid (batches 1-2).
- Batch 3 results: pool-env-pack-y-s1 13/51 valid (13 deps envs failed: bump-my-version, conan, dspy, pyautofit,
  pybamm, sdk), -s3 18/50, -s2 CANCEL_ACKNOWLEDGED after 946 s (not cancelled by us; 14 deps envs had failed by
  then: cfn-lint, dask, keras, modin, tablib). Yield is low because the leftover candidates sit in repos whose envs
  fail to build (earlier batches already took the buildable repos' tasks). data/pool/select3-p8/valid-ids.txt: 31.
  E018 still PENDING at 14:21 UTC.
- pool-env-pack-y-s2 v2 (re-pushed; v1's cancel was neither the user's nor ours): 14/51 valid. Batch 3 total 45/152 (30%); data/pool/select3-p8/valid-ids.txt. Pool for the next data round: 154 + 91 + 45 = 290 tasks (23 held out). E018 still PENDING at 15:30 UTC.

## 2026-11-23 Was E018's adapter really active? Yes (user asked: "13 = 13 is suspicious")

- Weights: all 258 LoRA modules trained (||B|| > 0 everywhere, median 0.127; ||dW|| = ||BA|| median 0.076, max 0.21,
  largest in gate/up_proj). Trainer parity: loss on the trained tokens of 4 training rows halved (HF and vLLM agree).
- Eval session (screen-bhint1): adapter copied with sha c9b30f4200a3; E018's server started with --enable-lora
  --lora-modules main_lora=...; vllm.log "Loaded new LoRA adapter: name 'main_lora'". E017's server had no LoRA flags.
- Routing: vLLM's own stats, generation tok/s per running request at equal load, E017 vs E018 server: 89.8 vs 71.8 (1
  running), 88.1 vs 66.8 (2), 69.9 vs 60.4 (3), 59.1 vs 51.3 (4): 13-24% slower, as the trainer gate's adapter decode
  (-23%); base requests on a LoRA server run at full speed. So the agent's calls went through main_lora.
- Behaviour changed a little (eval aggregates): LLM calls per task 21.2 vs 19.9, tool calls 18.2 vs 16.9, patch size
  median 627 vs 655 bytes but mean 2014 vs 886 (a few much larger patches), time caps 5 vs 4; outcomes differ on 10
  tasks (5-5).
- Reading: the adapter is real and active; the tie means no measurable net effect (one seed, 87 tasks: a true +-4
  is not excluded). Consistent with self-imitation: it fit its own runs (training loss halved) without changing
  decisions (behaviour probe ~ base; key-step held-out fix 4% -> 8%, original-mistake rate 45% -> 56%).

## 2026-11-23 Parked: ETO-style DPO on E4B's failure/success pairs (after the main approach)

- User: skip for now, keep it for after the main approach (agent fixes eval, data round, retrain, final eval).
- Idea: for tasks with an E4B failure (S1) and an E4B success (hinted/plain re-run; logs hint-free), train "prefer the
  success over the failure" with DPO (ETO, 2403.02502), starting from the SFT adapter (--init-from); reference = base
  with the adapter off. Needs a DPO loss in train_lora.py (new code + CPU test); ~2-3x the cost per step of SFT.
- Gate before any eval: hold out ~20% of pairs; skip the eval if the adapter does not prefer the success on them.
- My estimate (judgment): beats E018-style SFT ~55-60%; measurable gain over the base agent ~25-35%; first to drop if
  quota is short. Details: docs/context/research.md.

## 2026-11-24 E018 public 0.05 (E014 0.10)

- ozdogant/e018-sft-bhint1-submission v1, ref 58768428: public 0.05 vs E014's 0.10 (ref 58400105). On ~60 public
  tasks that is ~3 vs ~6 solved; binomial SE at p 0.10, n 60 is ~0.04, so about one SE: a weak negative sample, not a
  verdict. E018 differs from E014 in TWO things: E017's caps (5 min / 60 calls / 70 turns vs 4 / 40 / 50) and the
  adapter; E017 was never submitted. Local evals in different sessions: E014 16/87 (Nov 15), E017 13/87 (Nov 22).
- Consequence: E014 stays finalist 1. The agent fixes E019/E020 are built on E017, whose caps are not shown to be
  at least as good as E014's; the fixes eval should include E014 or the fixes should be rebased on E014.

## 2026-11-24 E021 = E014 + issue in the instruction; public probe prepared

- User: "let's go with e021". E021-e014-issue-in-instruction: E014's bundle (prompts identical to E017's; only caps
  differ) + E020's final section with {problem_description}. validate_bundle GO (worst case 9.0 h at the 4-min cap),
  zip sha256 547e0df78f2a; budget_model on E014's screen-skills eval durations SAFE (median 5.04 h, p99 5.56 h, P(>11 h)
  0%); ozdogant/e021-e014-issue-in-instruction-submission v1 rebuilt the zip on Kaggle: MATCHES. The user submits
  with /submit-kaggle. Saturday's fixes eval to be rebased the same way (E014 control).
- Submitted 2026-11-24 08:46:50 UTC (ref 58820690) after harness-validator GO (official compile accepts the
  placeholder; ADK's inject_session_state fills it once, braces in the issue stay literal). Validator note:
  swegemma's EvalConfig defaults events_compaction_config to None; HARNESS_README 7.2 says the scorer's
  scripts/inference.py sets interval 15 / overlap 2 / threshold 14,336 / retain 5 (what agent_eval passes). The scorer
  script is not in the wheelhouse, so this rests on the README; without compaction E021 only repeats the issue.

## 2026-11-24 Paired eval of the agent fixes on E014 pushed (user: 17 quota h left)

- E022-e014-verify-tests: E019's verification rule rebased on E014 (diff vs E014: one bullet in section 3, one changed
  submit condition), GO.
- ozdogant/screen-fixes-e014 v1: E014 (control) + E021 (issue in the instruction) + E022 (verification rule), eval only,
  seed 0, concurrency 4, time scale 1.6 (as screen-skills), --hours 4.5; one shared vLLM server (no adapters). Pushed
  20:49 UTC; ~4 h session, ~8 quota h (estimate), leaving ~9 h before the Saturday reset. Paired stats per fix vs E014
  (aggregates only). E021 public probe (ref 58820690) still pending.

## 2026-11-25 screen-fixes-e014: no fix shows a gain (E014 11, E021 9, E022 12 of 87)

- ozdogant/screen-fixes-e014 v1 done 01:50 UTC (~5.0 h session, ~10 quota h; user ~7 h left before the Saturday reset).
  Eval (87, seed 0, concurrency 4, time scale 1.6): E014 11 (submitted 81, sandbox_error 5, call_cap 1); E021 9 (80,
  no_submit 1, sandbox_error 5, time_cap 1); E022 12 (82, call_cap 1, sandbox_error 2, time_cap 1, unsubmitted_diff 1).
  paired_stats: E021 vs E014 discordant 2 (0-2), p 0.5, NOISE; E022 vs E014 discordant 7 (4-3), p 1.0, NOISE.
- E014 itself: 16/87 on Nov 15 (screen-skills), 11/87 here, same settings: session-to-session spread ~5 tasks (E004
  10-16 across four sessions). One seed cannot resolve +-2-task effects; neither can one public sample (~60 tasks).
- Decisions: E021 dropped (stop rule). E022 not proven (+1). E014 stays finalist 1.

## 2026-11-25 Data round (the agreed plan): first runs on the 136 new pool tasks

- User: keep the plan (hinted re-runs on the bigger pool, then LoRA; DPO parked). Student for data: E017 (all
  existing training rows came from it; prompt identical to E014's, longer caps give more solves).
- The 5 new packs unpack to ~38 GB of deps envs (x-s1 9.9, x-s2 15.9, y-s1 9.1 GB; S1 had ~25 GB), so two sessions:
  ozdogant/b-rollout-px (91 tasks, x packs, --hours 2.0) pushed 07:44 UTC, then b-rollout-py (45, y packs, --hours
  1.5) automatically; ~5 quota h of the user's ~7. Outputs via training/b/fetch_run.py to data/b/p3x, data/b/p3y.
- Next: judge v2 + hints on their failures (user `!`), hinted round 1, round 2, rows, retrain, eval vs E014.
- User: use the test-verification version. Data student switched to E019-verify-tests (prompt byte-identical to E022's,
  E017's caps as all earlier data); final agent = E022 + the new LoRA vs E014. b-rollout-px v1 (E017) was already
  running at 07:47; the Kaggle MCP is unauthenticated and the CLI has no cancel, so the user cancels it in the UI; a
  background job then pushes px v2 (E019) and py (E019). If v1 completes instead, its E017 runs are kept (no double
  spend) and only py uses E019.

## 2026-11-25 Hint generator v3: behaviour check + audit; teacher switch (user: Flash)

- Why (pool hinted runs, inspection allowed): of 48 failed pilot-hinted runs, the hint named a reference-fix file in
  41, E4B opened the hinted file in 40/45, and its final patch touched a fix file in 44 (92%); 47 ended by submitting;
  58% ended right after a passing test (round 2 failures 39%). The hints solve "where"; the failures are wrong or
  incomplete fixes that existing tests do not catch (they pass before the fix too).
- training/b/hints.py: (1) every hint ends with "Check:", a command or snippet from the issue's own example and the
  result the issue says it must give (not from the fix or the grading tests); validate_hint -> "no_check" without it.
  (2) Audit pass (Opera's admission audit): a second teacher call accepts or rejects (correct, actionable,
  behaviour_check, no_leak), never rewrites; on a rejection or a failed automatic check, one regeneration with the
  reason, then validate + audit again. Records keep every attempt; revalidate keeps audit verdicts.
- --teacher flash|pro (bcore.TEACHERS: model + peak prices) in hints.py and judge.py. User: DeepSeek Flash. Dry runs
  (82 / 97 runs): hints + audit $1.42 peak / $0.71 off-peak with Flash ($4.97 / $2.48 Pro); judge v2 $1.77 / $0.88
  with Flash ($6.62 / $3.31 Pro). Mock run: the regeneration path (no_check -> ok) and the audit path work.

## 2026-11-25 First runs on Kaggle, batch 4 validation, Colab tooling

- User: Kaggle for the first runs if it fits; most credit-efficient Colab GPU; batch-4 validation on Kaggle CPU.
- ozdogant/b-rollout-px v3 (E019, 91 x tasks) pushed 09:04 UTC (v1 E017 and v2 cancelled by the user).
- Batch 4: select.py --min-year (new; default 2023) at 2022, batches 1-3 excluded, per-repo 8: 184 tasks, all 2022,
  140 repos (~80 new). No dev/eval, held-out or earlier ids. ozdogant/pool-env-pack-z-s1..s3 v1 (--full-check, CPU)
  pushed 09:05 UTC.
- Colab (rollouts only; evals stay on Kaggle 4x L4): kaggle/colab/build.py converts a built rollout notebook. Prelude:
  Kaggle credentials from Colab Secrets (never printed), Kaggle CLI 2.2.5, inputs into the same /kaggle/input layout
  (datasets, kernel outputs, the E4B model, and ozdogant/comp-subset v1 = tasks.jsonl + 124 sandbox wheels, 27.4 MB,
  sha c82d6ca86af2). Patches: the 4x L4 assert -> one GPU (agent_eval already picks TP 1), a wheelhouse pass with
  dependencies before the pinned --no-deps install. Output: a private dataset (fetch_run.py --dataset).
  GPU: A100 expected most credit-efficient for decoding (bandwidth ~5x an L4 at ~2.5x the credits; T4 likely cannot
  run the w4a16 Marlin kernels). Smoke test: kaggle/colab/b-colab-smoke.ipynb (10 y tasks, E019, small packs).
- Batch 4 done: pool-env-pack-z-s1 16/62, -s2 22/60, -s3 18/61 valid = 56/183 (31%; one candidate dropped at
  selection), data/pool/select4-y22/valid-ids.txt. Pool for the data round: 154 + 91 + 45 + 56 = 346 tasks (23 held
  out). b-rollout-px still running at 09:47 UTC; E021 public still pending; Colab smoke not uploaded yet.

## 2026-11-25 x first runs done; all pool tasks merged; yz first runs pushed

- ozdogant/b-rollout-px v3 (E019, 91 x tasks, DeepSeek-failed): 5/91 resolved (5%), 10 sandbox_error, 1 time_cap;
  every ran task logged; 1.34 h session (~2.7 quota h). 76 failed runs for judge + hints.
- data/b/tasks.jsonl now holds all 346 pool tasks (the 154 + pool/tasks.jsonl from each new pack's pool-data.tar,
  member-checked; data/pool/packdata/merge_tasks.py; original kept as data/b/tasks-154.jsonl), so judge, hints and
  convert see the new tasks' gold and test patches.
- Judge v2 + hints v3 dry runs on p3x with --teacher flash: 76 runs, judge ~$0.69, hints + audit ~$0.66 off-peak.
- User: 8 Kaggle h left this week, Colab not connecting for now. ozdogant/b-rollout-pyz v1 (E019, the 45 batch-3 +
  56 batch-4 tasks, six y/z packs, ~25 GB unpacked) pushed 10:44 UTC (~3 quota h).

## 2026-11-25 Judge + hints v3 on the x failures (Flash): hint yield 30/76; generator fixed

- Judge v2 (Flash, 76 runs): 52 ok, 12 unseen_pattern, 7 unseen_target, 2 unfixable, 1 each already_read /
  unparsed / same_as_student; $1.18 at peak list prices (off-peak, so ~$0.59 billed).
- Hints v3 (Flash): first pass ok 21, test_leak 23, audit_reject 16, bad_length 11; after revalidate + repair
  30 ok / 76 (39%; Pro rounds under the older rules: 93%, 92%). The audit's reasons: the new Check sentences took
  inputs and expected values from the grading tests ("uses the exact grading-test input and expected output"). The
  audit and the leak checks did their job; accepted hints read well (location + a behaviour check).
- hints.py: Check inputs and results only from the issue text, otherwise a property (no exception, same order,
  value changes), never test-only values; length limit 900 -> 1,200 chars (the 9 bad_length); --attempts (default
  3); --retry-rejected regenerates non-ok records and keeps the old one under "previous". Mock: 30 ok untouched, 46
  redone.
- Retry (--retry-rejected, Flash, 3 attempts): 36 more ok -> 67/76; billed ~$0.52 off-peak (peak list $1.04).
  Reading the new ones: some Check sentences quoted test-only code that the audit now passed (psyclone `a = (-b) ** c`,
  sqlglot CREATE TABLE ..., dbt-metabase `semantic_type=None`). New rule: quoted code-like fragments found only in
  the grading tests' added lines -> test_leak. Revalidate: 62 ok / 76 (82%; 5 newly rejected). Staged
  ozdogant/b-hints-p3x (62 hints).
- Manual check of 6 accepted x hints with issue, fix and grading tests (pool tasks): 5 useful (right place and cause;
  Check from the issue's own example: scrapy-6863, pyserde-618, fitbenchmarking-1336, kubernetes_asyncio-254); several
  state the fix's idea in words but give no code (as specific as HHD's published hints). 1 damaged: nox-809's repair
  removed the leaking "Verify ..." sentence (it was the grading test step by step) and the sentence naming the
  methods, leaving "Both methods ... that snippet". Repairs that leave dangling references are now rejected (2 of 10
  repaired). b-hints-p3x restaged: 60 hints (dataset v2).

## 2026-11-25 Manual review of every hint (x + y/z), three retry rounds: 140 hints staged

- Every accepted hint read by hand against the issue, the fix and the grading tests (pool tasks), and again after
  each retry. Problems the checks had missed: Check values copied from the grading tests with spacing changed
  (pyerrors) or cut out of a longer call (fzakaria, flake8-gl, modin), literal test values (anta-815's IP and peer
  group); expected behaviour taken from the fix, not the issue (dask, sqlfluff pos_marker, trestle header nesting,
  pyspellchecker); broken text left by sentence repair (optimade, trestle-1834, quacc, skypilot); an instruction to
  rewrite an existing test (faker-1754); a line range (cibuildwheel-1282). One rejection of mine was wrong: psyclone's
  examples are in the issue.
- New automatic rules (commits 4d37a2c, 5ac7cd7, 8393fa2): quotes checked per kind; a 28-char run of test-only code
  compared with whitespace and quotes removed; line ranges; literal test values (addresses, dates, CONSTANT-NAMES);
  reviewer verdicts (manual_reject, excluded) stand in revalidation; retries say in words why the last hint failed.
- Excluded as unsolvable from the issue (any hint would be hindsight): georss-30 (new URL not in the issue, offline),
  traitlets-724 (test patches a flag name the issue never gives), msdm-60 (exact error message), pythainlp-1046
  (issue says only "Fixed tone_detector bug"), dask-8240 (test checks replica behaviour the issue never states).
- Result: x 69 ok / 76, y+z 71 ok / 78 (5 excluded, 9 still rejected). Flash cost of the three retries ~$1.2 billed
  off-peak. Staged ozdogant/b-hints-r1 (140 hints, both dirs; hints.py --stage-from), not yet uploaded.
- The last 9 rejected tasks, read by hand with every DeepSeek attempt (52 candidates): 8 accepted, 1 excluded.
  False alarms: pip-tools (pip's public `FormatControl` class counted as fix code), icontract (the library's own
  `icontract.invariant` counted as test-only), pythonlibcore (`lib.keywords`), sqlfluff-2998 (rule code L027 read
  as a line number; fixed: hits that are in the issue do not count). Pipeline bug found: 25 of 82 audit_reject
  verdicts had no parsed audit (empty JSON, likely thinking cut at the 12k-token limit), so good hints were dropped
  without a reason (pythonlibcore, modin, mpmath, pyspellchecker candidates). Fixed: audit gets 24k tokens and one
  retry; unparsed becomes audit_error and is kept, not regenerated. anta-815: audit override (it asked for a Check on
  a test class that only the grading tests add). --manual now accepts one named teacher attempt (hint_prefix); no
  hint text is written by Claude. Excluded polyfactory-653 (test expects exact seeded values of the fix's formula).
- Final: x 72 ok / 76, y+z 76 ok / 78 (6 excluded in all). Restaged ozdogant/b-hints-r1: 148 hints, not uploaded.
- User (13:20 UTC): 5.5 Kaggle quota h left; run both hinted rounds on Kaggle, training on Colab; E014 resubmit
  (noise check) declined for now. E021 public 0.05 (ref 58820690), same as E018; E014 0.10. Reading: public is
  ~60 tasks, so 0.10 vs 0.05 is 6 vs 3 solves, inside single-run noise (E014 itself 16/87 and 11/87 locally).
- ozdogant/b-hints-r1 uploaded (148 hints, private). ozdogant/b-hinted-x v1 (72 x tasks) and ozdogant/b-hinted-yz v1
  (76 y+z tasks) pushed 13:28 UTC: E019, hinted arm only, concurrency 4, time scale 1.6, --hours 1.4 each;
  estimate ~1.1 h sessions, ~4.5 quota h together.

## 2026-11-25 Hint removal for training made strict (convert.py HintGuard); round-2 hints must be findable

- Problem (pilot hinted runs, 38 solved, 439 turns): besides direct mentions ("the hint suggests"), E4B uses names
  only the hint gave before the environment shows them (37 of 38 runs, ~11% of turns), quotes the hint verbatim, and
  credits it to the issue ("as suggested by the problem description"). Trained without the hint, those turns teach
  jumps to unseen names. HHD does not address this (success filter only); Opera avoids it at the source (its critic
  sees only the agent's run, no gold) and rewrites the note as the model's reasoning on 4.9% of turns.
- convert.py now guards hinted runs (calls logged "hinted"; the hint from the session's staged hints.json, refused if
  missing): strips sentences that mention the hint (wider list, incl. "instructions", "suggested by", "the provided
  plan") or copy 8+ hint words not in the issue, in E4B's text and in compaction summaries; masks (no loss, kept as
  context) turns that use a hint name the environment has not shown yet in the run (issue, system prompt, tool
  schemas, tool outputs decoded from JSON; not E4B's words or summaries; Python builtins excluded), turns whose tool
  call copies the hint, turns with hint text in a tool output, and turns that lost most of the thought. Plain runs
  are never changed (before, --strip-hint-mentions also edited 7 plain rows, e.g. "type hint" sentences).
  Per-call review file <out>.hints.jsonl.
- Tests: unit cases (URL paths, word boundaries, summaries, builtins). E018 inputs, old vs new code: 144 examples
  both; all 84 plain rows byte-identical to the unstripped conversion; 60 hinted rows, none gained trained tokens,
  trained 124,890 -> 101,989 (-18%); masked: hint_only_name 70, hint_mention 8 of 431 hinted calls. Manual reading
  of all 80 flagged turns: real jumps (plans naming hint functions at turn 0, test files no listing showed); 2
  pipeline bugs found and fixed (a URL path read as a file name; JSON-escaped tool output hid names, 3 false masks).
  The 161 copy strips are hint quotes or restatements; none is environment text. Decoded trained tokens: 0 mentions,
  0 hint copies; no context holds the hint header.
- hints.py for round 2: the writer must point to evidence the agent can find (a grep string from the issue or an
  error, the module the issue names, a description), never a bare name it cannot know yet or a test path; the audit
  has a 5th criterion, findable. Mock run OK.

## 2026-11-25 Hinted round 1 (Flash hints, E019): 32/148 solved; hint guards refined on its data

- ozdogant/b-hinted-x v1: 11/72 (15%; sandbox_error 3), 1.06 h session. ozdogant/b-hinted-yz v1: 21/76 (28%;
  sandbox_error 9), 0.99 h. Together 32/148 (22%): gate H's 20% passes overall, x alone does not. These tasks all
  failed E019's plain attempt (x pool: tasks DeepSeek itself failed, plain 5/91; y+z plain 16/101). Pilot with Pro
  hints on S1 failures: 30% (round 2 34%); comparable y+z here 28%. Local b-hints-r1/hints.json sha256 0426ddb04547
  = the Kaggle dataset; made read-only.
- Round-1 rows (convert.py with the guards, data/b/hx + data/b/hyz, held-out excluded): 43 examples, 29 tasks,
  91,717 trained tokens; masked hint_only_name 39, hint_mention 18, hint copy in a tool call 1 (of 322 main calls).
- Guard refinements found by reading round-1 data: (1) "The problem states: ..." credited the hint to the issue
  after the hint quote was stripped; attribution sentences (problem/issue/prompt says ..., the requirement is,
  according to the issue) now stay only if they quote the issue (5 words in a row), judged with the rest of the line
  after the ":", and the list or quote block they introduce is judged line by line; "The user wants ..." goes if it
  carries hint words or names. (2) Debris after stripping (orphan list numbers, bare "Check:", dangling "...:")
  removed. (3) Copy threshold 8 -> 6 words, calibrated on the pilot's plain arm (same tasks, no hint): 6-gram overlap
  with the hint in 0.47% of plain sentences vs 3.5% hinted (8: 0.02% vs 2.4%); missed paraphrases such as
  sqlparse's "narrowing what is accepted after the matched keyword". (4) Code tokens count as one word for copies
  (a long path or a quoted repo line had masked whole runs, e.g. faker 17 turns). (5) Acronym CamelCase names
  (URLBuilder) count. Phrases of the system prompt and tool schemas are not hint text.
- Checks after the refinements: plain rows 84/84 byte-identical to the unstripped conversion; no hinted row gains
  trained tokens; decoded trained tokens (pilot 274 spans, round 1 235): 0 mentions, 0 hint 6-gram copies, 0
  debris lines, 0 attributions not quoting the issue, no hint header. Trained turn-0 thoughts read by hand: issue
  content; residual risk is a paraphrased fix idea that is also the issue's obvious next step (sqlparse, pyupgrade).
  Unit tests: training/sft/test_hintguard.py (run before converting hinted runs).

## 2026-11-25 Round-2 hints (judge + Flash, findable rule) reviewed by hand; convert masks hint-only quoted strings

- training/b/round2.sh (user-run, Flash): 140 tasks (x 58, y+z 46, older pool 26 + 4 + 6), every prompt with a judge
  diagnosis except 2 unparsed verdicts; cost about $5.06 (judge $2.34, hints $2.72; estimate was $2.50). 128 passed
  the automatic checks.
- Every accepted hint read by hand against issue, fix and tests (verdicts in data/b/hints/r2-{hx,hyz}-manual.json):
  7 tasks excluded because their grading tests require changes the issue never asks for (androidtv-351, aws-doc-sdk-39,
  bump-my-version-326, trestle-1834, sqlfluff-6365, qiskit-bot-29, anta-1250); 3 rejected with a reason (einsumt-2
  asks for an unrequested version bump, sqlglot-4935 tells the agent to edit a test, anta-815 points at a test dir the
  grader strips); django-components-489: the teacher's unrepaired hint accepted (the repair left a dangling sentence).
  Now 122 ok, 11 to retry (training/b/round2_retry.sh).
- Gap found in the review: round-2 hints give grep patterns copied from the code ("Generating comment for PR"); the
  name rule and the 6-word copy rule miss them. convert.py now masks a turn whose thought, answer or tool call uses a
  quoted string of the hint (2+ words, 10+ chars; not a command, path or name; not in the issue or system prompt)
  that the environment has not shown (`hint_only_literal`). Calibration: pilot plain arm 0 hits. Round-1 rows
  unchanged (tokens and labels identical); pilot: 6 more turns masked (1 example, trained 270,045 -> 266,558); all 6
  read by hand are real (e.g. "Expected comma after entry key" in a thought before any output showed it).

## 2026-11-25 Round-2 hinted run prepared for Colab (L4)

- Retry (round2_retry.sh, ~$0.15): 8 more accepted after review; sqlfluff-5362 (Check passes before the fix),
  narwhals-1869 and equinox-1018 (too long) stay out. ozdogant/b-hints-round2 uploaded (private, 130 hints, sha256
  0b44ac7796c44551; local copy read-only).
- convert hint_only_literal refined (2104993): apostrophes and spans between two different quotes are not literals,
  dotted names judged by their parts, two-word plain prose skipped. Round-1 rows and all 84 unhinted rows unchanged;
  pilot 7 turns masked, all read. Longest training example so far 18,736 tokens (p90 15.7k): one L4 is enough for
  training if the per-layer embeddings and the vision/audio towers stay on CPU (to measure in a smoke).
- User: run round 2 on Colab (L4; A100 rarely available). kaggle/colab/build.py --gpu L4 (default) and prints disk
  and RAM. Notebooks (E019, hinted arm only, concurrency 4, time-scale 4.0 as a first guess for one L4 vs 4x L4 TP;
  round 1 on Kaggle: median 1.8 agent-min, 8.4 s per LLM call): kaggle/colab/b-r2-smoke (8 older-pool tasks, real
  data), b-r2-old (27), b-r2-x (52), b-r2-yz (43, six packs); outputs to private datasets ozdogant/b-r2-<name>-run.
  Run the smoke first: it measures s per call (to set the time-scale of the other three), disk and the wheel install.

## 2026-11-26 Hinted rounds 2-3 on Colab L4: 43 more solves; round 3c (y+z) staged

- Colab runs (E019, hinted arm, time-scale 2.5; all main calls flagged hinted, unflagged calls are sub-agent and
  no-system-message calls): round 2 smoke 2/8, old 9/27, x 5/52, yz 11/43 (data/b/r2-*); round 3a 11/36 (older-pool
  leftovers + round-1 overflow tasks; data/b/r3a), round 3b x 5/46 (data/b/r3b). 43 new hinted solves; x stays the
  hard group (11% in both rounds vs ~30% elsewhere). Context overflows 3-6 per run (about 9%).
- Round 3c (y+z, the 32 tasks unsolved in r2-yz): judge + Flash hints $1.07, two retries $0.60 + $0.45. All 32
  reviewed by hand, each name checked against the issue, the patch's existing lines and earlier tool outputs only
  (the run's "seen" text includes the model's own messages, which can echo the previous hint). Reviewer picks over
  test-leak flags on public API names (dataclasses-json-394 to_dict(encode_json=True), mpmath-785 fp.tan,
  numpydoc-429 :class:, attrs-1009 @attr.s(slots=True), smart_open-737 io.BytesIO/gzip.compress) and sqlfluff-2998
  (L020 is a rule code, not a line number; its later attempt was rightly audit-rejected for grepping the fix's new
  message). Rejected with a reason and retried: weasyprint-1895 and sqlfluff-2998 (Check copied the grading test),
  faker-1660 (Check passed without the fix; its retry then named freezegun, which only the grading test imports),
  docformatter-179 (invited a test edit), reframe-2581 (wrong inference), aws4auth-60 (too long).
  ozdogant/b-hints-round3c (private, 32 hints, sha256 862efe1bafcc0639); Colab notebook b-r3c (six y/z packs).
- Plan: stop hint rounds after 3c (data final by Nov 27 evening); next the one-GPU Colab trainer.

## 2026-11-26 Hint leaks re-thought by E4B; LoRA v2 data (304 rows) and the one-L4 Colab trainer

- Hand review of 6 solved hinted tasks: E4B restates the hint as its own plan before the evidence (gammapy-5508 lists
  the hint's requirements; pipdeptree-394 picks "the containment method with the appropriate option" before reading
  code), and compaction summaries carry hint content ("explicitly instructed not to modify __init__"). Final fixes
  were all supported by code E4B had read. convert.py HintGuard.leak_pairs (hint word pairs the environment has not
  shown; plain-run false positives 4/239 turns at one pair, 0 at two) and strip_summary (fixed at first sight).
- Option 1 (user): ozdogant/b-rethink-colab sampled E4B without the hint, n=8, T=1.0, at the 357 leaky trained
  turns of the 109 solved hinted tasks (Colab L4, 1.68M tokens, 0 errors). Same move found for 189: answers 78/80,
  check-patch 29/29, submit 8/8, read_file 41/130, run_command 15/36, edit_file 18/67 (exact arguments required).
  A pick is flagged only for word pairs its sampling context had and the final context lost: 182 trained, 6 masked.
  Read by hand: replacements reason from the issue and tool output (cartography-1087's original quoted the hint as
  "the problem statement"). Unmatched turns keep loss on the action only; their thought stays as context, and later
  turns that follow it are trained (a judgment call: masking them would drop most hinted data).
- LoRA v2 rows data/sft/b-v2.jsonl: plain s1, hinted1/plain, p3x, pyz + 11 hinted runs with the guards and picks;
  304 examples, 168 tasks, 458k trained tokens (3.71M total, max 18,736), 187 hinted. Held-out loss rows
  b-v2-val.jsonl: 9 rows from the 6 solved held-out tasks (s1). Staged as ozdogant/e4b-sft-b-v2 (private).
- Trainer for one L4 (train_lora.py --device single: per-layer embeddings and vision/audio towers stay on the CPU
  outside the module tree, rest on the GPU; --device auto fallback; per-epoch reshuffle, adapter-e<k>, held-out loss;
  --ckpt-every/--resume, CPU test: a killed and resumed run equals an uninterrupted one). Colab notebook
  trainer-b-v2 (runner ozdogant/trainer-b-v2-colab): smoke at the longest row, 3 epochs (lr 1e-4, r16, alpha 16,
  grad-accum 8), uploads after every epoch to ozdogant/trainer-b-v2-out and resumes from the furthest checkpoint;
  serving gate + behaviour probe on epochs 2 and 3, parity on the last.

## 2026-11-26 E023-alternative (user spec): bundle built; Step 2 code-nav benchmark FAILS its stop rule (ties localize)

- E023-alternative (parent E019; variable: the 'alternative' staged-pipeline architecture, user spec word by word):
  bundle generated by experiments/E023-alternative/make_bundle.py (SequentialAgent, 9 stages, code-nav and
  patch-harness skills); official compile OK; model-free skill test 31/31 (test_skills.py). Deviations forced by the
  harness are listed in its notes.md (per-workspace state dir, 4,400-character packets, tie default + choose_x
  scripts, test-oracle held until Step 3, gate scaling for one-L4 probes).
- Step 2 (Kaggle CPU kernel ozdogant/e023-step2-codenav v1, 14 min, 0 errors): 377 tasks (pool tuning 178 /
  held-out 168, stratified by repo; dev 31; eval never loaded). Held-out recall: code-nav tuned file@1/@3/@5
  0.58/0.79/0.87, symbol@5 0.62; localize 0.64/0.82/0.88, symbol@5 0.63; grep 0.37/0.56/0.66, symbol@5 0.38;
  code-nav default 0.57/0.73/0.81, symbol@5 0.58. Thin PR descriptions (held-out 64): code-nav tuned file@5 0.75 =
  localize 0.75. Dev 31: code-nav tuned file@5 0.74 vs localize 0.65, symbol@5 0.48 vs 0.55. Tuned weights (tuning
  half only): name 8, literal 2, path 2, body 2, body_ident 8, test 5.
- Stop rule (pre-registered): beats localize on held-out file@5: NO (0.87 vs 0.88, 146 vs 148 tasks); beats grep:
  yes; symbol@5 >= 50%: yes. FAIL. The line waits for the user's decision. Results in eval/results/E023-alternative/step2/.
- Step 1 mechanics probe built (kaggle/colab/alt_step1_build.py, runner ozdogant/alt-step1-colab; 6 main + 3
  no-submit pool tasks, one L4, gates scaled 2.5); independent of the ranker, not run yet.
- 2026-11-26 Step 2 v2 (user decision: code-nav search = the localize ranker; kernel v2, 16.5 min, 0 errors, 377
  tasks): fidelity vs the localize skill's own output: functions identical 100% in every split, files identical 100%
  (tuning, dev) and 99.4% (held-out: 1 task, kedro-4570). Held-out 168: file@1/@3/@5 0.64/0.82/0.88, symbol@1/@3/@5
  0.39/0.57/0.64 (full reports 104: file@5 0.96, symbol@5 0.72; thin PR descriptions 64: 0.75, 0.50). Dev 31: file@5
  0.65, symbol@5 0.55 (code-nav v1 tuned had 0.74 / 0.48 on dev; 31 tasks from 4 repos). Grep held-out file@5 0.66.
  Stop rule as amended by the user: beats grep yes, symbol@5 >= 50% yes; "beats localize" is moot (same ranker).
  Results eval/results/E023-alternative/step2-v2/. Next: Step 1 (alt-step1 cells carry this code-nav).
- 2026-11-26 E023 Step 1 run 1 (Colab 1×L4, base E4B, scale 2.5; 6 main + 3 no-submit pool tasks): STOP RULE FAIL,
  0/9 resolved. Mechanics that worked: 9 stages ran in order; every stage started from a clean context and kept its own
  tool results (99/99 invocations); enter scripts, time gates, reserve budget, FIX retries and select_best worked;
  nudges restarted the pipeline (3/3 no-submit tasks), FINAL_LOCKED held on every stage, and the one no-submit task
  with a candidate (billiard-372) was graded with exactly the chosen candidate after 3 restarts. What broke, all at
  the code-nav step: E4B left out the `mode` key in 244 of 342 nav.py calls (symbol/sites/query only), nav fell back to
  an empty search ("No match"), so write_packet never ran: 0 packets in 9 tasks, every patcher worked without a target
  and with no tests (all candidates "tests 0/0"), 10 candidates recorded in 54 patcher stages. Also: 50 calls to a
  tool named code-nav (it is a skill), 35 nav.py calls under skill_name patch-harness, ADK's call wrapper
  .adk_exec_<hash>.py (it holds the query and the skill sources) ranked first in 18 searches, 60 tool calls after a
  stop signal. Main-track localize: 0 of 79 pool logs show the wrapper. My measurement bugs: the sandbox deletes its
  tmp dir at task end, so no state dir survived (mechanics 1 and 4 unmeasured); "runaway" counted nav.py
  search/read/write as one repeated call (50; 27 with args compared). Fixes (alt-step1 v2): nav infers the mode from
  the keys and accepts path:Name, path:Class.method, path:LINE, bare names (-> search results) and bare paths (->
  symbol list); dotfiles skipped; nav.py also in patch-harness; prompts give the full run_skill_script call and say
  skills are not tools; probe state under /content/kaggle/working/alt_live; report compares call args and adds tool-use
  counts. Skill test 43/43 (the 12 new checks fail on the old nav.py), compile OK, GO. Outputs
  eval/results/E023-alternative/step1-run1/. Next: Step 1 run 2.
- 2026-11-26 E023 Step 1 run 2 (same 9 tasks, alt-step1 v2 fixes): STOP RULE FAIL as pre-registered (16 stages
  flagged as runaway, 3 unclean stage ends), but every mechanic passes. Target A written in 9/9 tasks (run 1: 0),
  16 packets, 42 candidates (run 1: 10), 1/6 main resolved (sqlglot-4563; not a score). Restart and FINAL lock: 3/3
  no-submit tasks restarted (up to 2 times) and were graded with exactly the chosen candidate; main: graded patch ==
  winner 5/5 with a FINAL; 0 corruption; isolation and in-stage memory 122/122. Runaways: no stage above 14 calls; all
  16 are 3-5 identical repeats (mostly a failing edit_file or the same nav.py read). Unclean ends: 1 text ending, 2 cut
  by the time cap. 79 tool calls after a stop signal (44 after FINAL_LOCKED during restarts, 22 after TIME_GATE_SKIP).
  Found: (1) dspy-8053 graded an EMPTY patch with two 6/6 candidates recorded: patcher_6 entered at 454 s (gate 575),
  kept working past the 637 s test tail, the finalizer never ran before the 750 s cap, and the workspace was in its
  reset state; (2) select_best compares raw passed counts across targets with different test sets (mpmath-785: Target
  B 20/20 beat Target A 0/0, no tests found for A). Report fix: state dirs matched to tasks by repo name and start time
  (HEAD is a fresh sandbox commit). Time on 1×L4 at scale 2.5: main tasks 3.8-12.5 min, about 1.5-5 min at scorer
  speed (estimate). Per the manifest the line stops until the user decides. Outputs eval/results/E023-alternative/step1-run2/.
- 2026-11-26 E023 fixes after Step 1 run 2 (user: "fix both problems"), alt-step1 v3: (1) empty patch at the time
  cap: patching ends at the test tail (TAIL x scale); any later patcher skill call returns TIME_UP and applies the best
  recorded candidate; an armed patcher reaching eval_candidate after the tail is recorded untested; after every
  RECORDED, time-gate or reserve skip, unarmed eval and finalizer entry the workspace holds the best candidate
  (select_best's own ranking, shared as alt_state.rank_key/ranked_clusters), so a cap after the first candidate grades
  it instead of a reset tree. (2) selection over different test sets: every candidate runs Target A's then Target B's
  tests (deduplicated, at most 4 entries), recorded as test_set. (3) found while fixing: pytest applied a packet's
  "-k name" to every file on the command line (traitlets-724: 0/0 for all candidates); a filtered file now runs on its
  own and falls back to the whole file when the filter selects nothing. Patcher prompt: TIME_UP means reply DONE.
  Report: info fields empty_patch_with_candidates (run 2: 1), deadline_stops, stages_over_15_calls (run 2: 0); the
  pre-registered PASS formula is unchanged (runaway = >15 calls or the same call 3 times). Skill test 53/53 (new
  checks fail on the old scripts), official compile OK for both bundles, GO. Next: Step 1 run 3 on the same 9 tasks.
- 2026-11-27 E023 Step 1 run 3 (same 9 tasks, alt-step1 v3, Colab 1xL4, scale 2.5): STOP RULE FAIL as pre-registered
  (report: 13 runaway stages, 4 unclean ends), every mechanic passes and both run-2 problems are gone. Empty patch
  with candidates 0 (run 2: 1; dspy-8053 now submits cand_1, its late cand_6 recorded untested); every task's
  candidates share one test set (9/9; traitlets-724 117 tests per candidate, run 2: 0/0; mpmath-785 A and B
  candidates on the same 2 files). Restart and FINAL lock 3/3; graded patch == winner 9/9; 0 corruption; isolation
  and memory 126/126; 48 candidates; all 6 main tasks submitted (run 2: 5); 2/6 main resolved (einsumt-2,
  sqlglot-4563; not a score). Tool calls after a stop signal 79 -> 47 (main arm 35 -> 5; 42 are FINAL_LOCKED
  restarts in the probe build); bad tool names 5 -> 0. Measurement bug found: the report's call signature used the
  run_skill_script 'args' key, which edit_file lacks, so any 3 different edits in a stage counted as a loop. With the
  whole arguments object (runaway-recount.txt, same stage split as the report): run 3 has 8 runaway stages, run 2
  had 10 (not 16 as reported above). The 8: an identical edit_file resent after ok or error (4), an identical failing
  code-nav call (2: file_path set to the repo file einsumt.py; write_packet sites as a bare file path, sqlglot-4563
  locator_b), eval_candidate 3 times with different edits between (1, the designed FIX loop), nav calls after
  FINAL_LOCKED in a probe restart (1). Max 13 model calls in a stage; no stage reached a cap. Unclean ends: 3 are the
  stage running when the cap stopped a no-submit probe task (that build cannot submit, so a cap always ends it), 1 is
  real (einsumt-2 patcher_3 ended with "I am unable to locate..." text). Report builder fixed (whole-arguments
  signature, cell 5 only), not yet published. Main tasks 5.0-12.2 min at scale 2.5. Per the manifest the line stops
  until the user decides. Outputs eval/results/E023-alternative/step1-run3/.
- 2026-11-27 E023 fixes after Step 1 run 3 (user: option 2, fix the 2 repeated code-nav calls and add an edit_file
  prompt line), alt-step1 v4: (1) write_packet with a bare file path (sqlglot-4563 locator_b, 3 times) now takes that
  file's best symbol by the search ranker for the last search query (never Target A's site), else prints the file's
  sites as ready-to-copy path::Name lines; read_symbol on a bare path or unknown name prints the same list; dotted
  module names (sqlglot.dialects.tsql, einsumt.einsumt) map to their file. (2) einsumt-2 patcher_1 put the repo file
  in file_path (ADK matches file_path exactly against the skill's scripts, so this fails before nav.py runs): the
  shared prompt note and the code-nav SKILL.md now say file_path is always the skill's script and args is an object,
  never one string; nav.py also accepts keys wrapped in quotes and lists of 'key: value' or bare mode/site strings.
  (3) found while fixing: symbols_of skipped defs inside top-level if/try/with blocks (add-trailing-comma
  _plugins/match.py: read_symbol listed no symbols, locator_b wrote no Target B). (4) patcher rule 3: after ok never
  resend an edit; after an error the identical call fails again. Report: info_unclean_probe_cap_cut and
  info_runaway_fix_loop_only (eval_candidate allows 2 FIX retries, so 3 evals is the designed repair path), and
  sites_picked_from_bare_path; PASS formula unchanged. Rerun on run 3 data: runaway 8, unclean 4 (3 probe cap
  cuts), fix loop 1. Skill test 64/64 (the 11 new checks fail on the run 3 nav.py); validate_bundle GO and official
  compile OK for both bundles. Next: Step 1 run 4 on the same 9 tasks.
- 2026-11-27 E023 alt-step1 v5 replaces v4 (user: v4 bundled 7 changes beyond the agreed scope; v4 was published but
  never run). Reverted to the run 3 code (1f74e94, which keeps the report's whole-arguments signature fix) and applied
  only: (a) write_packet given a bare file path prints NOT FOUND plus that file's sites as path::Name lines in file
  order (no ranking, no automatic pick); (b) patcher prompt note: file_path is always the skill's script, never a
  repository file; (c) patcher rule 3: after ok never resend an edit, after an error the identical call fails again.
  Locator prompts, SKILL.md and the report cell are as in run 3. Found and NOT changed (user decides): symbols_of skips
  defs inside top-level if/try blocks (likely cause of asottile's empty symbol list). User rule from now on: change
  only explicit bugs that a script fix solves; prompt or design changes are experiments the user decides. Skill test
  54/54 (the new check fails on the run 3 nav.py); validate_bundle GO and official compile OK for both bundles.
  Next: Step 1 run 4 on the same 9 tasks.
- 2026-11-27 E023 alt-step1 v6 (user: option A, fix the symbol-index bug before run 4): nav.py's symbols_of now also
  indexes defs and classes inside top-level if/try blocks and classes nested in classes with their methods
  (qual Outer.Inner.method; such methods get no class skeleton in the packet, as before). Evidence from run 3:
  add-trailing-comma _plugins/match.py defines every function under one top-level block (read_symbol listed no
  symbols; locator_b wrote no Target B); sqlglot dialect files have methods at 8 spaces in nested classes; 3 of 9
  tasks had search results the index could only name as line ranges. Check on 6,000 site-packages files: 0 old symbols
  changed or moved, 855 files (14%) gain symbols (+32,384). The same index feeds search site names, read_symbol,
  write_packet and find_tests, so test selection can change for affected files; Step 2's numbers were measured with
  the old index (the ranking itself is unchanged). Only cell 3 differs from v5. Skill test 62/62 (the 7 new checks
  fail on v5); validate_bundle GO and official compile OK for both bundles. Next: Step 1 run 4 on the same 9 tasks.
- 2026-11-27 E023 Step 1 run 4 (same 9 tasks, alt-step1 v6, Colab 1xL4, scale 2.5): STOP RULE FAIL as
  pre-registered (10 runaway stages by the whole-arguments signature, run 3: 8; 3 unclean ends, run 3: 4). Mechanics
  pass as in run 3: restart and FINAL lock 3/3, graded patch == winner 6/6, 0 empty patches with candidates, 0
  corruption, isolation and memory 132/132, all 6 main tasks submitted, no stage over 15 calls; 1/6 main resolved
  (sqlglot-4563) and 1/3 no-submit (add-trailing-comma-178), not a score. The runaways (runaway-classes.txt): an
  identical failing edit_file resent 3-4 times (7 stages), an identical edit_file resent after ok (1, steputils-3
  patcher_6: new_string contains old_string, so it applies twice), eval_candidate 3-4 times with different edits
  between, the designed FIX repair path (2); identical code-nav calls 3 -> 0. Over all stages, identical edit_file
  resends after an error 13 -> 19 (117 edit calls, 65 errors), so (c) did not reduce them. Unclean ends: 2 are the
  stage running when the cap stopped a no-submit probe task; 1 real, einsumt-2 patcher_3 ended with "I am unable to
  locate..." text (as in run 3). (a) never fired (no bare-path write_packet this run). (b): SCRIPT_NOT_FOUND 18 -> 7
  (5 in dspy-8053 patcher_6, which put the repo file in file_path; 2 in locator_b, whose prompt (b) did not touch);
  11 of 140 code-nav calls now put a literal "path:" prefix in the symbol (run 3: 0), e.g. path::einsumt. v6 index:
  search sites named only as line ranges 6 -> 0; match.py sites now path::Name. Tool calls after a stop signal
  47 -> 28, main arm 5 -> 0 (all 28 are FINAL_LOCKED restarts in the probe build). Found, not changed: einsumt-2
  patcher_4 and patcher_6 never called their enter script, so they ran under the previous stage's arm (patcher_4's
  edit was recorded as cand_3, the final winner); einsumt-2 patchers asked read_symbol for names inside the one big
  function (jslice, chunk), which are not symbols (23 NOT FOUND). Per the manifest the line stops until the user
  decides. Outputs eval/results/E023-alternative/step1-run4/.
- 2026-11-27 E023 alt-step1 v7 after Step 1 run 4 (user decisions: edit script B+C with edit_file dropped, the
  counter fix, the reader fallback with all 9 rows). (1) Patchers no longer have the built-in edit_file; they edit
  with patch-harness scripts/edit.py (args filepath, old_string, new_string): exact unique match -> EDIT MADE; 2+
  places -> EDIT NOT MADE with each place and its line numbers; else one match with the L123: prefixes removed or
  ignoring spacing -> made, new_string shifted to the file's indentation; else EDIT NOT MADE with the closest lines.
  An edit identical to one made since the last reset, or to one that failed on unchanged file content, is not run
  again; safe_reset clears that memory. Only an armed patcher can edit; edits do not count toward skill_calls (the
  reserve gate), as edit_file did not; the harness counts both kinds of call alike. Patcher prompt: rule 3 and the
  file_path note name edit.py (EDIT MADE / EDIT NOT MADE; the words avoid the report's APPLIED mark); the packet line
  and eval_candidate's empty-diff FIX name edit.py; SKILL.md lists it. (2) Report counter: eval_candidate.py repeats
  count as a loop only after 3 checks with no edit made between them; the registered rule is reported beside it
  (runaway_preregistered); PASS uses the corrected count. On the real outputs: run 4 10 -> 8, run 3 8 -> 7. Info
  fields: text_end_next_started, builtin_edit_file_calls (run 4: 117; run 5 should show 0). (3) nav.py read_symbol
  answers every lookup with code or exact choices: a name or text in a file that is no def/class -> up to 3 places
  with +-10 lines and the enclosing function, or a plain NOT FOUND and the outline; a file alone -> its outline as
  copyable path::Name lines; a bare name -> its code if one def/class has it, the choices if several, else where
  the word appears; path:/path:: prefixes dropped; no args -> what to send; dotted module names, 'Name in path.py'
  and a def/class keyword rewritten to path::Name (write_packet accepts these too; bare names stay reading-only); a
  line range with no file -> ask for it with Target A's file as the example. Checks: skill test 113/113 (51 new);
  replay of runs 3-4 on the 6 tasks with local snapshots: 76 reader calls that worked give identical answers, 36 of
  66 that failed now get code or choices (the rest: a file absent from the repo, 14, or names that do not exist);
  all 67 edit_file calls that were ok are exact matches in edit.py, the one forgiving match lands on the right lines
  (mpmath, L123: prefixes), 54 refusals now show places or closest lines. validate_bundle GO and official compile
  OK for both bundles; cells 3 and 5 differ from v6. Not included (not decided): a "did you mean" file hint for
  wrong paths (10 of 42 checkable refusals in run 4). Next: Step 1 run 5 on the same 9 tasks.
- 2026-11-27 E023 Step 1 run 5 (same 9 tasks, alt-step1 v7, Colab 1xL4, scale 2.5): STOP RULE FAIL: runaway 8
  (registered rule also 8; run 4 10/8), unclean ends 5 (run 4 3). Mechanics all pass: restart and FINAL lock 3/3,
  patch kept 3/3, main patch = winner 6/6, isolation and memory 132/132, no corruption, built-in edit_file calls 0.
  Resolved 2/6 main (einsumt-2, sqlglot-4563) and 0/3 no-submit, not a score. Runaways (runaway-classes.txt): live
  stages 5: edit text occurs twice and Gemma resends the same one-line old_string instead of adding a line (2:
  mpmath-785 patcher_2 with 16 calls; add-trailing-comma-178 patcher_1, which recovered and recorded); enter script
  misspelled enter_patcher6.py 3x (einsumt-2 patcher_6); write_packet given a bare file path 4x at temperature 0, no
  Target A (sqlglot-4563 locator_a); own enter script 3x then edit calls in a shape the harness rejects
  (add-trailing-comma-178 patcher_5). Probe-only 3: two restart stages after FINAL_LOCKED repeating a garbled edit
  call 4x, and the probe finalizer re-calling enter after TIE. Unclean: 3 real (einsumt-2 patcher_4 gave up after
  its code-nav args were sent as one text string; sqlglot-4563 locator_a and locator_b text replies), 2 cap cuts in
  the probe arm. Edits, edit_file (run 4) -> edit.py: made 52 -> 52, refused 65 -> 32, identical resends 21 -> 14
  (12 blocked), runaway stages from edit repeats 8 -> 2; 4 forgiving matches, all on the intended lines (one gave
  einsumt-2's winning cand_4). New cost: 19 of 105 live edit attempts (18%) never reached edit.py because the
  harness rejected the call shape (skill_name/file_path inside args, or args as one text string), edit_file 0; all
  calls rejected by the harness in live stages 7 -> 36. Reader: nav NOT FOUND 42 -> 15. Found, not changed:
  einsumt-2 patcher_5 again skipped its enter script and recorded under patcher_4's arm (that cand_4 won). Per the
  manifest the line stops until the user decides. Outputs eval/results/E023-alternative/step1-run5/.
- 2026-11-27 E023 alt-step1 v8 after Step 1 run 5 (user decision: problem 2, calls the competition system rejects for
  their shape before any script runs; one change, a full example call in the instructions). All rejected calls in
  runs 3-5 were in patcher stages (run 5: 18 edit, 18 reader; locators 0 of 195 reader calls), so only the patcher
  instructions change: a new block says a run_skill_script call has two levels (outer exactly skill_name,
  file_path, args; args holds the script's own fields, each a separate field; never skill_name or file_path inside
  args, never args as one sentence or one quoted text) and shows the reader call and the edit call written out
  field by field, with example values (src/shop/cart.py, Cart.total) to replace with the packet's; rule 2 and rule
  3 now point to those calls instead of the sentence wording ("with args mode read_symbol and symbol ...", "args
  filepath, old_string and new_string"); the patcher packet's last line points to the written-out edit call. No
  braces, no backticks. Unchanged: the file_path note, rules 1 and 4-6, locator and finalizer prompts, SKILL.md
  bodies (loaded once per run), script replies. Checks: skill test 113/113, validate_bundle GO and official compile
  OK for both bundles; only cell 3 differs from v7. Next: Step 1 run 6 on the same 9 tasks; watch rejected calls
  in live stages (run 5: 36, of them 19 of 105 edit attempts).
- 2026-11-27 E023 Step 1 run 6 (same 9 tasks, alt-step1 v8, Colab 1xL4, scale 2.5): STOP RULE FAIL: runaway 11
  (registered rule 13; run 5 8/8), unclean ends 58 (21 in live stages, 37 in probe restart stages; run 5 5, 3
  real). Mechanics pass: restart and FINAL lock 3/3, main patch = winner 4/4, isolation and memory 177/177, no
  corruption, edit_file 0. Resolved 1/6 main (sqlglot-4563; einsumt-2 lost) and 0/3 no-submit, not a score;
  candidates recorded 45 -> 24. What v8 fixed: args sent as one text 23 -> 0, reader calls rejected 16 -> 0. New,
  caused by the written-out layout (run 5: 0): 15 of 56 live patcher stages wrote their FIRST call (the enter
  script, no args) as plain text in the instructions' indented layout (14 start Gemma's own call marker, then the
  indented field lines; 1 without the marker); the server cannot read that as a call, so the stage ended at once
  with nothing: mpmath-785 patcher_2-6, billiard-372 all six, einsumt-2 patcher_5-6, sqlglot-4941 patcher_6,
  add-trailing-comma-178 patcher_4; same in most billiard probe restarts. Edit attempts rejected for shape 19/105 ->
  33/97: 25 with the end mark of old_string replaced by a backtick, so the rest of the call fell inside
  old_string (two tasks: dspy-8053 four stages 20, add-trailing-comma-178 patcher_1 5; run 5 1 live), 8 with
  skill_name/file_path inside args or skill_name missing. Runaways (all live): broken-end edit repeated 5, the same
  edit re-sent after FIX 2 (traitlets-724 patcher_3, einsumt-2 patcher_3), repository file as file_path 4x 1
  (einsumt-2 patcher_2), failing or blocked edit repeats 3. Nothing changed; the line stops until the user
  decides. Outputs eval/results/E023-alternative/step1-run6/ (stage-calls.txt, shape-classes.txt).
- 2026-11-27 E023 alt-step1 v9 after Step 1 run 6 (user decision: option A, one change: the look of the two example
  calls). In run 6, 15 of 56 live patcher stages copied the indented example layout into their first call and
  ended with nothing. The patcher instructions keep the v8 two-level explanation and the rule (never skill_name or
  file_path inside args, never args as one sentence or one quoted text), but each example call is now one
  labelled line with no "run_skill_script" header and no indents: "The reader call has these fields: skill_name =
  code-nav; file_path = scripts/nav.py; args holds two fields: mode = read_symbol, symbol = ..."; the same for the
  edit call (filepath, old_string, new_string). "Write them exactly in this shape:" became "The fields of the two
  calls:". Rules 1-6, the packet line, locator and finalizer prompts, SKILL.md bodies and script replies
  unchanged. Known risk: a one-line list may bring back args sent as one sentence (run 5: 23, run 6: 0). Checks:
  skill test 113/113, validate_bundle GO and official compile OK for both bundles, no braces or backticks; only
  cell 3 differs from v8; the Kaggle copy is identical. Next: Step 1 run 7 on the same 9 tasks; watch calls written
  as text (run 6: 15 live stages), args as one sentence (run 6: 0) and edit attempts rejected for shape (run 6:
  33/97).
- 2026-11-27 E023 Step 1 run 7 (same 9 tasks, alt-step1 v9, Colab 1xL4, scale 2.5): STOP RULE FAIL by the letter:
  runaway 2 (registered rule 5; run 6 11/13, run 5 8/8), unclean ends 5 (run 6 58, run 5 5). Mechanics pass:
  restart and FINAL lock 3/3, patch kept 3/3, main patch = winner 6/6, isolation and memory 130/130, no
  corruption, edit_file 0. Candidates recorded 46 (run 5 45, run 6 24); edits made 58 (52, 33); resolved 1/6 main
  (sqlglot-4563) and 0/3 no-submit, not a score. v9 effect: calls written as text in the example layout 15 -> 0;
  args sent as one sentence stays 0 (run 5 23); all calls rejected for shape in live stages 36 (run 5) / 34 (run 6)
  -> 16; edit attempts rejected 19/105 / 33/97 -> 13/86; broken string end 25 -> 0 (not targeted). Left: the
  two-level habit (skill_name and file_path inside args) in 13 edit attempts, 3 stages of 2 tasks; both runaways
  are this (add-trailing-comma-178 patcher_6, steputils-3 patcher_4). Unclean: 2 real (dspy-8053 patcher_5 replied
  with an empty code fence right after its packet; steputils-3 locator_b re-called its enter script with an
  invented arg, then wrote the site as text, so no Target B), 2 stages cut by the harness's conversation summary
  step (the scorer's ADK compaction, token_threshold 14,336, docs/facts.md; both had already recorded their
  candidate, nothing lost; runs 5 and 6 had 1 and 2 such cuts), 1 cap cut in the probe arm. The 3 extra registered
  runaways are FIX loops with edits between. Nothing changed; the line stops until the user decides. Outputs
  eval/results/E023-alternative/step1-run7/.
- 2026-11-27 E023 decision (user): Step 1 is closed for now at alt-step1 v9 (run 7: runaway 2, unclean 5, mechanics
  pass), accepted as is despite the strict stop rule. Step 4 (A/B against E019) is NOT started; the line waits for
  the user's next decision.
- 2026-11-27 E023 Step 3 input check (no runs): old graded E4B patches on disk, pool and dev only (eval runs keep
  no patches): 1,267 distinct (pool 865: 193 solved / 672 failed, 332 tasks; dev 402: 34 solved, 31 tasks); 3 touch
  test files. The choice between patches matters only in 123 tasks (117 pool, 6 dev) that have both a solved and a
  failed patch, 3.6 patches each on average; in 113 of them every solved patch comes from a teacher-hint run. On
  those 123, picking the smallest change solves 49 (40%), a random pick 45.4 (37%), a perfect pick 123. Known
  correct fix and its tests exist for every pool and dev task (patch, test_patch). Not built: a way for locator_a
  to write the test file (it has no file-writing tool), validate_tests.py, the calibration notebook. Earlier sign:
  E009 asked single-agent E4B to write a reproduction script first; it did so in 2 of 31 dev tasks.
  Scripts: scratchpad patch_inventory.py, smallest_diff.py (not kept in the repo).
- 2026-11-27 E023 Step 3a built (user: test Gemma's tests against the official fixes first; save method option 1,
  the built-in write_file plus a script of ours). bundle-testprobe = locator_a + finalizer; locator_a writes its
  packet, then issue_test.py with write_file, then calls save_test.py (moves it out of the project into the state
  dir, parse check, 2 tries, restores the project). Probe only: probe_check.py runs the saved test on the original
  code and with the official fix in the task's own sandbox (task found by a fingerprint of the files the fix
  changes; the model never sees the outcomes). 80 pool tasks from packs y/z (seeded, not the Step 1 tasks). Pass
  marks written before the run (proposed, user may change): coverage >= 25% of tasks with a test that fails before
  and passes after the official fix; pickiness <= 20% of tests failing on the original that still fail with the
  fix. Pipeline bundles unchanged in behaviour (TEST_WRITE False). Checks: skill test 125/125, validate_bundle GO
  and official compile OK for all three bundles, report cell dry-run on synthetic data. Cells alt-step3a published
  to ozdogant/b-r2-colab-cells (Kaggle copy identical); output dataset ozdogant/alt-step3a-out. Not run yet.
- 2026-11-28 E023 Step 3a run 1 (Colab, alt-step3a): stopped after 8 of 80 tasks by agent_eval's "none of the
  first 8 tasks produced a patch" stop, which this probe always trips (no patchers; the finalizer submits an empty
  patch, status ok). Script bug in the probe build; also the report's failure-reason column read the empty junit
  type field ("unknown" for all). Both fixed (user): the stop is off in the probe's copy of agent_eval only; the
  reason comes from the message, or for a file that does not load from the pytest output. Partial outputs
  eval/results/E023-alternative/step3a-run1/ (2 of 8 tasks with a catching test).
- 2026-11-28 E023 Step 3a run 2: FAIL (user moved it to Kaggle 4x L4: kaggle/e023-step3a, ozdogant/e023-step3a-testprobe,
  built from the Kaggle b-r3c cells with the same Step 3a changes; concurrency 4, time scale 1.6; 0.69 h session).
  All 80 tasks ran, clean ends 80/80, test written and saved 80/80 (first try, 0 write errors), packet 76/80,
  locator 61 s mean / 119 s p95, test check 1.4 s, 0 timeouts, every submit empty (one task wrote two project files
  with write_file; save_test restored them). Coverage 9/80 = 11.3% (pass mark >= 25%); pickiness 40+33 of 86 tests
  failing on the original still fail with the official fix = 84.9% (mark <= 20%). Breakdown of the 73 checked
  tasks: 33 test files do not load at all (20 of them import a name that does not exist, "Magic" from unittest.mock,
  mostly unused; others invent modules or names), 40 load; among those, 9 tasks have a catching test (22.5%) and
  pickiness is 40/53 = 75%; 15 tests pass on both versions. 8 of the 9 useful files pass whole with the fix.
  7 tasks not checked: a bug in the task match (same-project tasks with identical files, so the fingerprint was not
  unique inside the workspace); even if all 7 caught the bug, coverage would be 16/80 = 20%, so the verdict holds.
  No failure traced to running the test outside the project folder (the 2 fixture errors ask for pytest-mock's
  mocker, not installed). Stop rule: the test-writing feature is dropped here unless the user decides otherwise;
  the line waits for the user. Outputs eval/results/E023-alternative/step3a/.
- 2026-11-28 E023 decision (user): test-oracle dropped completely; move straight to Step 4. Removed the Step 3a
  test-writing code (src/save_test.py, src/probe_check.py, src/prompts/locator_a_test.md, alt_state.TEST_WRITE, the
  write_packet branch in nav.py, make_bundle's testprobe build, the 12 probe checks, bundle-testprobe/): src/,
  make_bundle.py and test_skills.py back to 1f45823; bundle/ and bundle-nosubmit/ rebuilt byte-identical to before
  Step 3a (the Step 1 v9 bundles); skill test 113/113, validate_bundle GO and official compile OK for both. No
  test-oracle skill was ever in the pipeline bundle. The Step 3a notebook builder is kept as a record.
- 2026-11-28 E023 Step 4 pushed (user: 75 held-out pool tasks from packs s1+s2, 4 at a time with time scale 1.6,
  everything now). Pool A/B: kaggle/e023-step4/build.py -> ozdogant/e023-step4-pool (E023-alternative then
  E019-verify-tests, both base E4B, same 75 tasks = Step 2's held-out half valid in s1+s2; b-r3c's setup, unpacking,
  health tick and restart verbatim; E023's copy: alt_state TIME_SCALE default 1.6 + ALT_TIME_SCALE env, state dirs
  kept in /kaggle/working/alt_live; --keep-text --log-requests --skip-canaries; --hours 8). Dev + eval:
  kaggle/ab-run/build.py E023-alternative E019-verify-tests --concurrency 4 --time-scale 1.6 -> ozdogant/e023-step4-deveval
  (ab-run now gives bundles that read ALT_TIME_SCALE the same scale, this notebook's copy only; dev keeps traces,
  eval scores only). Embedded bundles: E019 identical to experiments/, E023 differs only in those lines; both GO and
  official compile OK; pool summary/archive cells dry-run on synthetic rows. Estimate ~16 quota h for both sessions.
  Sandbox Python is 3.13 on pool and competition tasks alike. Both pushed 17:45 UTC.
- 2026-11-28 E023 Step 4 pool A/B (ozdogant/e023-step4-pool, Kaggle 4x L4, 3.07 h session, 75 held-out s1+s2
  tasks, c4 x1.6): FAIL on stop rule (a). E023-alternative 20/75 (26.7%) vs E019-verify-tests 22/75 (29.3%); both 11,
  neither 44, only E023 9, only E019 11; 20 discordant, E023 share 45% (needs >= 75%); McNemar exact p = 0.824;
  stats-referee: NOISE (also NOISE leaving out E019's 3 context-overflow endings, 8 vs 11 on 72). Endings: E023
  submitted 68, time cap 7, patch on 73/75; E019 submitted 71, time cap 1, 3 "sandbox_error" which are E019's own
  prompt reaching the 32k limit (counted as E019 failures; the scorer would fail them too). Time per task (raw at
  c4 x1.6): E023 mean 6.72 / p95 8.18 min vs E019 2.20 / 5.11; tool calls 36.9 vs 13.8, model calls 52.4 vs 16.1.
  Scorer estimate (agent time / 1.6 + setup): E023 4.09 min mean, 120 tasks 8.19 h measured, budget_model cap 5
  x1.2 median 9.26 h / p99 9.50 h (P(>11 h) 0%, SAFE); E019 2.55 h. Rule (b) < 9.5 h holds on measured times, on
  the line with the x1.2 allowance. E023 selection: final pick clear 50, finalizer chose among ties 17 (of 67 state
  dirs linked to tasks); 4.0 candidates recorded per task on average. In 9 of the 11 E019-only tasks at least one
  E023 candidate edited the file E019 fixed (right place, wrong fix or wrong pick; not tested which candidate would
  have passed). Line stops here until the user decides (manifest). Outputs eval/results/E023-alternative/step4-pool/.
- 2026-11-29 E023 Step 4 dev + eval (ozdogant/e023-step4-deveval, Kaggle 4x L4, 5.21 h session: dev 98 min, eval
  215 min; c4 x1.6; E023 bundle sha 6049916f (time-scale line only), E019 010b872f; canaries 2/2 in all four runs;
  no failed health checks, no lost server processes, no hangs). EVAL (aggregate only): E023 10/87 (11.5%) vs E019
  14/87 (16.1%); both 9, neither 72, only E023 1, only E019 5; 6 discordant, E023 share 17%, McNemar p 0.219;
  stats-referee NOISE (below 8 discordant; 2 more for E019 would make it a regression). E019's 14 is in its usual
  range (notes: 13 per run; E022, same prompt on E014 caps, 12/87). Eval endings: E023 submitted 80, time cap 6,
  turn cap 1, patch on 78; E019 submitted 79, context overflow 4, time cap 2, call cap 1, turn cap 1, patch on 79.
  DEV: E023 5/31 vs E019 2/31; both 2, only E023 3 (requests_7315, rich_2725, rich_3521), only E019 0; p 0.25,
  NOISE. Time (agent / 1.6 + setup): E023 4.03 min/task eval, 120 tasks 8.06 h measured, 9.20 h median / 9.50 h p99
  with x1.2 (SAFE); E019 3.27 h. Dev traces (E023): Target A right file 19/31, A or B 22/31; final patch right file
  16, wrong 12, none 3 (E019: 18 / 8 / 5); edit.py 336 calls, 149 made (56% not made: old text not found 96, found
  several times 56, missing args 18, malformed call 15); 55 tool calls after a stage was already complete; picked
  attempts patcher_1 13 (3 solved), patcher_2 8 (1), patcher_3 2 (1), patcher_5 3, none 5 (4 time caps, 1 no valid).
  The two arms use their own bundle eval_configs (E023 45 s / 90 calls / 100 turns, E019 60 s / 60 calls / 70 turns),
  as in the pool run. Step 4 result: rule (a) fails (pool NOISE 9-11, eval NOISE leaning E019 1-5, dev NOISE 3-0);
  rule (b) holds on measured times. Line waits for the user. Outputs eval/results/E023-alternative/step4-deveval/.

## 2026-11-29 E024-alt-pairs (user spec): E023 with one locator and three patcher pairs; pool A/B vs E019 pushed

- User spec (2026-11-29), implemented as written; the user's answers on four points the bundle cannot do literally:
  patcher_2/4/6 one stage each at 0.55 for repair and fresh try (a stage's temperature is fixed in its config); no
  locator notes and locator_a untouched, patcher_2's fresh try gets the packet without its TARGET blocks (file path,
  imports, class outline, test list); fresh tries and repairs use their pair's view; patcher_6 repairs cand_5 first,
  else the failing candidate with the highest share passed. New experiment id (E023's bundle stays as tested).
- Changes (experiments/E024-alt-pairs/notes.md): locator_b removed; patcher_1 full packet, patcher_3 Target A file
  path only, patcher_5 file path + test file paths; patcher_2/4/6 repair cand_1/3/5 when its existing tests failed,
  else a fresh try; two prompt templates (try, repair) from E023's patcher_common; consensus lock when 3 candidates
  pass all existing tests with the same normalized diff; select_best ranks by (all passed, normalized-diff group,
  smallest diff, earliest), no TIE / choose; gates, budgets and eval_config as E023.
- Checks: test_skills.py 141/141; validate_bundle GO; official compile OK. locator_a prompt/config and code-nav
  SKILL.md byte-identical to E023's.
- Pool A/B notebook: kaggle/e023-step4/build.py gained --arm/--name/--tag (default output unchanged in content for
  E023 except the new summary step); kaggle/e024-pool -> ozdogant/e024-pool: E024-alt-pairs then E019-verify-tests on
  the same 75 held-out s1+s2 tasks, c4 x1.6, --hours 8 (as e023-step4-pool). Embedded bundles: E019 identical to
  experiments/, E024 differs only in the TIME_SCALE default and STATE_ROOT lines. New in the summary cell: state dirs
  filed under their task id (linked through the code sites in the trace; dry run on the e023-step4-pool data: 75/75
  linked, 75/75 equal to the offline link) and alt_state/<arm>/stage_timings.jsonl. Estimate ~3 h session.
- 2026-11-29 E024 pool A/B (ozdogant/e024-pool, Kaggle 4x L4, ~3.0 h session, same 75 held-out s1+s2 tasks, c4 x1.6;
  E024 bundle sha 5e264704 with the two Kaggle lines, E019 010b872f): FAIL on the stop rule. E024-alt-pairs 16/75 vs
  E019-verify-tests 18/75; both 9, neither 50, only E024 7, only E019 9; 16 discordant, E024 share 44%, McNemar p
  0.804; stats-referee NOISE (also NOISE without E019's context-overflow task that E024 solved: 6 vs 9). E019 had 7
  context-overflow endings (3 in run 1); E024 4 time caps, 0 errors. No failed health checks, no lost server
  processes, no hangs. Run-to-run spread on these 75 tasks: E019 22 (run 1) -> 18 (run 2), only 11 solved in both;
  E023 20 (run 1) vs E024 16 (run 2): both 12, only E023 8, only E024 4. Time (agent / 1.6 + setup): E024 3.98
  min/task, 120 tasks 7.97 h measured, 9.09 h median / 9.46 h p99 with x1.2 (SAFE); E019 2.54 h. E024 internals
  (state dirs filed by task id 75/75): Target A right file 65/75; final pick ranked 64, consensus 6 (after patcher_3
  2, _4 2, _6 2), no valid 1, time ran out 4; no wrong-file pick when a right-file attempt existed (E023: 6); picked
  and solved: patcher_1 try 35 / 10, patcher_3 try 13 / 2, patcher_2 fresh 9 / 1, patcher_4 fresh 8 / 2, patcher_4
  repair 2 / 0, patcher_5 try 3 / 1. Repairs rarely pass all tests (patcher_2 0/20, patcher_4 3/15, patcher_6 2/16);
  fresh tries run when the first attempt already passed (passing 20/31, 18/28, 7/10). Skipped for time: patcher_5
  18, patcher_6 31. Failures: right file 50, wrong files 7, no patch 2 (E019: 43 / 11 / 3). Line waits for the user.
  Outputs eval/results/E024-alt-pairs/pool/.
- 2026-11-29 E024 post-mortem (no GPU; saved attempts, stage logs and traces of ozdogant/e024-pool; known-correct
  fixes = the reference fix + every graded solving patch for these tasks in data/ and the four pool runs, matched on
  .py source lines with spacing ignored; this recognises 12 of E024's 16 graded solves from other sources, so the
  counts below are lower bounds). Repairs: 70 repair runs, 51 saved; patcher_2 repairs 0/20 pass all tests. The
  packet showed the failed diff in 70/70 and an error or failing test name in 59/70, but in 21 runs the model aimed
  50 edits at lines that exist only in the failed attempt (the workspace is reset before a repair), edits made 71 of
  171, and 21 of 51 saved repairs resubmitted the same change. Of the 20 patcher_2-repair tasks: 6 had another attempt
  pass all tests; 9 fail the same existing tests in every attempt whatever the change (2 of them graded solved with
  those tests still failing: unrelated to the fix); 1 tests always time out; 4 different failures. Pass@1 (cand_1) >=
  10, Pass@6 >= 19, final 16; missed: auth0-500 (patcher_3+5, lost to a sole all-passing wrong fix),
  python-storage-1275 (patcher_2+3+5, a group of 3 failing the old tests, lost to a 2-group passing them),
  reframe-3339 (patcher_5+6, lost on smallest diff). Selector (70 picks): early lock 6 / 5 solved; agreement of 3+
  attempts without the lock 5 / 4; only change passing all tests 7 / 1; group of 2 19 / 4; smallest diff or earliest
  24 / 2; single attempt 9 / 0; all picks where tests passed 36 / 4 vs nothing passed 28 / 7. No confirmed case of a
  later stage beating a correct cand_1 (10 tasks with cand_1 known-correct, all 10 solved). Drop-off: patcher_5 saved
  38, time guard 18, ran without saving 12 (patching stop time 6, FIX limit 4, no eval call 2), early lock 4 (4
  solved), not run 3; patcher_6 saved 26, time guard 31, ran without saving 12 (stop time 9, FIX 3), lock 4 (4
  solved), not run 2. Outputs eval/results/E024-alt-pairs/pool/postmortem/.

## 2026-11-29 E025-fresh-views (user spec, second): six fresh tries, alternating views, consensus-first; pool A/B pushed

- From E024: repairs removed; patcher_1/3/5 the full Target A packet, patcher_2/4/6 the unanchored view (file path,
  imports and class outline blocks, existing test file paths; no TARGET code, no -k, no test text); temperatures
  0.25 / 0.35 / 0.40 / 0.50 / 0.55 / 0.55; early lock on 3 valid candidates with the same normalized diff (no test
  requirement); ranking: group size, all passed, share passed, smallest diff, earliest. locator_a, gates, budgets,
  eval_config and logging unchanged. Checks: test_skills.py 137/137; validate_bundle GO; official compile OK.
- Offline re-rank (no GPU) of saved attempts with E025's lock and ranking: E024 pool 16 -> 18 confirmed (6 picks
  change: auth0-500 and python-storage-1275 gained, 1 known wrong, 3 unknown; range 18-21, 0 confirmed losses);
  E023 pool 20 -> 23 confirmed (range 21-31). Selector effect only: E025's own attempts will differ.
- Pool A/B: kaggle/e023-step4/build.py --arm E025-fresh-views --name e025-pool --tag e025-pool -> ozdogant/e025-pool
  (E025 then E019, same 75 held-out s1+s2 tasks, c4 x1.6, --hours 8). Embedded bundles: E019 identical, E025 only the
  TIME_SCALE default and STATE_ROOT lines. Estimate ~3 h session.

## 2026-11-29 E025-fresh-views pool A/B (ozdogant/e025-pool): E025 17/75 vs E019 22/75, NOISE; stop rule not met

- Same session, same 75 held-out s1+s2 tasks, Kaggle 4x L4, c4 x1.6. E025 17/75, E019 22/75; discordant 15, E025 won
  5 (33%), exact p 0.302, stats-referee NOISE. The stop rule (REAL and < 9.5 h) is not met: the line waits for the user.
- Six runs on these 75 tasks: E023 20 / E019 22 (Step 4), E024 16 / E019 18, E025 17 / E019 22. E019 mean 20.7,
  staged line mean 17.7. E019 swaps 18-22 tasks between its own runs; solved by any E019 run 35, by any staged run 26.
- Time: scorer estimate mean 3.76 min/task (p95 5.04); budget model (cap 5, x1.2, 120 tasks) median 8.58 h, p99
  9.00 h, P(>11 h) 0%: SAFE. 5 tasks hit the cap before the finalizer: 3 were graded on the top-ranked attempt anyway
  (the time gate applies it), 2 had no patch (one with no attempt; one with 3 attempts, none known right, and no run
  has ever solved that task).
- Stages: Target A 71/75 (right file 65). Attempts per task mean 3.5 of 6; patcher_5 entered 44 (16 skipped for
  time), patcher_6 30 (26 skipped). Attempts matching a known fix: full packet 30/147, unanchored view 16/118; by slot
  p1 14/60, p2 9/52, p3 12/54, p4 7/47, p5 4/33, p6 0/19. Reader calls per patcher: median 0 (full), 2 (unanchored).
- Picks: early lock 15 tasks / 11 solved; ranked 55 / 6 (group of 2: 15 / 3; singles decided by all passed 7 / 2,
  earliest 9 / 1, share passed 1 / 0, smaller diff 14 / 0; one valid attempt 9 / 0); no FINAL 5 / 0. Known fix in the
  pool but not picked: 2 (auth0-500: smaller diff beat patcher_1's known fix; kedro-4570: a group of 2 beat three
  different known-fix attempts). Pass@1 (patcher_1) >= 14, Pass@6 >= 17, final 17 (the known-fix check recognises
  14/17 graded solves, so these are lower bounds).
- Failures by final patch: E025 right file 49, wrong files only 7, no patch 2; E019 41 / 9 / 3.
- Outputs eval/results/E025-fresh-views/pool/ (gitignored); analysis/ holds the report, scripts and budget check.

## 2026-11-29 E026-longer-cap (user): E025 with 5.75 min per task; submitted as a probe (ref 59106606)

- One variable: the per-task time limit 5 -> 5.75 min (user: "aim 10h"). eval_config max_time_minutes 5.75 and
  alt_state's gates and TAIL x1.15 (253/167/201/230/247/265 s, TAIL 293 s), so the stages can use the extra time.
  Checks: test_skills.py 137/137, validate_bundle GO (worst case 12.5 h warning), official compile OK,
  harness-validator GO (the scorer's own eval_config loader is not in our files; the wheel handles a decimal cap).
- 12-hour check is an estimate, not measured: E025's pool durations x1.15 through budget_model (cap 5.75, x1.2, 120
  tasks) median 9.86 h, p99 10.34 h, P(>11 h) 0%. The user chose to submit on the estimate (override of the
  measured-durations rule) instead of a pool run first.
- Submitted 13:55 UTC, sha256 ff9837fb8de7, kernel ozdogant/e026-longer-cap-submission v1 (zip sha matches).
  Public score pending. No pool A/B of E026 yet.
- 2026-11-30: public score 0.03 (ref 59106606), the stock-E4B level (E001/E002 0.03); E014 0.10 stays best.

## 2026-11-29 E019 across its three pool runs; selector simulations (no GPU)

- E019 on the same 75 pool tasks: 22 / 18 / 22 (Step 4, E024 and E025 sessions; same bundle 010b872f, same packs and
  settings). Solved in 0/1/2/3 runs: 40 / 15 / 13 / 7; at least once 35; spread of one run about +-5 tasks. Between any
  two runs 18-20 tasks change result; only 7 tasks get the same change in all three runs (a run with no patch counted).
- Picking among the three saved runs (exact, every pick is a graded run): majority vote is right on 15 of 26 tasks with
  a majority (wrong twice: geopandas-3240, cartography-1087). Majority + run1 24, + normal exit and checker OK 25,
  + smallest diff 27 (likely luck: 11 rules tried, inconsistent across run pairs, the opposite of E025). Looser
  agreement (same files / lines / function) neither helps nor hurts. Cross-testing: only 4 of the 42 three-way
  splits have a self-written repro to replay; existing tests pass for wrong candidates too.
- Outputs eval/results/E025-fresh-views/pool/analysis/ (e019-3runs.txt, e019-selector-sim.txt).

## 2026-11-29 E027-e019x3 (user spec): three independent E019 runs per task + select_best; E026 skipped

- The user skipped E026 (no pool run) and retired the staged locator+patcher pipeline (E023-E026).
- E027: SequentialAgent gate_1, run_1, gate_2, run_2, gate_3, run_3, finalizer. Runs are E019 (tools minus
  submit_patch, same analyzer, check-patch, sampling); gates record the previous run, reset the workspace (baseline
  commit, scratch files and every .pytest_cache removed, venvs kept) and start the next run only before 5.5 / 6.5 min
  and with >= 45 tool calls left, else apply the best so far and submit. select_best: valid, drop candidates with
  pytest last-failed entries (all kept if all failed), largest same-change group, clean exit + fresh checker OK,
  earliest. 2-of-2 lock off. eval_config 60 s / 180 calls / 10 min / 210 turns.
- Forced by the harness (explained before building): no submit in a run (submit + text reply ends the task); runs see
  the issue only through {problem_description} (no hints, layout or environment notes; 0/75 pool tasks have hints);
  a run cannot be stopped mid-way; test results come from pytest's cache, checker verdicts from a logging hook.
- Checks: test_skills.py 44/44 ALL OK; validate_bundle GO (worst case 21 h warning); official compile OK. Offline with
  the bundle's own ranking on the three saved E019 runs: 26/75 (pytest-cache signal and last-test signal alike; any
  one step removed -> 25). Budget estimate from the saved runs: median 9.41 h, p99 10.35 h for 120 tasks, SAFE.
- Pool run: kaggle/e027-pool/build.py (new single-arm builder derived from kaggle/e023-step4/build.py) ->
  ozdogant/e027-pool, E027 alone on the same 75 held-out s1+s2 tasks, c4 x1.6.

## 2026-11-29 E027-e019x3 pool run (ozdogant/e027-pool): 23/75, NOISE vs E019; two runner bugs found

- 23/75 (bundle ac571b8c8f9f, session 1.77 h). Ended submitted 71, sandbox_error 4 (context overflow; the whole task and
  its saved candidates are lost). Empty final patch on 12 tasks (11 with all three runs empty; E019 has 3-4 per run).
- Paired vs E019's three saved runs (22 / 18 / 22): discordant 23 / 19 / 17, E027 won 52% / 63% / 53%, exact p
  1.00 / 0.36 / 1.00: NOISE. vs the offline pick (26): only E027 9, only offline 12. E027 solved 5 tasks E019 never did.
- Bug 1: 91 of 220 runs ended right after the code analyzer replied (87 with no change). The analyzer is attached with
  skip_summarization, so its reply is the run's final answer; E019 gets a harness continuation nudge right after it
  (15-16 per run of 75), but inside the chain the nudge never comes and the next gate starts.
- Bug 2: runs never see the harness's first message, so they miss the workspace directory tree. 137 of 220 runs open
  with search_similar_code (E019: 8-14 of 75); the code graph is missing in the pool for 68 of 75 tasks, so the runs
  turn to the analyzer and then end (bug 1). Runs that finished with a summary left a change in 120 of 123.
- Helper steps worked: get_status values passed 221/221, START replies 220/220, no ERROR / repeat / late baseline;
  run_3 skipped once (time). Picks: cand_1 33 (16 solved), cand_2 18 (6), cand_3 9 (1), none 15.
- Time: scorer estimate per task mean 2.86 min, p95 6.09, max 8.13; budget (cap 10, x1.2, 120 tasks) median 6.84 h,
  p99 7.71 h, SAFE (low because runs end early). Report: eval/results/E027-e019x3/pool/analysis/e027-report.txt.
- Decision: pending the user (fix options reported).

## 2026-11-29 E028-e019x3-fix (user): E027 with both runner bugs fixed; pool run pushed

- User chose to fix both E027 bugs before the next pool run. (1) In the runs the code analyzer is attached with
  skip_summarization false, so its answer is a normal tool result and the run goes on (E019 untouched). (2) Each gate
  writes the harness's own 3-level workspace tree to /workspace/.git/x3_layout.txt (never in a patch) and the START line
  tells the run to read it first. The user picked the file over the gate copying the tree: the copy's budget estimate
  was median 10.3-10.9 h, P(>11 h) 3-36%, unsafe; the file's estimate is median 10.00 h, p99 10.93 h, P(>11 h) 0.66%.
- Checks: test_skills.py 54/54 ALL OK (tree identical to the harness's command, never in a diff); validate GO;
  official compile OK with the analyzer setting False in all three runs (True in E027 and E019).
- Pool run: kaggle/e028-pool/build.py -> ozdogant/e028-pool, same 75 held-out s1+s2 tasks, c4 x1.6.

## 2026-11-29 E028-e019x3-fix pool run (ozdogant/e028-pool v1): 19/75, NOISE vs E019 and E027; 15 context overflows

- Bundle 6fd67131c211, 75 held-out s1+s2 tasks, c4 x1.6, session 2.23 h. Ended submitted 58 / sandbox_error 15 /
  time_cap 2; empty final patch 6 (E027: 12).
- Paired: vs E019's saved runs (22 / 18 / 22) discordant 17 / 15 / 23, E028 won 41% / 53% / 43%, p 0.63 / 1.00 /
  0.68; vs E027 (23) discordant 16, E028 won 38%, p 0.45: NOISE. On the 60 tasks without a sandbox error: E028 18,
  E027 21, E019 runs 18 / 17 / 19.
- Both fixes worked: 175 of 193 runs finished with a summary (159 with a change), none ended right after the analyzer;
  179 of 193 runs read /workspace/.git/x3_layout.txt as their first call; first call run_command 184, read_file 9,
  search 0. Helper steps clean (args 198/198, START replies 193/193).
- New loss: all 15 sandbox errors are ContextWindowExceeded (input > 16,385 with 16,384 output tokens requested): run_1
  9 (of 75), run_2 4 (of 63), run_3 2 (of 55); 6 of them threw away saved non-empty candidates. Per run 7.8% (E019
  single runs: 13 in 225, 5.8%); with up to three runs per task and any overflow ending the task, 15 tasks were lost.
  The scorer's compaction starts at 14,336 prompt tokens (it does run inside the runs: 138 summary calls on 46 tasks),
  but with 16,384 output tokens reserved the prompt cannot pass 16,384, so a run has about 2,000 tokens of room; 8-9%
  of steps add more than 2,048 (max 5,397). The last logged prompts before the crashes were 11.3k-14.3k. Output per
  call in 8,450 run requests (E019, E027, E028): median about 200, p99 about 2,900, max 5,001, never cut off.
- Time: scorer estimate per task mean 3.73 min, p95 7.93, max 10.06; budget (cap 10, x1.2, 120 tasks) median 8.81 h,
  p99 9.96 h, SAFE; on the 60 tasks without a crash median 9.37 h, p99 10.50 h, SAFE.
- Report: eval/results/E028-e019x3-fix/pool/analysis/e028-report.txt. Decision: pending the user.

## 2026-11-29 E028 follow-up checks (user): compaction inside the runs, threshold, damage on the 60 tasks

- Only the two fixes differ between E027 and E028 (bundle diff; notebook names only; server info identical; request
  params and tools identical to E019's minus submit_patch). The runs miss the rest of the harness's first message
  (budget, output and read_file limits, instructions 0-5); only the layout was restored.
- Compaction (scorer-fixed, HARNESS_README 7.2: 14,336 tokens, 5 events kept; not settable from a bundle):
  (1) ADK stores the summary as a user-authored event appended after the 5 kept events; include_contents none starts
  a run's view at the latest user/other-agent event, so a run sees only its instruction + summary (2 messages; E019
  8). (2) The events to summarize are all shared-session events since the last summary, seeded with that summary, so
  69 compactions in run_2/run_3 on 33 tasks covered earlier runs (e.g. Rapptz run_2: 18 run_1 events + run_1's
  summary). Bundle options: include_contents default/none only, no callbacks registered; an AgentTool child runner
  has no compaction at all.
- The threshold is a fixed 14,336, not derived from the output limit: with 8,192 output tokens all 138 compactions
  still fire; the crash limit becomes 24,576 input tokens and the 15 crashed requests are estimated at 16.4k-19.4k.
- On the 60 tasks without a crash (only the picked change graded): run_1 solved 11-30, run_2 12-34, run_3 5-31;
  pass@3 18-49. No compaction 9/22, compacted 9/38 (leaked 8/30); E019's runs on the same groups 11/8/9 of 22 and
  7/9/10 of 38: no measurable damage from compaction in this data; E028 18 vs E019 18/17/19 on these 60.
  eval/results/E028-e019x3-fix/pool/analysis/e028-damage.txt. Decision: pending the user.

## 2026-11-29 E028 zero-GPU checks 1-4 (user; no grading run)

- Known-fix matcher (E024/E025: reference fix + graded solving patches, non-test .py lines, spacing ignored) recognises
  59-72% of graded solves from other sources. On the 60 tasks without a crash, other sources only: E028 run_1 8,
  run_2 11, run_3 7 vs E019 runs 13 / 10 / 12; pass@3 14 vs 17 (E019 x3 graded 30); final E028 18 vs offline pick 22.
  Agreement: E028 3-agree 8 (3 solved), 2-agree 12 (4), all different 24 (8); E019 x3 6 (4), 17 (9), 33 (9).
  Leaked summaries show no copying: later-run pairs with a leak agree 11/44, without 25/92.
- Selector signals were real: pytest cache read in 176/176 recorded runs, flags match the last pytest summary the
  run saw (failures 18/18 flagged, passed 31/31 clean), 111 runs never ran pytest; checker counts match the traces
  176/176 (OK 143, FIX 26). Known fix present but not picked: 2 (quantecon-769, reframe-3339).
- run_1 vs plain E019 (75 tasks): tool calls median 10 vs 11-13; right file 73% vs 81-85%; targeted test 27% vs
  65-69%; no test at all 61% vs 20-27%; check-patch 91% vs 89-92%; valid change 89% vs 95-96%.
- Nested runs: E019 runs without compaction stay under 24,576 tokens in 191/225 (85%, estimate). In the harness a
  nested agent's overflow is raised inside the tool call and ToolErrorPlugin returns it as an error result; seen in
  E028 (xgi-517, unyt-551 analyzer overflows, the run went on). eval/results/E028-e019x3-fix/pool/analysis/e028-checks.txt

## 2026-11-29 E029-x3-parity (user): E028 with the runs made like plain E019; pool run pushed

- Three changes to run_1..3 only (user): output limit 16,384 -> 8,192; the harness's first message as E019 gets it
  (budget 5.0 min / 60 calls / 70 turns, limits, instructions 0-5; repository line and instructions 4-5 adapted) in
  the run instructions; the ending runs the targeted test before check-patch. Gates, finalizer, x3_state,
  select_best, analyzer and limits byte-identical to E028.
- Checks: test_skills.py 75/75; validate GO; official compile OK; turn-0 render with the real compile
  (experiments/E029-x3-parity/turn0-diff.txt; the renderer reproduces E019's saved pool request exactly); remaining
  differences listed in notes.md. Budget estimate median 10.00 h, p99 10.93 h, SAFE.
- Pool run: kaggle/e029-pool/build.py -> ozdogant/e029-pool, same 75 held-out s1+s2 tasks, c4 x1.6.

## 2026-11-30 E029-x3-parity pool run (ozdogant/e029-pool v1): 23/75, no overflows, 12 h check UNSAFE

- Score 23/75 (bundle cac0a38247db): vs E019's saved runs 22/18/22 won 53/63/53% of discordant pairs; vs E028 (19)
  10/16; vs E027 (23) 11/22. NOISE. Offline pick on E019's three runs: 26.
- Context overflows 0 (E028 15); one analyzer overflow came back as a tool error. 6 tasks hit the task time cap
  and were lost without a pick (E019 solved them 0/3 each). Full 3-run pool on 55 tasks.
- run_1 now matches E019 on testing: targeted test 73% (E019 65-69%), no test 16% (20-27%), check-patch 99%.
  Known fix run_1 22, run_2 7, run_3 12 (other sources 14/6/11; E019 runs 16/12/15).
- Compaction: 272 on 58 tasks; 108 of the 114 run_2/run_3 compactions cover earlier runs. After every compaction a
  run sees only its instructions and the summary (2 messages; E019 8). Compacted run_1: median 30 calls vs E019's
  15-17; uncompacted: 8 vs 8-9. Leaked run_2 found a known fix on 0 of 24 tasks where run_1 found 8.
- Budget on measured times: median 12.20 h, p99 13.38 h, P(>11 h) 99%, UNSAFE (largest safe cap 6.5 min).
- Files: eval/results/E029-x3-parity/pool/analysis (e029-report.txt, e029-checks.txt, e029-length.txt).
  Decision pending the user.

## 2026-11-30 E029 zero-GPU checks before E030 (user: runs as nested tools)

- Nesting (ADK 1.36.1 + harness plugins, model-free mock experiments/E029-x3-parity/checks/nested_mock.py):
  gate -> run tool -> analyzer tool works. The analyzer's answer does not end the run. An overflow at either
  level comes back to the caller as a tool error and the task goes on. Tool calls inside nested runs count
  against the task limit (180) and model calls against turns (210), via the display plugin that nested runners
  inherit. The skill wrapper walks into agents inside tools. The run gets {problem_description} from the copied
  state.
- Per-run limit: not possible as a hard limit (no per-agent field, the scorer passes no callbacks, AgentTool starts
  the run with ADK's default 500 model calls). Once the task limit is used up, a nested run gets "budget exhausted"
  errors but keeps calling the model until it stops or the time cap. The run's user message is the gate's
  `request` text; the harness first message can only sit in the run's instructions (as in E029).
- Cleanup: the next gate's script always resets the workspace (back to the start commit, new untracked files
  deleted, every .pytest_cache deleted). But record() first saves a dead run's half change as a normal candidate
  ("finished" is always true), and it can win (experiments/E029-x3-parity/checks/overflow_sim.py).
- run_2's low count: no gate_2 or prompt bug (a run's first request is the same in all three runs apart from the
  name), and not caused by run_3 being skipped on the hard tasks (on the 55 tasks with all three runs: 7 vs 12).
  Runs that saw a compaction summary: run_2 0 known fixes of 31 (5 left no source change), run_3 4 of 24; runs
  that never saw one: run_2 7 of 33, run_3 8 of 31. 19 of 32 run_2 first summaries say the fix is done. Example:
  MongoEngine-2858, where run_2 was still reading, the summary described run_1's submitted fix and run_2 stopped
  without editing.
- The 5 wrong "all three agree" tasks: 4 had no compaction at all; E019's own runs made the same change on all 4
  (1-3 of 3) and it was graded wrong elsewhere. dataclasses-json-426: run_1 and run_2 agreed before any summary;
  run_3 edited after seeing one.
- Output tokens (runs, 4,300 requests): max 7,930, p99 2,469, p999 4,154; 1 request >= 6,144, none cut. Estimated
  share of nested runs that would pass the prompt room (E019's 225 runs replayed without compaction): 15% at 8,192
  output, 10% at 6,144, 8% at 4,096.
- auth0-500: not stale. run_1 ran the test file 3 times after its last edit and each time test_all failed because
  the old test asserts the old request parameters, which the right fix changes. Over all of E029 the test filter
  changed 10 picks: kept a known fix 2, dropped one 1 (auth0). Candidates with failed tests are known fixes 9% of
  the time (4/46), without 27% (37/138).
- Files: eval/results/E029-x3-parity/pool/analysis (e029-anomalies.txt, e029-saw-summary.txt,
  e029-leak-effect.txt, e029-test-filter.txt, nested-mock.txt).

## 2026-11-30 E030-x3-nested (user): the three runs nested in the gates; pool run pushed

- User's choices: runs as nested tools (gate -> run -> analyzer); crash flag via crashed_k.py before the reset,
  crashed candidates out of the groups and used only when no finished run left a valid change; runs' output 6,144;
  the 60-call allowance stays an instruction; one fixed request text per run in the gate's instructions. Kept from
  E029: run.md, the ending, the pytest filter, start gates, limits. Added because the nesting needs it: ALREADY_RAN
  when a gate calls its script again after its run left a change.
- Checks: test_skills.py 112/112; checks/nested_flow_mock.py ALL OK (real ADK, harness plugins and counters, the
  bundle's prompts and scripts, scripted model; a flat-chain control does compact); validate GO; official compile
  OK; turn0-diff.txt: the nested run_1 sees E029's run_1 request apart from the user-message prefix and 6,144.
- Budget estimate (E019's runs + measured gate time, start gates): median 9.67 h, p99 10.61 h, SAFE; UNSAFE if runs
  are 10% longer than E019's.
- Pool run: kaggle/e030-pool/build.py -> ozdogant/e030-pool, same 75 held-out s1+s2 tasks, c4 x1.6.

## 2026-11-30 E030-x3-nested pool run (ozdogant/e030-pool v1): 19/75, runs at E019 parity, 12 h check SAFE

- Score 19/75 (bundle 35088e1a3f1d). Discordant pairs won vs E019's saved runs 22/18/22: 6/15, 6/11, 9/21; vs E029
  (23) 6/16; vs E028 (19) 9/18. NOISE (every exact p >= 0.45). Offline pick on E019's three runs: 26 (E030 won 3/13,
  p 0.09).
- No task lost to an overflow (0 sandbox errors), 0 time caps. Runs that overflowed and came back to their gate as a
  tool error: run_1 9, run_2 9, run_3 7 (25 of 219, 11%). All 25 crash flags match a real overflow in the trace;
  none was set on a normal result. Each gate called its run exactly once; no ALREADY_RAN.
- Isolation held: each run's first request has only its fixed START text (75/72/72), all 3,044 run requests have
  one user message, no compaction requests anywhere.
- New failure: in 4 tasks a gate called submit_patch after its run returned a normal summary (gate_1 3, gate_3 1),
  which ended the task with no pick (0 solved; E029 solved 2 of these).
- Each run alone vs plain E019 (r1/r2/r3): median calls 12/13/12 vs 12/11/13; median scorer min 1.07/1.21/1.07 vs
  1.02/0.99/1.07; non-empty fix 91/89/92% vs 95/96/96%; right file 72/74/76% vs 85/81/84%; targeted test 65/61/65%
  vs 69/68/65%; no test 23/26/19% vs 21/20/27%; known fix (other sources) 17/15/16 vs 16/13/17. E029's runs on
  the same matcher: 14/6/11. pass@3 by known fix 24 (E019 x3 24, E029 17).
- Full 3-candidate pools 71 (all three finished without an overflow: 54). Agreement among finished candidates:
  all 3 agree 9 (solved 7), 2 agree 11 (3), all 3 different 27 (8), 2 different 15 (1), 1 candidate 6 (0), none 3
  (0), ended early 4 (0). Known fix among the candidates but not picked: 7 (earliest-run tiebreak 4, a wrong pair
  outvoted a lone fix 1, test filter dropped a known-fix pair 1, a matcher false positive 1). No crashed candidate
  was a known fix, so the crash rule cost nothing.
- Budget on measured times: mean 4.07 scorer min per task; cap 10, x1.2, 120 tasks: median 9.76 h, p99 10.60 h,
  P(>11 h) 0.03%, SAFE.
- Files: eval/results/E030-x3-nested/pool/analysis (e030-report.txt, e030-gates.txt, e030-budget-check.txt).
  Decision pending the user.

## 2026-11-30 E030 CPU checks: exact grading of every run change, right-file audit, LoRA per agent

- Exact grading (ozdogant/e030-grade v2, Kaggle CPU, packs s1+s2, official Evaluator with the saved patch in place of
  the agent, 2 passes): 176 unique non-empty changes; both passes agree on all 176; the 72 final patches reproduce
  the pool labels 72/72. Each run alone: run_1 19, run_2 20, run_3 20 (E019's runs 22/18/22). Crashed runs: 0 of 25
  solve. pass@3 27 (E019 x3 35; only E030 2, only E019 10, exact p 0.039). Picked 19 of the 27; missed 8: earliest-
  run tiebreak among single changes 5, gate submit_patch 1, test filter 1, a wrong pair outvoted 1.
- The three E030 runs solve the same tasks more often than E019's three: tasks solved by exactly 1/2/3 runs 5/12/10
  (E019 15/13/7); run pairs where only one solves 34 (E019 56). With one solve rate per task and independent runs,
  either would expect pass@3 29.7. E019's three runs used identical settings (vLLM 0.19.1, same limits, same
  scorer_env), but separate sessions on different days; E030's runs share one session.
- Novel solves (solved change equal to no other source), graded: E030 runs 2/5/5, E019 runs 6/5/5.
- Right file (runs without overflow): 77% vs E019 85%; per task E030 lower on 19, higher on 7. About half is runs
  that left no change (13/194 vs 6/212; 8 of E030's had every edit fail and still ended with a fix summary, E019 4);
  the rest is the wrong file (never opened a right file 27 vs 19, opened it and edited elsewhere 8 vs 6). The first
  call is the layout cat in 97% of E030 runs; the first file opened is a right file 60% vs 67%; searching before
  the first edit 42% vs 42%; analyzer called 9% vs 14% (named a right file 9/18 vs 15/29). Graded per-run scores do
  not show the gap (mean 19.7 vs 20.7). Logs cannot say which first-message difference causes it.
- LoRA per agent (code): each agent's YAML takes `adapter:`; an agent without one gets the base model
  (adk_submission/resolvers/models.py:46-79, swegemma/harness/agent_runner.py:64-86 and 625; vLLM gets
  --enable-lora --max-loras N --lora-modules for every adapter, adk_submission/server.py:781-797). E018 (root on
  main_lora, analyzer on base) was scored on Kaggle (0.05). Base-model speed with LoRA enabled not measured.
- Files: eval/results/E030-x3-nested/grade (labels.jsonl, e030-grade.tgz), pool/analysis (e030-grade-report.txt,
  e030-rightfile.txt).

## 2026-11-30 E030 zero-GPU audit: are the three runs clones? E031 levers (code checks)

- The 10 tasks E019 solved and no E030 run did: E019 solved 8 of them in only 1 of 3 runs (its other runs missed
  the same way). E030's 30 runs there: right file but wrong change 17, wrong file 8 (dapr-692 3x global_settings.py,
  kedro-4570 3x node.py, websocket-929 2x _http.py), every edit failed 3, overflow 2.
- Run-to-run likeness is the same as E019's: all three runs open the same first code file 54/72 tasks (E019 55/75),
  pairs 83% vs 80%; same first three files 18 vs 18; same final change 9 vs 7 tasks; the first thinking texts of
  run_1 and run_2 share a shorter opening (median 40 characters vs 93). The pass@3 gap is in outcomes only (single-
  run solves 5 vs 15). vLLM: seed=0 (engine default) and prefix caching on in all four runs (E019 x3, E030); no
  request carries a seed.
- Levers (code): per-run temperature/top_p/top_k work (no scorer limit on them, swegemma/config.py:59-67; ADK
  passes top_k, lite_llm.py:1950-1964; LiteLLM 1.82.4 as on Kaggle sends top_k to vLLM, tested against a fake
  server); a per-request seed cannot be set from the bundle. Distinct START texts per run: plain text, no limit.
  Repository name: not in session state (only problem_description and hints, agent_runner.py:676-680) and no tool
  returns it; a gate script could read it from the repo's own files (pool snapshots: exact owner/name 184/192,
  different 7, none 1). Failed-edit empty runs: 7 of 8 called check-patch after the last edit and got "empty diff"
  + FIX, then ended with a fix summary; all 35 failed edits were "old_string not found", the same long old_string
  repeated 4-5 times. LoRA latency: serving_check.py times base vs adapter on one LoRA-enabled server (116 vs 90
  tok/s, Oct), never a server without LoRA; needs a GPU session to answer.
- Files: eval/results/E030-x3-nested/pool/analysis (e030-clones.txt, repo_name_probe.py).

## 2026-11-30 Results by temperature from earlier experiments (logs only)

- Only the staged line (E023, E024, E025) ran tries at several temperatures on the 75 pool tasks; every E019-style
  full run (E019, E027-E030) used 0.2. Tries matched against known fixes (reference + every graded solve incl. the
  E030 CPU grading). Per try, known-fix rate by temperature (fresh tries): 0.0 26%, 0.25 27%, 0.30 23%, 0.35 21%,
  0.40 16%, 0.50 19%, 0.55 18%, 0.70 13%, 0.80 22%. Temperature is mixed with view, target and slot order (later
  slots run on the tasks without an early lock), so no row is a clean temperature test.
- Closest clean pairs: E023 patcher_5 (0.8) vs patcher_1 (0.0), same Target A, same 37 tasks: 12 vs 17 known fixes,
  0.8 added 1 task. E024 patcher_5 (0.8, path+tests view) vs patcher_1 (0.0, full packet) on 30 tasks: 7 vs 5, added 5.
- Higher temperature makes tries less alike: same change in pairs of tries above 0.45 10-14%, at 0.45 or below
  20-28%. Tasks with a known fix only from tries above 0.45: E023 2, E024 5, E025 3 (only from tries at or below
  0.45: 10, 2, 9). Final graded scores of the staged line 20/16/17 vs E019 22/18/22 in the same sessions.
- File: eval/results/E030-x3-nested/pool/analysis/temps-report.txt.


## 2026-11-30 Step 4 frozen as E031; zero-shot verifier benchmark packaged for Colab (no GPU run)

- E031-step4-freeze (user): E030 with no submit_patch in gate_1..3 (only the finalizer submits; gate step 5 and the
  gate script's early-finish and locked outputs no longer name submit_patch, SUBMIT -> FINISHED_EARLY) and the
  user's edit-recovery line verbatim in run.md after the "not found" line. Temperatures 0.2/0.2/0.2; every other
  bundle file byte-identical to E030. test_skills 128/128, nested_flow_mock normal + early ALL OK, validate GO,
  official compile OK; budget estimate SAFE (gate-ended tasks raised to the p90 of full tasks: median 10.16 h,
  P(>11 h) 0.97%). Commit 2f2be4a. No GPU run (no Kaggle GPU quota).
- Verifier benchmark (kaggle/colab/verifier-zs/build_bench.py, CPU): E030 and 3x E019 on the 75 pool tasks, Stage 1 =
  the frozen select_best (E031 x3_state.rank). Reproduced: E030 19/75 as run (all 70 FINAL winners re-picked); with
  crossgl__crosstl-95's gate bug excluded 20/75 (select_best picks run_1, a solve; the other 3 gate-ended tasks had
  one run). E019 x3 26/75 with or without the crashed rule (13 sandbox-error runs). Splits (tasks; Stage 1 solved ->
  oracle inside the split): E030 tie2 19 (4 -> 5), tie3 13 (4 -> 8), 2v1 6 (3 -> 4), ceiling ties-only 25, ties+2v1
  26; E019 x3 tie2 13 (3 -> 4), tie3 24 (6 -> 9), 2v1 11 (4 -> 5), ceiling 30 / 31. Pass@3 solves out of the
  verifier's reach (Stage 1 drops them): E030 1 (test filter), E019 4 (3 touched a test file, 1 test filter).
- Prompts: V1 = issue (no pool task has hints), files, diff -U8 from the snapshot (209/209 applied), enclosing
  function/class after the change (80 lines cap, 6 per candidate); V2 = V1 + the candidate's own pytest/unittest
  commands, exit codes, last 15 lines (last 4 runs). No thinking, summaries, reads or run names (checked: 0 blocks).
  Pairwise prompt tokens (Gemma tokenizer, 160 pairs): V1 p50 2,133, p90 3,261, p99 6,877, max 8,313; V2 p50 2,450,
  p90 3,703, p99 7,321, max 8,738.
- Scorer (verifier_zs.py): exact QAT E4B on vLLM 0.19.1, image/audio limits 0, both orders per pair, P(A) from the
  next-token logprobs after a forced "Answer: Candidate", 3-way by summed win probability; thinking off vs a 1,024
  budget. CPU checks: a perfect fake judge reaches the oracle (25/26, 30/31), an always-A judge gives Stage 1 exactly
  (orders cancel), full code path against a vLLM stand-in OK. Inputs: private datasets ozdogant/verifier-zs-in and
  ozdogant/b-r2-colab-cells (verifier-zs.json); runner ozdogant/verifier-zs-colab; output ozdogant/verifier-zs-out.


## 2026-11-30 Zero-shot verifier on Colab (1x L4): results

- Run: Colab, output ozdogant/verifier-zs-out (2026-11-30 20:04 UTC), saved to data/verifier/zs-out-1 (report.json,
  pairs-*.jsonl, run.log; check.txt = independent recompute from the pair files, all 16 task scores match). Inputs
  byte-identical to commit b3c19ca (bench.jsonl, verifier_zs.py). vLLM up 270 s, template check OK, 0 prompts too
  long, all four settings finished (thinking off 102 / 122 s, 1,024-token thinking 513 / 562 s for 320 prompts).
- Pair level (160 pairs, 42 where exactly one candidate solves): right V1 off 25/42 (p 0.28), V2 off 26/42 (p 0.16),
  V1 thinking 29/42 (p 0.02), V2 thinking 32/42 (p 0.001). Same winner in both orders: off 96 / 95 of 160, thinking
  125 / 121. Thinking off prefers the first candidate (A chosen 184 / 200 of 320). With thinking, 72 / 102 of 320
  thoughts ended on their own (median 825 / 860 tokens); the rest were cut at 1,024.
- Task level vs Stage 1 (E019 x3 26/75, E030 20/75 with the gate bug excluded), wins/losses over both pools:
  ties-only (headroom 9): V1 off +6 -5, V1 thinking +5 -3, V2 off +5 -4, V2 thinking +5 -4; ties+2v1 (headroom 11):
  V1 off +7 -7, V1 thinking +6 -4, V2 off +6 -7, V2 thinking +7 -5. Best totals: V1 thinking ties+2v1 E019 27 / E030
  21; V2 thinking ties+2v1 26 / 22. E030 gains in every setting (+1 to +3); E019 x3 is -3 to +1. Two greedy calls
  per pair (no probabilities, as a judge inside the bundle would answer) give the same totals within 1 task.
- Same in all four settings: wins dissect.cstruct-88, jupyterlab_server-388, scrapy-6671 (E030), websocket-client-929
  (E019); losses dataclasses-json-426 (E030), redis-py-3264, softlayer-python-2188 (E019).
- Verdict: the judge itself is better than a coin flip only with thinking (76% on decisive pairs with V2), but on
  tasks it nets +1 to +2 of 9-11 reachable, 12 or fewer discordant tasks at <= 62% won: NOISE by the referee rule.
  Not measured: in-agent time per tie (6 calls of up to 1,024 thinking tokens for a 3-way tie) and a larger budget.


## 2026-11-30 Verifier suite Phase 1 (CPU): Stage 0 diagnostics, Notebook 1 built, NB2/NB3 data audit

- Code: kaggle/colab/verifier-zs/ vmetrics.py (the four numbers for every experiment: decisive pairs x/42, order-swap
  consistency x/160, whole-task +W -L with discrete answers and Stage 1 kept on any flip, sequential latency from a
  fit of 4,355 E030 scorer requests: 0.31 s + 0.011 s/1k prompt + 17.33 s/1k generated, ~58 tok/s), exp0_diagnostics.py
  (-> data/verifier/exp0/report.txt, h0c-cases.md), nb1_ablations.py + nb1_build.py + nb1_mock_check.py, nb23_audit.py
  (-> data/verifier/nb23-audit.txt). vmetrics reproduces the first run's 25/29/26/32 of 42 and 96/125/95/121 of 160.
- H0a, strict agreement on the saved zero-shot run (ties+2v1, E019x3 / E030 vs Stage 1 26 / 20): V2 thinking 1,024
  27 (+2 -1) / 23 (+4 -1); V1 thinking 28 (+3 -1) / 22 (+3 -1); thinking off 24-25 / 20-21 (net -1 to 0). Losses
  fall from 5-7 (averaged probabilities) to 2-3. Thoughts that finished were right on 82-95% of decisive-pair calls vs
  63-68% when cut at 1,024 (only 72 / 102 of 320 finished). Latency (estimate): tie2 / 2v1 2 calls ~35 s, tie3 6 calls
  ~104 s; +52 to +90 min per 120 tasks with thinking, against E031's estimated p99 of 11.0 h.
- H0b: 5 solving changes out of reach. E030 python-storage-1275: both solving runs failed 2 existing tests
  (test_list_blobs_w_defaults / _w_explicit, old behaviour) and the failed-test filter dropped them. E019x3:
  apiflask-659 (filter); pyzx-150, dataclasses-json-426, cartography-1087: the runs wrote test files (test_bug.py,
  test_qasmparser_reset.py, tests/.../test_iam.py) that submit_patch strips before grading
  (tools/execution.py strip_protected_files_from_patch), but Stage 1 marks the whole change invalid. Rules: (A) invalid
  only when every changed file is a test file; (B) failed-test filter off or as a tiebreak after group size. Stage 1 /
  ceiling ties-only / ceiling ties+2v1: frozen E030 20/25/26, E019x3 26/30/31; A only 20/25/26, 26/32/34; B tiebreak
  21/26/27 (+1 storage), 26/31/32; B off 21/26/27, 25/31/32 (-1 huggingface_hub-2683); A + B tiebreak 21/26/27,
  26/33/35 (every E019 solve reachable; tie3 E030 13 -> 27, E019 24 -> 35, so more verifier calls). Tuned on the
  same 75 tasks.
- H0c (pool tasks; the zero-shot run kept no thought text, so read from the patches and scores):
  dataclasses-json-426 (E030 tie2): picked a no-op (catch and re-raise) at the decoder call named in the traceback
  over removing the broad except/fallback that swallowed the error. redis-py-3264 (E019 tie3): picked a special
  branch for the single a=b case that returns the raw string (drops the int conversion) over a one-condition fix.
  softlayer-python-2188 (E019 tie3): without thinking picked rewrites that break --types and swap the command class
  (their own test run fails, exit 1); with thinking V2 named A in both orders (position), which the strict rule turns
  into a flip. Pattern: symptom location over root cause, no tracing of other inputs, own failing tests ignored,
  every thought cut at 1,024. Checklist for 1C written from this (nb1_ablations.RUBRIC); 1C is reported with and
  without these 3 tasks.
- Notebook 1 (not run): 1A pairwise V2 thinking 2,560 (320 calls); 1B listwise V2 2,560 (172 calls, 74 run: the
  2-candidate listwise prompt is byte-identical to the pairwise one, so those come from 1A); 1C stronger format +
  checklist (fixed rule: higher net ties+2v1 over both pools, then decisive accuracy, then listwise). Raw calls with
  thought text, checkpoint upload after each experiment, RESUME switch. Mock check 46/46 ALL OK (prompts, perfect
  judge = oracle and always-A = Stage 1 in every format/mode/pool, 1B reuse, resume, full path on a vLLM stand-in).
  Published: ozdogant/verifier-nb1-in, ozdogant/b-r2-colab-cells (nb1-zeroshot-ablations.json), runner
  ozdogant/nb1-zeroshot-ablations-colab; output ozdogant/verifier-nb1-out. Estimate ~1 h on one L4.
- NB2/NB3 audit (holdout: the 75 pool ids and their 72 repos, eval 87 + dev 31 ids and their 4 repos, by repo name):
  clean pairs (distinct normalised changes) E4B plain x E4B plain 4 (4 tasks); E4B plain+hinted+replay winners x E4B
  plain losers 83 (66 tasks), x all E4B losers 131; teacher winners x E4B plain losers 57 (40 tasks), x all E4B 92
  (41); everything 217 pairs on 86 tasks / 74 repos. 0 kept tasks touch the holdout. Snapshots for the prompts: 49 of
  the 86 tasks in local packs. (data/verifier/nb23-audit-x-packs.txt is from a check of the local x packs, which turned
  out unrelated to the 75: ignore it.)
- Trainer (training/sft/train_lora.py via kaggle/colab/trainer_build.py) and adk_submission/server.py: rank 16 is
  the default (--rank 8 works), all text attention + MLP layers, trained on the QAT weights decompressed to bf16;
  the server reads r from adapter_config.json and sets --max-lora-rank to 8 or 16. Loss is on labelled tokens only,
  so answer-letter-only loss needs only a verifier row builder (none exists). Not there yet: half-epoch adapters
  (only per epoch; --save-every overwrites one folder and is not uploaded) and a temperature-0 repeat check in the
  serving gate (it checks load, parity and an agent behaviour probe).


## 2026-12-01 Notebook 1 results (ozdogant/verifier-nb1-out); Notebooks 2/3 built (LoRA verifier)

- Notebook 1 (Colab 1x L4, outputs data/verifier/nb1-out-1/verifier-nb1-out/): (1) decisive / (2) consistent / (3)
  ties+2v1 E019x3, E030 vs Stage 1 26, 20 / (4) added min per 120 tasks E019x3 / E030 (estimate):
  baseline pair 1,024: 32/42, 121/160, 27 (+2 -1), 23 (+4 -1), +88 / 57.
  1A pair 2,560: 31/42, 117/160, 27 (+3 -2), 20 (+2 -2), +125 / 76; thoughts finished 310/320 (was 102/320).
  1B list 2,560: 32/42, 105/160, 27 (+3 -2), 20 (+2 -2), +66 / 50.
  1C list 2,560 + checklist (format by the fixed rule: net equal, decisive 31 vs 32 -> list): 29/42, 112/160,
  27 (+3 -2), 22 (+3 -1), +77 / 56; without the 3 H0c tasks E019x3 +3 -2, E030 +3 -0.
  None beats the 1,024 baseline on (3). Longer thinking finished almost every thought, but finished-thought accuracy fell
  from 82% (18/22) to 74% (59/80): at 1,024 the thoughts that finished were the easy cases. Listwise costs ~40% less
  time than pairwise at the same budget with the same (3).
- Notebooks 2/3 (user spec: answer-letter-only loss, r <= 16, half-epoch checkpoints, every checkpoint scored in vLLM
  0.19.1 on the QAT weights with a temperature-0 check). nb23_rows.py: pairwise V2 prompt, thinking off, both orders
  per pair, label = the letter token only. nb2 = E4B winners (plain/hinted/replay) x E4B losers: 262 rows (131 pairs, 66
  tasks, 61 repos; median 2,700 tokens, max 11,751). nb3 = teacher winners x the same E4B losers: 184 rows (92 pairs,
  41 tasks); 21 tasks in both. Holdout 0. Snapshots: local packs, else GitHub at base_commit (19 + 37 tasks); 352/352
  candidates applied. train_lora.py --half-epochs (adapter-e0.5, e1, e1.5, e2). nb23_eval.py: base + every adapter on
  the 320 V2 pairwise calls (verifier_zs.Judge.p_a with a LoRARequest), four numbers, repeat check (32 prompts scored
  twice; 4 greedy 256-token generations twice), adapter-used check vs base, base vs the saved zero-shot thinking-off run.
  Settings: 2 epochs, lr 1e-4, r16, alpha 16, grad-accum 8 (LoRA v2's). Mock check 37/37 ALL OK (rows, trainer
  half-epoch + kill/resume equality, the run cell end to end with stand-ins incl. device fallback and resume).
  Published ozdogant/verifier-nb23-in and ozdogant/b-r2-colab-cells (nb23-verifier-lora.json); outputs
  ozdogant/verifier-nb2-out / verifier-nb3-out. Paste cell: kaggle/colab/verifier-zs/nb23-paste.py (same runtime).


## 2026-12-01 Notebook 2 results (ozdogant/verifier-nb2-out): LoRA verifier on E4B winner/loser pairs

- Run (Colab 1x L4, same runtime as Notebook 1): train_lora --device single, 66 steps, 38 min, peak 15.7 GiB; loss
  1.04 (steps 0-5) -> 0.49 (12-17) -> 0.39 (30-35) -> 0.24 (60-65). Scoring in vLLM 0.19.1 on the QAT weights with
  enable_lora (max rank 16): 121 s per 320 calls base, 143 s with an adapter. Outputs data/verifier/nb2-out-1/.
- Four numbers (thinking off; (3) ties-only and ties+2v1, E019x3 / E030 vs Stage 1 26 / 20; (4) +2 / +1 min per 120
  tasks for every tag, estimate without LoRA overhead):
  base 26/42, 95/160; 25 (+1 -2) / 21 (+2 -1); 24 (+1 -3) / 21 (+2 -1). Same pick as the saved zero-shot run 320/320.
  e0.5 32/42, 119/160; 26 (+1 -1) / 22 (+3 -1); 25 (+2 -3) / 21 (+3 -2).
  e1   31/42, 119/160; 25 (+0 -1) / 22 (+3 -1); 24 (+1 -3) / 22 (+4 -2).
  e1.5 30/42, 119/160; 25 (+0 -1) / 22 (+3 -1); 24 (+1 -3) / 21 (+3 -2).
  e2   30/42, 118/160; 25 (+0 -1) / 21 (+2 -1); 24 (+1 -3) / 20 (+2 -2).
  Decisive pairs, paired: e0.5 vs base 6-0 (sign test p 0.031); e0.5 vs zero-shot thinking 1,024 4-4 (32 = 32), right
  on different pairs (both 28, either 36 of 42). Ties-only e0.5 = thinking 1,024 on (3) (E019x3 +1 -1, E030 +3 -1).
  Most adapter losses are 2v1 overrides (e0.5: E019x3 2v1 +1 -2, E030 2v1 +0 -1). Mean P(A) 0.61 base -> 0.51 e0.5
  (position preference gone; consistency 95 -> 119). Held-out accuracy peaks at half an epoch while training loss keeps
  falling. Checkpoint chosen after seeing these 75 tasks: optimistic.
- Checks: adapter applied (73-90 of 320 picks changed vs base, mean |logprob(A) change| 1.1). Temperature 0: same
  pick on 32/32 repeats for every tag, but logprobs moved up to 0.36 (base) / 0.12-0.22 (adapters) and 256-token
  greedy generations matched 3/4 (base), 2/4 (e0.5, e1), 1/4 (e1.5, e2): not bit-exact. vLLM warns that it ignores the
  vision-tower modules for LoRA (the adapter has none). Notebook 3 (teacher winners) not run yet.


## 2026-12-01 Rule A isolation and the NB2 -> thinking cascade (CPU, saved outputs; diagnostics on the same 75 tasks)

- kaggle/colab/verifier-zs/diag_ruleA_cascade.py -> data/verifier/diag-ruleA-cascade.txt.
- Rule A alone (invalid only when every changed file is a test file; failed-test filter still drops): E030 Stage 1
  20 (= frozen), ceilings 25 / 26 (= frozen), splits tie2 17 tie3 15 2v1 6 (frozen 19 / 13 / 6), pairwise calls ties
  124 (frozen 116). E019x3 Stage 1 26 (= frozen), ceilings 32 / 34 (frozen 30 / 31), splits 10 / 27 / 13 (frozen
  13 / 24 / 11), calls ties 182 (frozen 170). A + B tiebreak: E030 21 (+1 python-storage-1275), 26 / 27, calls 192;
  E019x3 26, 33 / 35, calls 234.
- Cascade (NB2 e0.5 decides a pair when its two orders name the same candidate; else the saved zero-shot V2 thinking
  1,024 calls for that pair; strict task rule): NB2 orders agree on 117 of 160 pairs by discrete pick (43 flips: tie2 7,
  tie3 33, 2v1 3). Decisive 30/42 (NB2 alone 32, thinking alone 32), consistency 144/160. Ties only: E019x3 25 (+1 -2),
  E030 23 (+4 -1) = net +2 (each alone +2); ties + 2v1: E019x3 24 (+2 -4), E030 23 (+5 -2). Added time (estimate) ties
  only +23 / +17 min per 120 tasks (E019x3 / E030) vs thinking alone +78 / +52 and NB2 alone +2 / +1.
- LoRA speed-check cell (kaggle/colab/verifier-zs/lora_speed_build.py -> b-r2-colab-cells lora-speed-check.json):
  server A = E031 bundle via agent_eval.vllm_server, server B = same + adapters/main_lora (NB2 e0.5) -> --enable-lora
  --max-lora-rank 16; base-model requests, 4 concurrent, 2,000-token prompts, 512 forced output tokens, 1 warm-up + 5
  rounds. Projection uses the measured model-call share of E030 task time: 7.57 of 8.05 h = 94.0%.
- Notebook 4 built (user spec 2026-12-01): nb4_rows.py on nebius/SWE-rebench-openhands-trajectories (67,074 runs,
  Qwen3-Coder-480B / OpenHands, cc-by-4.0; data/nebius/, plus nebius/SWE-rebench task records for issue text and base
  commits). Filters: not submit 6,335, holdout id or repository 4,067 (pool 72 repos + dev/eval 4, by name), no
  non-test .py change after removing test files 677, empty 42 -> 55,953 runs on 5,802 issues; 1,363 issues with a
  winner and a loser; cap 3 pairs per issue ranked same-source-file first, then a loser passing its own generated
  tests -> 4,000 pairs; rendered on GitHub shallow checkouts at base_commit (1,355/1,363 issues, 5,706/5,707 patches
  applied; 8 fetch failures); test evidence from the runs' execute_bash pytest/unittest calls (OpenHands workspace
  path shown as /workspace). Rows > 16,000 tokens dropped (490 pairs): 3,487 pairs / 6,974 rows, 1,268 issues, 711
  repos, holdout 0. Rows are long: median 9,483 tokens (Notebook 2 2,700; benchmark p99 7.3k); per candidate test
  output ~1,470, diff ~950, code ~1,020 tokens; 46% of candidates carry a root-level .py script the agent left.
  Training time at Notebook 2's measured speed with the smoke length curve: ~244 pairs per 3 h epoch (all 3,487: ~39 h);
  pairs with both rows <= 8,000 tokens: 1,195 (6.9 h per epoch, ~490 per 3 h).
  Cell (nb4_build.py -> b-r2-colab-cells nb4-lora-nebius.json; inputs ozdogant/verifier-nb4-in; output
  verifier-nb4-out): NB4_PAIRS (default 240), NB4_MAX_ROW_TOKENS (16,000; 8,000 = benchmark range), 1 epoch, adapters
  at 0.25 / 0.5 / 1, NB4_MAX_TRAIN_HOURS 3.2 (deadline), optional NB4_PHASE2 (0.5 epoch = 17 steps on the 262 NB2 rows
  from the last adapter), then nb23_eval on every adapter. Mock nb4_mock_check.py 24/24 ALL OK (incl. Kaggle unpacking
  the .gz on upload: found after publishing, cell fixed and republished).
