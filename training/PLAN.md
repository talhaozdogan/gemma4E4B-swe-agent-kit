# Training plan (E4B only)

Order: native teacher data → E4B LoRA fine-tuning → gates → (if it wins) on-policy distillation from the 31B or RL.
Data freeze Nov 12; fine-tuning checkpoint Nov 15; last training candidate ~Nov 24.

## 1. Data (teacher-runner, then data-engineer)

- Pilot (`/teacher-pilot`): DeepSeek V4 Flash, Qwen3-Coder-480B, Gemma 4 31B; 30 dev-set tasks × 3 samples (to choose a
  teacher; pilot trajectories are not training data).
- Full run with the winner (or a mix) on a rented CPU VM: ~10k attempts over the training pool (converted
  SWE-rebench / SWE-smith tasks + validated synthetic bugs; no dev tasks). Estimate with
  `tools/teacher_cost.py` and get the user's OK first.
- Keep resolved, minimal-diff runs within the E4B call cap; render in the Gemma chat format; ≤ 32k tokens;
  mask errored tool turns; exclude every dev task (eval/eval.txt, eval/dev.txt); dataset card with provenance.
- Ablation only: converted CoderForge / nebius trajectories (see data-engineer). Ships only if it wins.

## 2. E4B LoRA fine-tuning (trainer)

- Base: Gemma 4 E4B instruct bf16 (or a QAT-trained bf16 checkpoint if published).
- LoRA r=16, alpha=16 to start; lr ~1e-4; assistant-only loss; errored-turn masking; short-first curriculum;
  thinking off (matched to deployment). Ablate attention-only vs attention+MLP.
- Kaggle L4x4: internet off (ship wheels as a dataset), 12 h sessions, checkpoint and chain sessions.
- Standard PEFT safetensors. If Unsloth is used, gate 1 must prove vLLM applies the adapter.

## 3. Gates

- Gate 1 (`/serving-gate`): exact `gemma-4-e4b-it-qat-w4a16-ct` with the competition vLLM; greedy output differs
  from base; 28k-token prompt completes; KV cache, startup, tokens/s recorded.
- Gate 2 (`/run-eval` + stats-referee): paired eval set, 2 seeds; ≥ 8 discordant pairs and ≥ 75% won.

## 4. Nov 15 checkpoint

If fine-tuned E4B doesn't beat prompt-only E4B: change the data recipe first (teacher, filters, budget matching,
mixing in Gemma's own resolved runs) before trying distillation or RL.

## 5. Beyond fine-tuning (only if step 2 wins)

- On-policy distillation from the 31B: confirm tokenizers match (`tools/compare_tokenizers.py`; model card lists
  262k vocab for all sizes). E4B samples in the real harness; the 31B scores each student token (vLLM prompt
  logprobs); minimise per-token reverse KL. Needs the 31B served next to training: Kaggle L4x4 (tight) or a
  rented H100.
- RL: GRPO-style with an execution reward, timeouts penalised like failures; rollouts are minutes long, so keep
  the task set small and start from the fine-tuned adapter.

## 6. Training pool build (proposed 2026-10-31; needs the user's OK before any spend)

Source: SWE-rebench (https://huggingface.co/datasets/nebius/SWE-rebench, cc-by-4.0, checked 2026-10-31): ~21k
task instances from 3,400+ Python repos (2014 to 2025-04), `filtered` split ~6.5k. Fields match our tasks.jsonl
(instance_id, repo, base_commit, patch, test_patch, problem_statement, hints_text, created_at) plus FAIL_TO_PASS,
PASS_TO_PASS, install_config (python version, install and test commands), requirements (pip freeze), docker image.

1. Select: filtered split; exclude fastapi, rich, requests, httpx entirely (no dev/eval leakage); gold patch of 1-2
   source files and at most ~60 changed lines (E4B's reach and the 40-call budget); test_patch present.
2. Convert: git archive at base_commit -> snapshots/<id>.tgz; tasks.jsonl row in the competition schema.
3. Environment: per-task venv from `requirements` with uv, on install_config's Python (uv can install it); no
   Docker needed. Validate like calibration: gold patch resolves, empty patch fails, through swegemma's own
   verification. Keep only valid tasks.
4. Run: Kaggle CPU notebooks (internet on, no GPU quota): the teacher over API, ~8 tasks in parallel per session.
   Rough estimate: 10k attempts x ~2 min / 8 = ~40 h, i.e. 4 sessions; API cost per the smoke test ~$0.01 per
   flash attempt (~$100 for 10k; check with tools/teacher_cost.py first).
Sizing (filtered split, 2026-10-31): 6,542 rows / 1,790 repos; after excluding our 4 repos and keeping 1-2 files,
<= 60 changed lines and a test_patch: 4,159 tasks / 1,414 repos (Python 3.9: 2,649; 3.8+: ~3,080; 2023-25: 1,626).
Cap per repo (~10; sqlglot alone has 167) for diversity. ~3k tasks x 3 samples covers the 10k-attempt plan.
Open: does a uv venv on the task's Python reproduce SWE-rebench's environment often enough? Measure the gold/empty
validity rate on 50 tasks before scaling.

### 6a. Validity measurements (Kaggle CPU kernel ozdogant/pool-validity, scorer-like 3.13 sandboxes)

Built with `tools/scorer_env.py` (Python 3.13 like the scorer, deps as of the task date) rather than the task's own
Python: training rollouts should see the same sandbox as the hidden tasks, and the hidden tasks are 3.13-valid.
- v2 (2026-10-31, 50 sampled one per repo, seed 0, all years): 49 converted (1 commit no longer fetchable).
  VALID 11/49; empty resolved 0/49. 28 deps environments failed to install. 10 of the 21 with a working environment
  failed gold anyway: repo code broken on 3.13 (dataclass/typing changes, `assertRaisesRegexp` removed), an
  external binary (cmdstan), a Django test DB, a missing pytest-plugin fixture, `typing_extensions` too old.
  By year: 2021 and older 0/22, 2022 2/3, 2023 7/14, 2024 2/7, 2025 0/3. Every failure is Python 3.13 vs old
  code or pins; nothing points at the conversion itself.
- Consequence: restrict to 2022+ (2,109 tasks / 776 repos; 1,762 with a 10-per-repo cap). At v2's 2022+ rate (~40%)
  that is ~700 valid tasks, enough for a pilot and probably for the first SFT set (3 samples each ~2,100 attempts).
- v3 (pushed 2026-10-31 10:45 UTC): 50 tasks from 2022+, seed 1, plus a newest-versions fallback when the as-of-date
  install fails (SCORER_FALLBACK_LATEST=1, pool builds only). VALID 21/50, empty resolved 0/50. Deps envs: 7 failed,
  16 needed the fallback (4 of those tasks valid; 17/34 valid without it). By year: 2022 3/12, 2023 6/15, 2024 11/18,
  2025 1/5. Of the 22 gold failures with a working environment: ~13 are code or tests broken on 3.13 (distutils,
  cgi, typing, mock API removals, metadata), 4 are missing test deps (mock, pytz, installer, google.auth),
  the rest are Django settings, plugin fixtures, version clashes from the fallback.
- Estimate: 2,109 x 0.42 = ~890 valid tasks (~740 with a 10-per-repo cap), enough for the pilot and the first SFT set.
  Possible later gain (~+8 pts): add the package names from SWE-rebench's `requirements` freeze (unpinned, as of date)
  to extra_requirements to cover missing test deps. Not needed before the pilot.
- v4 (V2 clean = code A + intent complete, 2022+, seed 0, PR title+body statements, no hints, fallback on): VALID
  15/50, empty 0/50. 19 deps envs failed: compiled stacks (Rust: qiskit; Cython: yt; exact numpy/lxml pins;
  tensorflow, jaxlib without 3.13 wheels), unlike the pure-Python hidden repos, so dropping them costs little.
  ~5 of 16 gold failures with a working env lack the editable install: the scorer image has only setuptools,
  poetry-core, hatchling, flit-core, pdm-backend, and the harness installs -e /workspace before the deps are linked
  (container_setup.py:958-959), so setuptools_scm / pdm-pep517 / poetry-dynamic-versioning repos have no metadata.
- v5 (same 50 tasks as v4, plus SCORER_BUILD_REQUIRES=1: build-system requires in the deps env, editable install
  redone after linking): VALID 19/50 (v4 15/50; 4 gained, 0 lost: mpmath and bluesky are the targeted metadata
  fix, pyserde (v4 timeout) and meltano may be run-to-run). Check in the pilot that generated files (_version.py,
  egg-info) stay out of patches.
- Pool estimate with the current recipe (fallback + build requires): V1 2022+ 2,109 x ~0.42 + V2 clean 1,594 x ~0.38,
  minus 91 overlaps = ~1,450 valid tasks (~1,190 with a 10-per-repo cap), each with a PR-style statement only for V2
  until V1 statements are fetched from GitHub.
- Building the pool = this notebook over all 2,109 at ~50 tasks per ~50 min CPU (envs dominate): ~35 CPU h, free,
  splittable into parallel sessions by seed/shard.

### 6b. Pool quality plan (research 2026-10-31; dev set and aggregate stats only)

Finding that changes the recipe: competition problem statements are raw **pull-request title + body**, not issue
texts (dev: gitmoji/conventional titles, PR templates, "Fixes #3569", bodies as short as "Segment.split_cells fix";
all 129 tasks, aggregate: 52 gitmoji/conventional, 36 PR-template, 41 other). Hints are always empty, and the harness
appends a "## Hints" section to the prompt whenever hints_text is set (swegemma/harness/agent_runner.py:381).
SWE-rebench V1 statements are issue texts and 1,338 of its 3,393 2022+ rows carry hints, a train/test mismatch.

Ranked changes (cheap first; each measured on the validity notebook before teacher spend):
1. Statement = raw PR title + body. V2 ships it (`pr_description`, median 298 chars vs dev 452); V1 via the GitHub
   API by PR number (~2.1k calls, free with the user's gh token). Keep the issue text as an optional second variant
   for a subset later (SWE-smith 4.1: varied statements -> more diverse trajectories; fixed templates hurt).
2. hints_text = "" for every pool task.
3. Add SWE-rebench V2 Python (HF nebius/SWE-rebench-V2, cc-by-4.0, updated 2026-10-01, to 2025-10): 7,243 Python
   rows; 1,933 pass our filters (2022+, 1-2 files, <= 60 lines, test_patch, not our 4 repos; V2 contains rich and
   httpx). Clean labels (code A and intent complete): 1,594 tasks / 351 repos (1,195 capped at 10 per repo).
   91 overlap V1 by repo+base_commit: dedupe. V1+V2 ~3.5k candidates -> ~1.5k valid at ~42%.
4. Label filters: V2 drop B-coded (B1 test coupling, B2 implicit naming, B3 external dependency, B4-B6) and intent
   != complete (V2 paper: Code A tasks pass@3 34% vs 4% for B*). V1 drop test_score 3 (1/8 valid) and
   difficulty >= 2 (0/6 valid). No difficulty filter otherwise (SWE-smith: difficulty does not predict training value).
5. Weak-test guard at trajectory level: keep a resolved trajectory only if it edits >= 1 gold file and no test
   file (SWE-bench+: ~31% of "resolved" patches were wrong or incomplete but passed weak tests).
6. Missing test deps: add package names from V1 `requirements` (unpinned, as of date): ~+8 pts validity (v3: 4/50).
7. Leakage: depth-1 snapshots carry no future git history (SWE-Lego's "git hacking"); our 4 repos excluded in V1 and V2.
8. Teacher memorization (pre-cutoff PRs): measure in the pilot (solve rate by year; edits before any read of the
   edited file); prefer 2024-25 tasks if it shows.
9. Quantity target: >= 1,000 resolved trajectories (LoRA curation study, Qwen2.5-Coder-7B: below ~1k, quantity
   beats curation; TopQ curation helped only at 2k. R2E-Gym: 14B saturates near 800).
Sources: SWE-rebench (arXiv 2505.20411), SWE-rebench V2 (arXiv 2602.23866), SWE-bench Verified (openai.com, 0-3
severity, >= 2 discarded), SWE-bench+ (arXiv 2410.06992), SWE-smith (arXiv 2504.21798), R2E-Gym (arXiv 2504.07164),
trajectory curation for LoRA (alphaxiv 2607.17205, preprint, one base model).

### 6c. Statements and candidates built (2026-10-31; aggregate stats only)

`training/pool/fetch_pr.sh` fetched PR title + body for the 1,659 V1 candidates left after the label filters
(test_score != 3, difficulty < 2; 2,109 -> 1,659): 1,649 ok, 10 errors, all merged, base sha matches V1. Kept in
`data/pool/pr-v1/` (git-ignored). Statement style, dev vs pool (training/pool scratch analysis, same regexes):

| | median chars | names a gold func/file | thin (< 80 chars w/o "Fixes #N") | "Fixes #N" | title + blank line |
|---|---|---|---|---|---|
| dev (129) | 418 | 37% | 12% | 15% | 99% |
| V1 issue text | 1,032 | 62% | 0% | 0% | 1% |
| V1 PR title + body | 215 | 44% | 33% | 99% | 98% |
| V2 clean pr_description | 318 | 50% | 26% | 99% | 1% (single newline) |

So PR texts match dev's informativeness better than issue texts, but the pool has ~3x dev's share of thin statements
(SWE-rebench keeps only PRs that link an issue, where the spec lives). Dev's exact format: title + "\n\n" + raw body
(CRLF kept in 91/129).

`training/pool/statements.py` -> `data/pool/candidates.jsonl`: 3,155 tasks (V1 1,583, V2 1,572; 67 V1/V2 duplicates
keep the labelled V2 copy), 943 repos, 2,513 capped at 10 per repo. Statement = PR text in dev format; a thin PR keeps
its text with probability 0.35 (hash of the id) and otherwise uses the issue text in the same format: 2,502 PR,
653 issue, thin share 10.6% (dev 12%). Hints empty; V2 bot authors dropped (0.7%). Expected valid at ~40%: ~1,260
(~1,000 capped); measure, don't trust.

Checked, not applied: an implicit-naming heuristic (gold patch defines a new name that the added tests use and the
statement never mentions), calibrated on V2's B2 label: flags 3.3% of code-A tasks vs 26.5% of B2 (precision 32%,
recall 27%). Too weak to filter V1 on; the teacher's resolve filter removes most such tasks anyway.

Next (free): upload candidates.jsonl as a private Kaggle dataset and make kaggle/pool-validity/build.py read
statements from it (SOURCE=pool); rerun the 50-task validity check on the new statements before the full build.

Pool-validity v7 (kernel version 7, SOURCE=pool, 50 tasks one per repo from candidates.jsonl, seed 2, fallback +
build requires on): VALID 25/50 (95% CI ~36-64%); env failed 11 (compiled/heavy stacks: pandas, ibis, msgspec,
silx, sunpy, ...); gold failed 14; empty resolved 0. By source: V1 after label filters 15/26, V2 clean 10/24.
By year: 2022 5/7, 2023 6/17, 2024 6/15, 2025 8/11. Estimate: 1,583 x 0.58 + 1,572 x 0.42 ~ 1,580 valid
(~1,260 capped at 10 per repo). The V1 label filters look worthwhile (v3 V1 2022+ before them: 21/50).

### 6d. Quality selection for paid teacher runs (2026-11-16, user: "top quality, not garbage in garbage out")

`training/pool/select.py` over candidates.jsonl (3,155) with SWE-rebench labels, gold patches and tests: permissive
licence, 2023+, gold edits .py only (dev 129/129), V1 issue_text_score <= 1 and test_score <= 1, V2 no test-alignment
issues, 1-10 FAIL_TO_PASS, no screenshots/commit-hash specs, no docs/devops PRs, no thin statement, no fix leaked
into the statement, no new public name the tests need that the statement never mentions. Kept 927 / 350 repos;
one per repo, 300 to the validity run. Validity now = gold resolves twice (flaky out), empty fails, gold
verification <= 120 s. After the teacher: training/sft/convert.py drops resolved runs whose patch edits no gold
file, edits a test file, or exceeds 3 x gold + 10 lines. The teacher runs in the bundle we ship (E014).
