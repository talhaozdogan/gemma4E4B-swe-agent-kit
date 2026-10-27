# Task format and what converting outside tasks would take

Source: the official harness code (`swegemma` 0.2.11, `adk-submission` 0.2.13 from
`metric/gemma-4-developer-agent-wheelhouse`), `HARNESS_README.md` and `tasks.jsonl` from the competition data.
Read on 2026-10-27. File:line references are into `.venv/lib/python3.12/site-packages/swegemma/`.

## 1. What one task is

Three things, all keyed by `instance_id`:

| Piece | Where | Notes |
| --- | --- | --- |
| Row in `tasks.jsonl` | `tasks.jsonl` | Fields used: `instance_id`, `repo`, `base_commit`, `problem_statement`, `patch` (gold, never shown), `test_patch`, `hints_text`, `created_at`. Optional: `FAIL_TO_PASS`, `PASS_TO_PASS`, `environment_setup_commit` (`models/task.py`, `Task`). The 129 dev rows have no F2P/P2P and empty `hints_text`. |
| Repo snapshot | `snapshots/<instance_id>.tgz` | A git repo at `base_commit` with no later history (`git fast-export` → fresh `fast-import`, branch `main`). Alternatives: `snapshots/fallbacks/<id>.tgz`, or a per-repo base `base_<repo>.tgz` + `patches/<id>.patch` (`deduplication.py:1311`). |
| Dependencies | `wheels/*.whl` | Shared across all tasks. No per-task environment. |

`graphs/` and `embeddings/` are optional. The graph-tools prompt section appears only if both exist for the repo
(>100 bytes). Our bundle doesn't declare the graph tools, so converted tasks can skip them.

Dev set facts (measured from `tasks.jsonl`): 129 tasks, fastapi 67, rich 48, requests 13, httpx 1;
`created_at` 2023-07-29 to 2026-06-20; 38 of 129 gold patches touch more than one file; median 1 test file
per `test_patch`; median problem statement 418 characters.

## 2. How a task is run and judged

1. Container setup (`harness/container_setup.py`): stage `/wheels`, extract snapshot to `/workspace`, write
   `.git/info/exclude`, `pip install --no-index --find-links=/wheels --no-build-isolation --no-deps -e /workspace
   || true`, inject dependencies (step 3 below), write `pytest.ini` + hermetic `conftest.py`, commit `baseline`.
2. Agent phase in container A; patch = `git add -N . && git diff --binary` minus protected files
   (tests, conftest, pytest.ini, pyproject.toml, setup.cfg, tox.ini, *.pth, ...).
3. Verification in a fresh container B: same setup, apply agent patch (4 fallback passes), reset every
   protected/test file, apply `test_patch`, re-run dependency injection and test config, then
   `python3 -s -m pytest <test files from test_patch> --junitxml ... -p no:anyio -o timeout=0 -q`
   (`harness/verification.py:619`), 300 s timeout on the scorer.
4. Resolved only if pytest exits 0 **and** the JUnit XML has passed > 0, failures == 0, **errors == 0**, and
   every required node (F2P/P2P if given, else test functions extracted from `test_patch`) passed and was not
   skipped. The test files are run whole, so one unrelated erroring test in the same file fails the task.

### Where dependencies come from (the important part)

- Scorer sandbox image: `python:3.13-slim` + git, patch + `pytest`, `pytest-timeout==2.1.0`, `typer` and build
  backends (`docker/Dockerfile.sandbox`). Nothing else.
- Everything else comes from `/wheels` (`_ensure_container_site_packages`, `container_setup.py:318`):
  wheels under ~16–20 MB are unpacked into site-packages for every task; larger wheels only when an import
  scan of `/workspace` needs them.
- **One version per package**: `_deduplicate_wheels` keeps only the highest version of each distribution, and only
  py3.13-compatible wheels (`cp313`, `abi3` or `none`). Example: `pydantic-1.10.15` and `pydantic-2.13.4` are both
  in the dev wheels; only 2.13.4 is used. So every task of every repo has to pass on one shared dependency set.
- No `pytest-httpbin`, `trustme` etc. in the dev wheels: requests tests that need the `httpbin` fixture error out
  (seen on the Mac smoke test, `eval/calibration/mac-smoke/gold4/test_outputs/requests_6592.log`). Calibration
  tells us how many dev tasks this hits.

### Subprocess sandbox (Kaggle notebooks and the Mac) differs; use tools/scorer_env.py on Kaggle

`--sandbox subprocess` skips `install_test_dependencies` entirely (`container_setup.py:529`). The per-task venv is
created with `system_site_packages=True`, so tests see the **host** Python's packages, not `/wheels`. On the Mac,
`httpx_3672` imported the host's httpx 0.28 instead of the workspace copy. Our Kaggle numbers therefore come from
a Kaggle-image environment, not the scorer's python:3.13 image. The calibration run measures this gap per task.

## 3. Converting SWE-rebench / SWE-smith tasks

Per task we need: (a) a snapshot tgz at `base_commit` with no future history, (b) a `tasks.jsonl` row, and
(c) all runtime and test dependencies as py3.13 wheels (manylinux x86_64 for binary packages).

| Step | Work | SWE-rebench | SWE-smith |
| --- | --- | --- | --- |
| Row | Map `instance_id, repo, base_commit, problem_statement, patch, test_patch`; keep F2P/P2P (tighter judging than whole-file) | Direct field match | Direct (synthetic bugs; `patch` is the inverse of the bug) |
| Snapshot | `git clone`, `git fast-export base_commit | fast-import` into a fresh repo, tar | Scriptable, ~0.5 day once | Same; SWE-smith repos are pinned per repo, so one base + per-task patch fits the dedup layout |
| Wheels | `pip download --only-binary=:all: --python-version 3.13 --platform manylinux2014_x86_64` from each repo's requirements at that commit | Hard part: old commits pin old deps that may not exist for py3.13 | Easier: one environment per repo by design |
| Version conflicts | One version per package per wheels dir | Use **one wheels dir per repo** in our own runs (`EvalConfig.wheels_dir`); never merge into a shared dir | Same |
| Validation | Gold/empty calibration (`tools/calibrate.py`) in the same environment as our evals; keep only gold=pass, empty=fail, with whole test files error-free | Expect losses on old commits | Expect higher yield |

Effort (estimates, not measured): snapshot + row converter 0.5–1 day; wheel resolution 1–2 days for the first
5–10 repos (then ~30 min per repo); calibration runs on Kaggle CPU (free). About **3–4 working days** for a first
~200–400 tasks from ~10 repos, yield after calibration unknown (guess 40–70% for SWE-rebench, higher for SWE-smith).

Why it matters: the shadow set (`eval/README.md`) is exactly this conversion (other repos as a proxy for the
private repos), and the teacher run needs more tasks than the 129 dev tasks minus holdout. Prefer repos with
recent commits and light dependencies (pure-Python, pytest-only test suites), since the scorer image is
python 3.13.

## 4. Open checks

- Answered: gold fails on 54 of 129 dev tasks in the Kaggle subprocess environment (v1); 34 of them only on
  missing test modules (v2 adds them). See docs/facts.md.
- Answered: the hermetic `conftest.py` is only a header comment and `pytest_httpbin` is not installed, so
  network-fixture tests error on the scorer too.
- The stock subprocess sandbox never installs `/workspace`; `tools/scorer_env.py` runs swegemma's Docker setup
  path instead (editable install, wheel injection, setup.py's workspace_paths.pth), so src-layout repos work as on
  the scorer. Converted tasks: one wheels dir per repo, and the repo's own package must not be in it.
- A Docker-based run on a rented Linux VM would remove the host-package gap for the teacher run.
