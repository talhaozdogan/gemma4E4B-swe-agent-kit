# Why gold patches fail (dev set, 2026-10-27)

Sources: calibration v1 and v2 (`kaggle-v1/`, `kaggle-v2/`, kernel `ozdogant/gemma4-gold-empty-calibration`),
`tasks.jsonl`, the swegemma 0.2.11 source, and one local check on the Mac. Per-task reasons are in
`eval/invalid.txt` (class column). "Inferred" means it was read from logs or test_patch, not reproduced.

## Summary

| Run | Gold resolves | Empty resolves | Valid |
| --- | --- | --- | --- |
| v1 (Kaggle image as is) | 75 / 129 | 3 | 72 |
| v2 (+ inline-snapshot, dirty-equals, executing) | 105 / 129 | 3 | 102 |

v1 lost 34 fastapi tasks only to missing test modules (`inline_snapshot`, `dirty_equals`); v2 fixed 31 of them.
The 24 gold failures left in v2, plus the 3 empty-resolves, fall into five classes:

| Class | Tasks | Cause | Fails on the scorer too? |
| --- | --- | --- | --- |
| A judge / test design | 5 | fastapi_15745, 15763, 15785: the new tests are `async def`, and the official pytest command passes `-p no:anyio` (verification.py:619), so they fail with "async def functions are not natively supported". rich_3486: the required test is `skipif(Python >= 3.11)`; a skipped required node counts as not passed. fastapi_14186: the required test needs Pydantic v1 and is skipped under v2 (inferred) | Yes: the command, Python 3.13 and pydantic 2.13.4 are fixed |
| B dependency newer than the task | 4 | rich markdown/syntax tests compare exact ANSI colour output from Pygments. rich_3064: gold **passes with Pygments 2.15.1, fails with 2.21.0** (Mac, same harness). rich_3130, 3296, 3469: same symptom and files (inferred) | Yes: the scorer's wheels give Pygments 2.21.0 |
| C Kaggle sandbox only | 7 | requests_7205, 7309, 7315, 7427 and httpx_3672: code lives under `src/`; the subprocess sandbox never installs the workspace (container_setup.py:512), so tests import Kaggle's requests 2.32.4 / httpx 0.28.1, not the patched code. fastapi_14356: expected validation-error input headers differ because Kaggle's httpx sends `accept-encoding: gzip, deflate, br, zstd`. rich_3782: passed v1, fails v2 with lexer name 'IPython' (cause not checked) | Probably not: the scorer installs the workspace and has no brotli/zstd/IPython |
| D missing test plugin | 8 | requests: `conftest.py` wraps the `httpbin` fixture from `pytest-httpbin`, which is not installed ("recursive dependency involving fixture 'httpbin'"); not a network problem | Yes: not in the scorer image or the dev wheels |
| E empty patch resolves | 3 | fastapi_14077, 14851, requests_6644: the test already passes without the fix | n/a (cannot measure anything) |

## What this means

- Our holdout and train sets only contain tasks that pass gold and fail empty **in our Kaggle environment**, so
  the 36-task holdout is a valid measure there. Nothing in classes A–E is in any split.
- Classes A and B are lessons for the hidden set: tasks can be unsolvable by construction (async tests under
  `-p no:anyio`, version-skipped required tests, exact-output tests against newer dependencies). The agent cannot
  fix these; don't spend budget hunting them.
- Class C matters for converted tasks (shadow set, teacher run): src-layout repos need the workspace installed in
  the subprocess sandbox before their numbers mean anything.
- The public dev wheels cannot reproduce a working environment on their own: they lack `h11` (needed by httpcore,
  so httpx and Starlette's TestClient), `typing-inspection` (needed by pydantic 2.13) and `annotated-doc`. With only
  these wheels in `python:3.13-slim`, fastapi tests should not even import. Either the scorer adds more, or the
  public wheels are incomplete. Unverified until a Docker run with `Dockerfile.public` (Docker is not running on
  the Mac).

## Package versions: scorer wheels (after dedup) vs Kaggle image

| Package | Scorer wheels | Kaggle v2 |
| --- | --- | --- |
| Python | 3.13 | 3.12.13 |
| starlette | 1.6.0 | 0.52.1 |
| pydantic / core | 2.13.4 / 2.46.4 | 2.12.3 / 2.41.4 |
| Pygments | 2.21.0 | 2.20.0 |
| requests | 2.34.2 | 2.32.4 |
| rich | 15.0.0 | 13.9.4 |
| pytest | 9.1.1 | 8.4.2 |
| httpx | 0.28.1 | 0.28.1 |

## Superseded

This analysis describes the stock subprocess sandbox (runs v1, v2). From run v4 on, calibration uses
scorer-like sandboxes (`tools/scorer_env.py`, see docs/decisions.md); tasks that fail there are excluded, not
patched. See `kaggle-v4/` and the v4 section of docs/lab-notebook.md.
