---
name: kickoff
description: First-session orientation for this repo — read the handoff briefing, check the local environment, confirm status with the user, and propose today's tasks. Use once when starting with a fresh clone, or when the user says they want to get oriented.
---

1. Read `docs/context/BRIEFING.md`, `docs/context/plan.md`, `docs/decisions.md`, and the top of `docs/facts.md`.
2. Check the environment and report a short table (found / missing / action):
   - `python3 --version` (3.11+), `git status`, `kaggle --version` and whether `kaggle competitions list -s gemma`
     works (auth); `pyyaml` importable.
   - The wheelhouse and competition data location (ask the user where they downloaded them; suggest `harness/`,
     which is git-ignored). Look for HARNESS_README and the sample_submission folder.
   - Docker (`docker info`) — optional on the Mac; the harness's subprocess sandbox works without it.
   - A local model server for E4B (llama.cpp `llama-server` or `mlx_lm`), see `docs/context/infra.md`.
3. Ask the user, in one message: solo or team (record in `docs/decisions.md`); what the baseline probe scored;
   anything submitted or decided since Oct 27; their budget ceiling for API teacher runs.
4. Copy the official `sample_submission/` into `agent/` (keep our `prompts/` and `skills/`), merge
   `agent_templates/*.example` after checking key names against the official files, then run
   `python tools/validate_bundle.py agent/`.
5. Propose at most three tasks for today from the unchecked items in `docs/context/plan.md`, starting with
   gold/empty calibration and freezing the splits if not done.
