# Gemma 4 Developer Agent — small-model track (Claude Code kit)

A ready-to-use Claude Code setup for winning the $10k small-model bonus in the Kaggle
"Google – The Gemma 4 Developer Agent Competition" with Gemma 4 E4B. It carries the full context of the
planning session, so a new Claude Code session can pick up where it left off.

## Install (about 15 minutes)

1. Unzip into a folder on your Mac, then:
   `cd gemma4-agent-kit && git init && git add -A && git commit -m "kit"`
2. `pip install kaggle pyyaml` and put your Kaggle token in `~/.kaggle/kaggle.json` (or `KAGGLE_API_TOKEN`).
3. Move the competition data and the wheelhouse you already downloaded into `harness/` (git-ignored).
4. Open the folder in Claude Code and run `/kickoff`. Approve the `.mcp.json` servers when asked.

Claude reads `CLAUDE.md` automatically; `/kickoff` makes it read `docs/context/BRIEFING.md` (the handoff),
check your environment, ask what changed, and propose today's tasks.

## What's inside

| Path | Purpose |
| --- | --- |
| `CLAUDE.md` | Goal, hard rules, deadlines, key facts, strategy, commands, protocols (loaded every session) |
| `docs/context/BRIEFING.md` | Handoff: who you are, why E4B-only, strategy, research, teacher plan, infra, status, open questions |
| `docs/context/research.md` | Literature and competition measurements with numbers and links |
| `docs/context/infra.md` | Kaggle resources and quota, what the M2 Mac can do, local E4B server, rentals, budget |
| `docs/context/plan.md` | Week-by-week checklist to Dec 2 |
| `docs/facts.md`, `docs/decisions.md`, `docs/lab-notebook.md` | Sourced facts, decision log, results log |
| `.claude/agents/` | harness-validator, experiment-runner, teacher-runner, data-engineer, trainer, trace-analyst, stats-referee, forum-watcher, lit-scout, paper-writer |
| `.claude/skills/` | /kickoff, /new-experiment, /run-eval, /teacher-pilot, /serving-gate, /budget-check, /failure-taxonomy, /submit-kaggle, /daily-brief |
| `.claude/hooks/` | guard_bash (destructive git/rm), guard_submit (validation marker, one slot per UTC day), validate_on_edit (templating, YAML, skill names) |
| `.mcp.json` | Kaggle official remote MCP + community kaggle-mcp-server (discussion search) |
| `agent/` | E4B submission payload: scripted system prompt + localize / run-tests / check-patch skills (stdlib only) |
| `agent_templates/` | Example agent.yaml, eval_config.yaml, sampling.yaml for E4B (verify against the official sample) |
| `tools/` | validate_bundle.py (enforces E4B), budget_model.py, paired_stats.py, teacher_cost.py, compare_tokenizers.py |
| `kaggle/README.md` | Pushing competition notebooks with the CLI; quota notes; open L4x4 accelerator question |
| `training/PLAN.md` | Native data → E4B LoRA → gates → distillation or RL |

## Ground rules

- Small-model track only: every bundle uses `gemma-4-e4b-it-qat-w4a16-ct`. The 31B is only a possible teacher.
- One variable per experiment; a change is REAL only with ≥ 8 discordant pairs and ≥ 75% won on holdout + shadow.
- Training data only from open-weight teachers, with provenance. Claude never writes trajectories for Gemma.
- Nothing is submitted without a validation marker; one submission per UTC day; freeze by Nov 28.
- Claude asks before API runs over $20 or any GPU rental.
