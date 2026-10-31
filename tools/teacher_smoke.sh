#!/usr/bin/env bash
# Smoke test: official swegemma harness driven by an OpenAI-compatible teacher endpoint (not training data).
# The bundle keeps model: gemma-4-e4b-it-qat-w4a16-ct; a models.yaml maps that alias to the teacher.
# Usage: tools/teacher_smoke.sh <litellm-model e.g. openai/deepseek-chat> <out-dir> <task-id>...
# Needs .env with DEEPSEEK_API_KEY (or DEEP_SEEK_API_KEY). Bundle: SUBMISSION_DIR (default agent). Endpoint: TEACHER_API_BASE (default DeepSeek).
set -euo pipefail
cd "$(dirname "$0")/.."
set -a; [ -f .env ] && . ./.env; set +a
: "${DEEPSEEK_API_KEY:=${DEEP_SEEK_API_KEY:-}}"
: "${DEEPSEEK_API_KEY:?put DEEPSEEK_API_KEY in .env}"
MODEL="$1"; OUT="$2"; shift 2
API_BASE="${TEACHER_API_BASE:-https://api.deepseek.com/v1}"
TMPD=$(mktemp -d /tmp/teacher-models.XXXXXX)  # BSD mktemp ignores X before a suffix
YAML=$TMPD/models.yaml
cat > "$YAML" <<YAML
models:
  gemma-4-e4b-it-qat-w4a16-ct:
    path: $MODEL
    api_base: $API_BASE
YAML
mkdir -p "$OUT"
echo "swegemma eval --submission-dir ${SUBMISSION_DIR:-agent} --models-yaml $YAML (model $MODEL @ $API_BASE) $*" > "$OUT/command.txt"
LITELLM_API_KEY="$DEEPSEEK_API_KEY" .venv/bin/swegemma eval \
  --tasks harness/comp/tasks.jsonl --snapshots-dir harness/comp/snapshots \
  --submission-dir "${SUBMISSION_DIR:-agent}" --results-dir "$OUT" --sandbox subprocess \
  --models-yaml "$YAML" --task-ids "$@" --display quiet \
  --max-tool-calls 40 --max-turns 80 --timeout-seconds 300 --max-time-minutes 20  # CLI ignores eval_config.yaml; call cap binds, wall-clock loosened for API latency
rm -rf "$TMPD"
