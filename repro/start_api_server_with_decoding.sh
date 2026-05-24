#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
CONFIG_FILE="${1:-$TASK_ROOT/repro/config.env}"

if [[ -f "$CONFIG_FILE" ]]; then
  set -a
  # shellcheck disable=SC1090
  source "$CONFIG_FILE"
  set +a
fi

ROBOREFER_API_PORT="${ROBOREFER_API_PORT:-25547}"
PYTHON_BIN="${PYTHON:-python3}"

if [[ -z "${ROBOREFER_MODEL_PATH:-}" || ! -e "${ROBOREFER_MODEL_PATH:-}" ]]; then
  echo "Set ROBOREFER_MODEL_PATH in $CONFIG_FILE or the environment." >&2
  exit 2
fi

if [[ -z "${DEPTH_ANYTHING_MODEL_PATH:-}" || ! -e "${DEPTH_ANYTHING_MODEL_PATH:-}" ]]; then
  echo "Set DEPTH_ANYTHING_MODEL_PATH in $CONFIG_FILE or the environment." >&2
  exit 2
fi

exec "$PYTHON_BIN" "$TASK_ROOT/repro/api_server_with_decoding.py" \
  --port "$ROBOREFER_API_PORT" \
  --depth_model_path "$DEPTH_ANYTHING_MODEL_PATH" \
  --vlm_model_path "$ROBOREFER_MODEL_PATH"
