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

ROBOREFER_REPO="${ROBOREFER_REPO:-$TASK_ROOT/RoboRefer}"
ROBOREFER_API_URL="${ROBOREFER_API_URL:-http://127.0.0.1:25547}"
OUT_DIR="${OUT_DIR:-$TASK_ROOT/runs/sanity}"
PYTHON_BIN="${PYTHON:-python3}"

mkdir -p "$OUT_DIR"

cd "$ROBOREFER_REPO/API"
"$PYTHON_BIN" use_api.py \
  --image_path ../assets/tabletop.jpg \
  --prompt "Pick the apple in front of the logo side of the leftmost cup." \
  --output_path "$OUT_DIR/tabletop_result_depth.png" \
  --url "$ROBOREFER_API_URL"
