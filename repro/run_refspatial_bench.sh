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
MODEL_NAME="${MODEL_NAME:-RoboRefer-2B-SFT-Depth}"
ROBOREFER_API_URL="${ROBOREFER_API_URL:-http://127.0.0.1:25547}"
TASK_NAME="${TASK_NAME:-all}"
SUMMARY_DIR="${SUMMARY_DIR:-$TASK_ROOT/runs/refspatial/$MODEL_NAME}"
PYTHON_BIN="${PYTHON:-python3}"

cd "$ROBOREFER_REPO/Evaluation"
"$PYTHON_BIN" test_benchmark.py \
  --model_name "$MODEL_NAME" \
  --task_name "$TASK_NAME" \
  --url "$ROBOREFER_API_URL"

"$PYTHON_BIN" "$TASK_ROOT/repro/summarize_refspatial_results.py" \
  --benchmark-dir "$ROBOREFER_REPO/Evaluation/RefSpatial-Bench" \
  --answers-dir "$ROBOREFER_REPO/Evaluation/outputs" \
  --model-name "$MODEL_NAME" \
  --task-name "$TASK_NAME" \
  --out-dir "$SUMMARY_DIR"

if [[ "${LOG_WANDB:-0}" == "1" ]]; then
  "$PYTHON_BIN" "$TASK_ROOT/repro/log_to_wandb.py" \
    --summary-json "$SUMMARY_DIR/summary.json" \
    --cases-jsonl "$SUMMARY_DIR/cases.jsonl" \
    --project "${WANDB_PROJECT:-roborefer-refspatial}" \
    --run-name "$MODEL_NAME-refspatial-bench" \
    --group "${WANDB_RUN_GROUP:-task1.2-refspatial-bench}"
fi
