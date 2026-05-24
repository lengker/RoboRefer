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
TEMPERATURES="${TEMPERATURES:-0.0 0.2 0.7}"
TOP_PS="${TOP_PS:-1.0 0.95}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-128}"
PYTHON_BIN="${PYTHON:-python3}"
LIMIT_ARGS=()

if [[ -n "${LIMIT:-}" ]]; then
  LIMIT_ARGS=(--limit "$LIMIT")
fi

for temperature in $TEMPERATURES; do
  for top_p in $TOP_PS; do
    run_name="${MODEL_NAME}-temp${temperature}-topp${top_p}"
    "$PYTHON_BIN" "$TASK_ROOT/repro/test_benchmark_with_decoding.py" \
      --benchmark-dir "$ROBOREFER_REPO/Evaluation/RefSpatial-Bench" \
      --output-dir "$ROBOREFER_REPO/Evaluation/outputs" \
      --model-name "$MODEL_NAME" \
      --run-name "$run_name" \
      --task-name "$TASK_NAME" \
      --url "$ROBOREFER_API_URL" \
      --temperature "$temperature" \
      --top-p "$top_p" \
      --max-new-tokens "$MAX_NEW_TOKENS" \
      "${LIMIT_ARGS[@]}"

    summary_dir="$TASK_ROOT/runs/refspatial/$run_name"
    "$PYTHON_BIN" "$TASK_ROOT/repro/summarize_refspatial_results.py" \
      --benchmark-dir "$ROBOREFER_REPO/Evaluation/RefSpatial-Bench" \
      --answers-dir "$ROBOREFER_REPO/Evaluation/outputs" \
      --model-name "$run_name" \
      --task-name "$TASK_NAME" \
      --out-dir "$summary_dir"

    if [[ "${LOG_WANDB:-0}" == "1" ]]; then
      "$PYTHON_BIN" "$TASK_ROOT/repro/log_to_wandb.py" \
        --summary-json "$summary_dir/summary.json" \
        --cases-jsonl "$summary_dir/cases.jsonl" \
        --project "${WANDB_PROJECT:-roborefer-refspatial}" \
        --run-name "$run_name" \
        --group "${WANDB_RUN_GROUP:-task1.2-decoding-sweep}"
    fi
  done
done
