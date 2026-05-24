#!/usr/bin/env bash
set -euo pipefail

TASK_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODEL_NAME="${MODEL_NAME:-CenterPoint-Baseline}"
ROBOREFER_REPO="${ROBOREFER_REPO:-$TASK_ROOT/RoboRefer}"
OUT_DIR="$ROBOREFER_REPO/Evaluation/outputs/$MODEL_NAME"
SUMMARY_DIR="$TASK_ROOT/runs/refspatial/$MODEL_NAME"
PYTHON_BIN="${PYTHON:-python3}"

"$PYTHON_BIN" "$TASK_ROOT/repro/write_center_baseline_outputs.py" \
  --benchmark-dir "$ROBOREFER_REPO/Evaluation/RefSpatial-Bench" \
  --out-dir "$OUT_DIR" \
  --model-name "$MODEL_NAME"

"$PYTHON_BIN" "$TASK_ROOT/repro/summarize_refspatial_results.py" \
  --benchmark-dir "$ROBOREFER_REPO/Evaluation/RefSpatial-Bench" \
  --answers-dir "$ROBOREFER_REPO/Evaluation/outputs" \
  --model-name "$MODEL_NAME" \
  --task-name all \
  --out-dir "$SUMMARY_DIR"
