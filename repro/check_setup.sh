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
REFSPATIAL_BENCH_DIR="${REFSPATIAL_BENCH_DIR:-$ROBOREFER_REPO/Evaluation/RefSpatial-Bench}"

echo "[paths]"
echo "TASK_ROOT=$TASK_ROOT"
echo "ROBOREFER_REPO=$ROBOREFER_REPO"
echo "REFSPATIAL_BENCH_DIR=$REFSPATIAL_BENCH_DIR"
echo

echo "[official code]"
if [[ -d "$ROBOREFER_REPO/.git" ]]; then
  git -C "$ROBOREFER_REPO" rev-parse HEAD
else
  echo "missing: $ROBOREFER_REPO/.git"
fi
echo

echo "[benchmark]"
python3 - "$REFSPATIAL_BENCH_DIR" <<'PY'
import json
import sys
from pathlib import Path

bench = Path(sys.argv[1])
for split in ["Location", "Placement", "Unseen"]:
    q = bench / split / "question.json"
    image_dir = bench / split / "image"
    mask_dir = bench / split / "mask"
    if not q.exists():
        print(f"{split}: missing {q}")
        continue
    data = json.loads(q.read_text())
    images = len(list(image_dir.glob("*"))) if image_dir.exists() else 0
    masks = len(list(mask_dir.glob("*"))) if mask_dir.exists() else 0
    print(f"{split}: questions={len(data)} images={images} masks={masks}")
PY
echo

echo "[runtime]"
command -v conda >/dev/null 2>&1 && conda --version || echo "conda: missing"
python3 --version || true
python3 - <<'PY'
mods = ["torch", "transformers", "PIL", "numpy", "requests", "wandb"]
for name in mods:
    try:
        __import__(name)
        print(f"{name}: ok")
    except Exception as exc:
        print(f"{name}: missing ({exc.__class__.__name__})")
PY
command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name,memory.total,memory.free --format=csv,noheader || echo "nvidia-smi: missing"
echo

echo "[weights]"
if [[ -n "${ROBOREFER_MODEL_PATH:-}" && -e "${ROBOREFER_MODEL_PATH:-}" ]]; then
  echo "ROBOREFER_MODEL_PATH: ok ($ROBOREFER_MODEL_PATH)"
else
  echo "ROBOREFER_MODEL_PATH: missing or unset"
fi
if [[ -n "${DEPTH_ANYTHING_MODEL_PATH:-}" && -e "${DEPTH_ANYTHING_MODEL_PATH:-}" ]]; then
  echo "DEPTH_ANYTHING_MODEL_PATH: ok ($DEPTH_ANYTHING_MODEL_PATH)"
else
  echo "DEPTH_ANYTHING_MODEL_PATH: missing or unset"
fi
