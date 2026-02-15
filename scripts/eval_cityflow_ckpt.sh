#!/usr/bin/env bash
# Evaluate clip_senet_cityflow.pth on CityFlowV2 (2-cam) and VeRi776.
# Usage: ./scripts/eval_cityflow_ckpt.sh [device]
#   device: cpu | mps | cuda (default: cpu — MPS can segfault with this model)

set -e
CKPT="${CKPT:-checkpoints/clip_senet_cityflow.pth}"
DEVICE="${1:-cpu}"
DATA_ROOT="data/cityflow_v2/extracted"
VERI_DATA="${VERI_DATA:-$HOME/.cache/kagglehub/datasets/abhyudaya12/veri-vehicle-re-identification-dataset/versions/1/VeRi}"
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
cd "$PROJECT_ROOT"

echo "Checkpoint: $CKPT"
echo "Device: $DEVICE"
echo ""

echo "=== CityFlowV2 S01 c001 -> c002 ==="
python scripts/eval_cityflow_2cam.py \
  --data-root "$DATA_ROOT" \
  --ckpt "$CKPT" \
  --device "$DEVICE" \
  --scene S01 --cam-a c001 --cam-b c002 \
  --output results/eval_cityflow_2cam_c001_c002_cityflow_ckpt.json

echo ""
echo "=== CityFlowV2 S01 c004 -> c005 ==="
python scripts/eval_cityflow_2cam.py \
  --data-root "$DATA_ROOT" \
  --ckpt "$CKPT" \
  --device "$DEVICE" \
  --scene S01 --cam-a c004 --cam-b c005 \
  --output results/eval_cityflow_2cam_c004_c005_cityflow_ckpt.json

if [[ -d "$VERI_DATA" ]] && [[ -f "$VERI_DATA/query_list.txt" ]]; then
  echo ""
  echo "=== VeRi776 ==="
  python scripts/eval_local.py \
    --ckpt "$CKPT" \
    --data "$VERI_DATA" \
    --device "$DEVICE" \
    --num-workers 0 \
    --rerank
else
  echo ""
  echo "VeRi776 skipped (set VERI_DATA to VeRi root with query_list.txt)"
fi

echo "Done."
