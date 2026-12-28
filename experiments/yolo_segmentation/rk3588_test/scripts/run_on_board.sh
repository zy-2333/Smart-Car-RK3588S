#!/usr/bin/env bash
set -euo pipefail

# 用法：
# 1) 仅跑 RKNN 对齐（推荐板端默认）：
#    bash scripts/run_on_board.sh align
# 2) 跑三模型对齐（板端已装 ultralytics/onnxruntime 时）：
#    bash scripts/run_on_board.sh align_all
# 3) 跑视频流：
#    bash scripts/run_on_board.sh video 0
#    bash scripts/run_on_board.sh video /path/to/video.mp4
# 4) 跑图片/目录推理：
#    bash scripts/run_on_board.sh infer
#    bash scripts/run_on_board.sh infer /path/to/images_or_single.jpg

ROOT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT_DIR"

MODE="${1:-align}"
SRC="${2:-0}"
INFER_INPUT="${2:-$ROOT_DIR/data/images}"

echo "[INFO] ROOT_DIR=$ROOT_DIR"

if [[ "$MODE" == "align" ]]; then
  python3 scripts/align_three_models.py --root "$ROOT_DIR" --run-rknn --sample 80
  exit 0
fi

if [[ "$MODE" == "align_all" ]]; then
  python3 scripts/align_three_models.py --root "$ROOT_DIR" --run-pt --run-onnx --run-rknn --sample 80
  exit 0
fi

if [[ "$MODE" == "video" ]]; then
  python3 scripts/rknn_video_stream_seg.py --model "$ROOT_DIR/models/best_rk3588_i8_ref_20260408.rknn" --source "$SRC"
  exit 0
fi

if [[ "$MODE" == "infer" ]]; then
  python3 scripts/rknn_image_infer.py --model "$ROOT_DIR/models/best_rk3588_i8_ref_20260408.rknn" --input "$INFER_INPUT"
  exit 0
fi

echo "[ERROR] unknown mode: $MODE"
echo "valid modes: align | align_all | video | infer"
exit 2
