#!/bin/bash
# 一键执行所有转换步骤

set -e

VENV_PATH="/home/joe/桌面/Smart_car_race/Yolov8_Image_Segmentation/.venv_rknn220"

echo "========================================="
echo "PaddleOCR → RKNN 一键转换"
echo "========================================="

# 激活虚拟环境
source "$VENV_PATH/bin/activate"

# Step 1: 下载模型
echo ""
echo "[Step 1/3] 下载PaddleOCR模型..."
chmod +x download_models.sh
./download_models.sh

# Step 2: Paddle转ONNX
echo ""
echo "[Step 2/3] Paddle模型转ONNX..."
python paddle2onnx_convert.py

# Step 3: ONNX转RKNN
echo ""
echo "[Step 3/3] ONNX模型转RKNN..."
python onnx2rknn_convert.py

echo ""
echo "========================================="
echo "转换完成！"
echo "========================================="
echo ""
echo "生成的RKNN模型位于: ./rknn_models/"
ls -lh ./rknn_models/*.rknn 2>/dev/null || echo "未找到RKNN模型文件"
echo ""
echo "请将 rknn_models/ 目录复制到 Orange Pi 5 上使用"
