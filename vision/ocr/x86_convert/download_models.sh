#!/bin/bash
# 下载PP-OCRv4模型

set -e

MODEL_DIR="./paddle_models"
mkdir -p "$MODEL_DIR"
cd "$MODEL_DIR"

echo "========================================="
echo "下载 PP-OCRv4 模型"
echo "========================================="

# 下载检测模型
if [ ! -d "ch_PP-OCRv4_det_infer" ]; then
    echo "[1/3] 下载文字检测模型..."
    wget https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_det_infer.tar
    tar xf ch_PP-OCRv4_det_infer.tar
    rm ch_PP-OCRv4_det_infer.tar
else
    echo "[1/3] 检测模型已存在，跳过"
fi

# 下载分类模型
if [ ! -d "ch_ppocr_mobile_v2.0_cls_infer" ]; then
    echo "[2/3] 下载方向分类模型..."
    wget https://paddleocr.bj.bcebos.com/dygraph_v2.0/ch/ch_ppocr_mobile_v2.0_cls_infer.tar
    tar xf ch_ppocr_mobile_v2.0_cls_infer.tar
    rm ch_ppocr_mobile_v2.0_cls_infer.tar
else
    echo "[2/3] 分类模型已存在，跳过"
fi

# 下载识别模型
if [ ! -d "ch_PP-OCRv4_rec_infer" ]; then
    echo "[3/3] 下载文字识别模型..."
    wget https://paddleocr.bj.bcebos.com/PP-OCRv4/chinese/ch_PP-OCRv4_rec_infer.tar
    tar xf ch_PP-OCRv4_rec_infer.tar
    rm ch_PP-OCRv4_rec_infer.tar
else
    echo "[3/3] 识别模型已存在，跳过"
fi

echo ""
echo "========================================="
echo "下载完成！模型位于: $(pwd)"
echo "========================================="
ls -la
