#!/bin/bash
# RKNN-Toolkit2 环境安装脚本

set -e

echo "========================================="
echo "RKNN-Toolkit2 环境安装"
echo "========================================="

# 检查conda
if ! command -v conda &> /dev/null; then
    echo "错误: 未找到conda，请先安装Miniconda或Anaconda"
    echo "下载地址: https://docs.conda.io/en/latest/miniconda.html"
    exit 1
fi

# 创建conda环境
echo "[1/4] 创建conda环境: rknn (Python 3.10)"
conda create -n rknn python=3.10 -y
eval "$(conda shell.bash hook)"
conda activate rknn

# 安装系统依赖
echo "[2/4] 安装系统依赖"
sudo apt-get update
sudo apt-get install -y libxslt1-dev zlib1g-dev libglib2.0-0 libsm6 libxext6 libxrender-dev

# 克隆rknn-toolkit2
echo "[3/4] 下载RKNN-Toolkit2"
if [ ! -d "rknn-toolkit2" ]; then
    git clone https://github.com/airockchip/rknn-toolkit2.git
fi
cd rknn-toolkit2

# 安装RKNN-Toolkit2
echo "[4/4] 安装RKNN-Toolkit2"
pip install -r rknn-toolkit2/packages/requirements_cp310-2.3.0.txt
pip install rknn-toolkit2/packages/rknn_toolkit2-2.3.0-cp310-cp310-manylinux_2_17_x86_64.manylinux2014_x86_64.whl

# 安装paddle2onnx
pip install paddle2onnx paddlepaddle paddleocr

echo ""
echo "========================================="
echo "安装完成！"
echo "使用方法: conda activate rknn"
echo "========================================="
