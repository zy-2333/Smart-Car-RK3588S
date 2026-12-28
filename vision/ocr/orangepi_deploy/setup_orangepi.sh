#!/bin/bash
# Orange Pi 5 环境配置脚本

set -e

echo "========================================="
echo "Orange Pi 5 PaddleOCR环境配置"
echo "========================================="

# 检查是否为root
if [ "$EUID" -eq 0 ]; then
    SUDO=""
else
    SUDO="sudo"
fi

# 更新系统
echo "[1/5] 更新系统..."
$SUDO apt update

# 安装系统依赖
echo "[2/5] 安装系统依赖..."
$SUDO apt install -y python3-pip python3-dev python3-opencv
$SUDO apt install -y librga-dev libdrm-dev

# 检查NPU设备
echo "[3/5] 检查NPU设备..."
if [ -e /dev/rknpu0 ]; then
    echo "✓ NPU设备存在: /dev/rknpu0"
    ls -la /dev/rknpu*
else
    echo "⚠ 警告: 未检测到NPU设备"
    echo "  请检查NPU驱动是否正确安装"
fi

# 安装Python依赖
echo "[4/5] 安装Python依赖..."
pip3 install --user numpy opencv-python-headless

# 检查RKNN Lite2
echo "[5/5] 检查RKNN Lite2..."
if python3 -c "from rknnlite.api import RKNNLite; print('✓ RKNN Lite2 已安装')" 2>/dev/null; then
    echo ""
else
    echo "⚠ RKNN Lite2 未安装"
    echo "  请从rknn-toolkit2仓库下载对应的wheel文件并安装:"
    echo "  pip3 install rknn_toolkit_lite2-2.2.0-cp310-cp310-linux_aarch64.whl"
fi

echo ""
echo "========================================="
echo "配置完成!"
echo "========================================="
echo ""
echo "使用方法:"
echo "  测试图片: python3 main.py --image test.jpg"
echo "  摄像头:   python3 main.py --camera"
