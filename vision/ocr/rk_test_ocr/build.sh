#!/bin/bash
# C++ 编译脚本
# 自动查找 rknn_api.h 头文件路径

# 查找rknn_api.h
RKNN_INCLUDE=""
for path in /usr/include/rknpu2 /usr/local/include/rknpu2 /usr/include /usr/local/include; do
    if [ -f "$path/rknn_api.h" ]; then
        RKNN_INCLUDE=$path
        break
    fi
done

if [ -z "$RKNN_INCLUDE" ]; then
    echo "错误: 找不到 rknn_api.h，请安装RKNN SDK"
    echo "可从以下路径查找: /usr/include/rknpu2/rknn_api.h"
    exit 1
fi

echo "=========================================="
echo "RKNN API头文件: $RKNN_INCLUDE"
echo "=========================================="

g++ -O2 -march=armv8.2-a -o infer_cpp infer.cpp \
    -I$RKNN_INCLUDE \
    -I/usr/include/opencv4 \
    -L/usr/lib \
    -lopencv_core -lopencv_imgproc -lopencv_imgcodecs \
    -lrknnrt -lpthread

if [ $? -eq 0 ]; then
    echo "✅ 编译成功: ./infer_cpp"
    echo "  用法: ./infer_cpp /path/to/image.jpg"
else
    echo "❌ 编译失败"
fi
