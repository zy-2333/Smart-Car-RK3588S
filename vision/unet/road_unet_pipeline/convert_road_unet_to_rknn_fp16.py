#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明
--------
将 road_unet ONNX 转换为 RKNN（非量化 FP16），用于 RK3588 NPU 推理对比。

脚本完成的工作：
1) 加载 ONNX
2) 配置 mean/std 与目标平台 rk3588
3) 构建非量化（FP16）RKNN
4) 导出 .rknn
"""

from __future__ import annotations

from pathlib import Path

from rknn.api import RKNN


# ==============================
# 修改区：路径与转换参数
# ==============================
ONNX_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_7_3_20260703/road_unet_224.onnx'
RKNN_OUT_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_7_3_20260703/road_unet_224_fp16.rknn'
INPUT_SIZE = 224
TARGET_PLATFORM = 'rk3588'


def convert() -> None:
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f'ONNX 不存在: {ONNX_PATH}')

    rknn = RKNN(verbose=True)

    print('[1/4] config')
    rknn.config(
        target_platform=TARGET_PLATFORM,
        mean_values=[[123.675, 116.28, 103.53]],
        std_values=[[58.395, 57.12, 57.375]],
        optimization_level=3,
    )

    print('[2/4] load onnx')
    ret = rknn.load_onnx(
        model=str(ONNX_PATH),
        inputs=['input'],
        input_size_list=[[1, 3, INPUT_SIZE, INPUT_SIZE]],
        outputs=['output'],
    )
    if ret != 0:
        raise RuntimeError(f'load_onnx 失败，ret={ret}')

    print('[3/4] build fp16(no quant)')
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f'build 失败，ret={ret}')

    print('[4/4] export rknn')
    RKNN_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ret = rknn.export_rknn(str(RKNN_OUT_PATH))
    if ret != 0:
        raise RuntimeError(f'export_rknn 失败，ret={ret}')

    rknn.release()

    print('[OK] FP16 RKNN 导出成功')
    print(f'onnx : {ONNX_PATH}')
    print(f'rknn : {RKNN_OUT_PATH}')


if __name__ == '__main__':
    convert()
