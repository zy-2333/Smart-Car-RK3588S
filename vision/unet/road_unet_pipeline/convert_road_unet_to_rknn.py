#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明
--------
将 road_unet ONNX 转换为 RKNN（INT8 量化），用于 RK3588 NPU 推理。

脚本完成的工作：
1) 从训练集图片生成 RKNN 量化校准列表（dataset.txt）
2) 调用 RKNN Toolkit2 加载 ONNX
3) 配置 mean/std 与目标平台 rk3588
4) 构建 INT8 模型并导出 .rknn

可修改参数（优先改这里）
------------------------
"""

from __future__ import annotations

import random
from pathlib import Path
from typing import List

from rknn.api import RKNN


# ==============================
# 修改区：路径与转换参数
# ==============================

ONNX_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_5_and_7_20260704/road_unet_224.onnx'
RKNN_OUT_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_5_and_7_20260704/road_unet_224_int8.rknn'

# 从该目录抽样生成量化校准集（建议用训练集）
CALIB_IMAGE_DIR = Path(__file__).resolve().parents[1] / 'data/road_dataset_5_and_7/images/train'
CALIB_TXT_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_5_and_7_20260704/calib_dataset.txt'
CALIB_NUM_SAMPLES = 300
CALIB_SEED = 42

# 输入尺寸（需与训练导出一致）
INPUT_SIZE = 224

# RKNN 目标平台
TARGET_PLATFORM = 'rk3588'

# 是否 INT8 量化
DO_QUANTIZATION = True


def build_calib_txt(image_dir: Path, out_txt: Path, num_samples: int, seed: int) -> List[Path]:
    files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    if len(files) == 0:
        raise RuntimeError(f'未找到校准图片: {image_dir}')

    random.seed(seed)
    random.shuffle(files)
    picked = files[: min(num_samples, len(files))]

    out_txt.parent.mkdir(parents=True, exist_ok=True)
    with out_txt.open('w', encoding='utf-8') as f:
        for p in picked:
            f.write(str(p.resolve()) + '\n')

    return picked


def convert() -> None:
    if not ONNX_PATH.exists():
        raise FileNotFoundError(f'ONNX 不存在: {ONNX_PATH}')

    picked = build_calib_txt(CALIB_IMAGE_DIR, CALIB_TXT_PATH, CALIB_NUM_SAMPLES, CALIB_SEED)
    print(f'校准样本数量: {len(picked)}')
    print(f'校准列表文件: {CALIB_TXT_PATH}')

    rknn = RKNN(verbose=True)

    print('[1/4] config')
    rknn.config(
        target_platform=TARGET_PLATFORM,
        mean_values=[[123.675, 116.28, 103.53]],
        std_values=[[58.395, 57.12, 57.375]],
        quantized_dtype='asymmetric_quantized-8',
        quantized_algorithm='normal',
        quantized_method='channel',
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

    print('[3/4] build')
    ret = rknn.build(do_quantization=DO_QUANTIZATION, dataset=str(CALIB_TXT_PATH))
    if ret != 0:
        raise RuntimeError(f'build 失败，ret={ret}')

    print('[4/4] export rknn')
    RKNN_OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    ret = rknn.export_rknn(str(RKNN_OUT_PATH))
    if ret != 0:
        raise RuntimeError(f'export_rknn 失败，ret={ret}')

    rknn.release()

    print('[OK] RKNN 导出成功')
    print(f'onnx : {ONNX_PATH}')
    print(f'rknn : {RKNN_OUT_PATH}')


if __name__ == '__main__':
    convert()
