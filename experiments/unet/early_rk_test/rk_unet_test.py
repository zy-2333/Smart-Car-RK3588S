#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) 固定读取 ./model/road_unet_224_int8.rknn
2) 固定读取 ./images 下的30张测试图片（或目录内全部图片）
3) 推理后固定输出到 ./outputs（PNG掩码 + 原图标注区域PNG）
4) 提供测速：单张耗时、平均耗时、平均FPS

使用：
python3 rk_unet_test.py
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


# ==============================
# 修改区（上板时通常只改这里）
# ==============================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model' / 'road_unet_224_int8.rknn'
IMAGE_DIR = BASE_DIR / 'images'
OUTPUT_DIR = BASE_DIR / 'outputs'

INPUT_SIZE = 224
THRESHOLD = 0.5
TARGET = 'rk3588'
DEVICE_ID = '0'
WARMUP_ROUNDS = 5


class RKNNRunner:
    def __init__(self, model_path: Path):
        self.backend = None
        self.engine = None

        # 优先使用板端常见的 rknnlite
        try:
            from rknnlite.api import RKNNLite  # type: ignore

            engine = RKNNLite(verbose=False)
            ret = engine.load_rknn(str(model_path))
            if ret != 0:
                raise RuntimeError(f'RKNNLite load_rknn failed: {ret}')

            # 3核并行
            ret = engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
            if ret != 0:
                raise RuntimeError(f'RKNNLite init_runtime failed: {ret}')

            self.backend = 'rknnlite'
            self.engine = engine
            print('[INFO] backend = rknnlite')
            return
        except Exception as e:
            print(f'[WARN] rknnlite 不可用，尝试 rknn.api: {e}')

        from rknn.api import RKNN  # type: ignore

        engine = RKNN(verbose=False)
        ret = engine.load_rknn(str(model_path))
        if ret != 0:
            raise RuntimeError(f'RKNN load_rknn failed: {ret}')

        ret = engine.init_runtime(target=TARGET, device_id=DEVICE_ID)
        if ret != 0:
            raise RuntimeError(f'RKNN init_runtime failed: {ret}')

        self.backend = 'rknn.api'
        self.engine = engine
        print('[INFO] backend = rknn.api')

    def infer(self, rgb_uint8: np.ndarray):
        # RKNN Runtime 需要4维输入，使用 NHWC: (1, H, W, C)
        input_4d = np.expand_dims(rgb_uint8, axis=0)
        return self.engine.inference(inputs=[input_4d])

    def release(self):
        if self.engine is not None:
            self.engine.release()
            self.engine = None


def preprocess(bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    rgb = rgb.astype(np.uint8)
    return rgb, (h, w)


def postprocess(output, original_hw: Tuple[int, int]) -> np.ndarray:
    if output is None:
        raise RuntimeError('RKNN inference returned None')
    out = output[0] if isinstance(output, list) else output
    arr = np.array(out)
    if arr.size == 0:
        raise RuntimeError('RKNN inference returned empty output')

    if arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3:
        arr = arr[0]

    arr = arr.astype(np.float32)
    if arr.min() < 0.0 or arr.max() > 1.0:
        arr = 1.0 / (1.0 + np.exp(-arr))

    mask = (arr > THRESHOLD).astype(np.uint8) * 255
    mask = cv2.resize(mask, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def draw_marked_region(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """在原图上标注分割区域：半透明填充 + 轮廓描边。"""
    marked = bgr.copy()

    # 半透明绿色填充
    green = np.zeros_like(bgr)
    green[:, :] = (0, 255, 0)
    region = mask > 0
    marked[region] = cv2.addWeighted(marked[region], 0.55, green[region], 0.45, 0)

    # 轮廓描边（红色）
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contours, -1, (0, 0, 255), 2)

    return marked


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'模型不存在: {MODEL_PATH}')
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f'图片目录不存在: {IMAGE_DIR}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    image_files = sorted([p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    if not image_files:
        raise RuntimeError(f'未找到图片: {IMAGE_DIR}')

    runner = RKNNRunner(MODEL_PATH)
    try:
        # warmup
        warmup_img = cv2.imread(str(image_files[0]), cv2.IMREAD_COLOR)
        warmup_rgb, _ = preprocess(warmup_img)
        for _ in range(WARMUP_ROUNDS):
            _ = runner.infer(warmup_rgb)

        infer_times = []
        total_start = time.time()

        for p in image_files:
            bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f'[WARN] 跳过损坏图片: {p.name}')
                continue

            rgb, original_hw = preprocess(bgr)

            t0 = time.time()
            outputs = runner.infer(rgb)
            dt = time.time() - t0
            infer_times.append(dt)

            mask = postprocess(outputs, original_hw)
            marked = draw_marked_region(bgr, mask)

            cv2.imwrite(str(OUTPUT_DIR / f'{p.stem}_mask.png'), mask)
            cv2.imwrite(str(OUTPUT_DIR / f'{p.stem}_marked.png'), marked)

        total_time = time.time() - total_start
        n = len(infer_times)

        avg_infer = sum(infer_times) / max(1, n)
        min_infer = min(infer_times) if infer_times else 0.0
        max_infer = max(infer_times) if infer_times else 0.0
        fps_infer = (1.0 / avg_infer) if avg_infer > 0 else 0.0
        fps_e2e = n / total_time if total_time > 0 else 0.0

        print('\n===== RK UNET TEST RESULT =====')
        print(f'model      : {MODEL_PATH}')
        print(f'images     : {n}')
        print(f'output_dir : {OUTPUT_DIR}')
        print(f'avg infer  : {avg_infer*1000:.2f} ms')
        print(f'min/max    : {min_infer*1000:.2f} / {max_infer*1000:.2f} ms')
        print(f'fps(infer) : {fps_infer:.2f}')
        print(f'fps(e2e)   : {fps_e2e:.2f}')

    finally:
        runner.release()


if __name__ == '__main__':
    main()
