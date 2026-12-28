#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) 在 RK3588 上对 ./images 批量做语义分割推理
2) 通过“修改区”一键切换 INT8 / FP16 / 自定义模型
3) 输出 mask 与 marked 结果到不同文件夹：
    ./outputs/<model_tag>/masks 与 ./outputs/<model_tag>/marked
4) 打印推理耗时与 FPS
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / 'model'
IMAGE_DIR = BASE_DIR / 'images'
OUTPUT_ROOT = BASE_DIR / 'outputs'

INT8_MODEL = MODEL_DIR / 'road_unet_224_int8.rknn'
FP16_MODEL = MODEL_DIR / 'road_unet_224_fp16.rknn'

# ==============================
# 修改区（上板时优先改这里）
# ==============================
# 模型选择：'int8' / 'fp16' / 'custom'
MODEL_MODE = 'int8'

# 当 MODEL_MODE='custom' 时生效：填写自定义 .rknn 路径
CUSTOM_MODEL_PATH = MODEL_DIR / 'road_unet_224_int8.rknn'

# 模型输入尺寸（需与训练导出一致）
INPUT_SIZE = 224

# 分割二值化阈值（越小越容易出前景，越大越保守）
THRESHOLD = 0.45

# 预热轮数（用于稳定测速）
WARMUP_ROUNDS = 8

TARGET = 'rk3588'
DEVICE_ID = '0'


class RKNNRunner:
    def __init__(self, model_path: Path):
        self.backend = None
        self.engine = None

        try:
            from rknnlite.api import RKNNLite  # type: ignore

            engine = RKNNLite(verbose=False)
            ret = engine.load_rknn(str(model_path))
            if ret != 0:
                raise RuntimeError(f'RKNNLite load_rknn failed: {ret}')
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
        input_4d = np.expand_dims(rgb_uint8, axis=0)  # NHWC
        return self.engine.inference(inputs=[input_4d])

    def release(self):
        if self.engine is not None:
            self.engine.release()
            self.engine = None


def preprocess(bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    return rgb.astype(np.uint8), (h, w)


def postprocess(output, original_hw: Tuple[int, int], threshold: float) -> np.ndarray:
    out = output[0] if isinstance(output, list) else output
    arr = np.array(out)
    if arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3:
        arr = arr[0]

    arr = arr.astype(np.float32)
    if arr.min() < 0.0 or arr.max() > 1.0:
        arr = 1.0 / (1.0 + np.exp(-arr))

    mask = (arr > threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def draw_marked_region(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    marked = bgr.copy()
    green = np.zeros_like(marked)
    green[:, :] = (0, 255, 0)
    region = mask > 0
    if np.any(region):
        src = marked[region].astype(np.float32)
        ovl = green[region].astype(np.float32)
        marked[region] = np.clip(src * 0.60 + ovl * 0.40, 0, 255).astype(np.uint8)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(marked, contours, -1, (0, 0, 255), 2)
    return marked


def resolve_model() -> Tuple[Path, str]:
    if MODEL_MODE == 'custom':
        p = Path(CUSTOM_MODEL_PATH).expanduser().resolve()
        return p, p.stem
    if MODEL_MODE == 'fp16':
        return FP16_MODEL, 'fp16'
    return INT8_MODEL, 'int8'


def main():
    model_path, model_tag = resolve_model()
    if not model_path.exists():
        raise FileNotFoundError(f'模型不存在: {model_path}')
    if not IMAGE_DIR.exists():
        raise FileNotFoundError(f'图片目录不存在: {IMAGE_DIR}')

    out_root = OUTPUT_ROOT / model_tag
    out_mask_dir = out_root / 'masks'
    out_marked_dir = out_root / 'marked'
    out_mask_dir.mkdir(parents=True, exist_ok=True)
    out_marked_dir.mkdir(parents=True, exist_ok=True)

    image_files = sorted([p for p in IMAGE_DIR.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
    if not image_files:
        raise RuntimeError(f'未找到图片: {IMAGE_DIR}')

    runner = RKNNRunner(model_path)
    try:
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

            mask = postprocess(outputs, original_hw, THRESHOLD)
            marked = draw_marked_region(bgr, mask)

            cv2.imwrite(str(out_mask_dir / f'{p.stem}_mask.png'), mask)
            cv2.imwrite(str(out_marked_dir / f'{p.stem}_marked.jpg'), marked)

        total_time = time.time() - total_start
        n = len(infer_times)
        avg_infer = sum(infer_times) / max(1, n)
        min_infer = min(infer_times) if infer_times else 0.0
        max_infer = max(infer_times) if infer_times else 0.0
        fps_infer = (1.0 / avg_infer) if avg_infer > 0 else 0.0
        fps_e2e = n / total_time if total_time > 0 else 0.0

        print('\n===== RK UNET TEST RESULT =====')
        print(f'model tag   : {model_tag}')
        print(f'model path  : {model_path}')
        print(f'images      : {n}')
        print(f'output_mask : {out_mask_dir}')
        print(f'output_mark : {out_marked_dir}')
        print(f'threshold   : {THRESHOLD:.3f}')
        print(f'avg infer   : {avg_infer*1000:.2f} ms')
        print(f'min/max     : {min_infer*1000:.2f} / {max_infer*1000:.2f} ms')
        print(f'fps(infer)  : {fps_infer:.2f}')
        print(f'fps(e2e)    : {fps_e2e:.2f}')

    finally:
        runner.release()


if __name__ == '__main__':
    main()
