#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明
--------
在 RK3588 上使用 NPU 执行 road_unet.rknn 推理（单图/视频/摄像头）。

脚本完成的工作：
1) 加载 RKNN 模型（优先 rknnlite，回退 rknn.api）
2) 预处理：BGR->RGB, resize 到 224, uint8
3) NPU 推理，输出 mask logits/prob
4) sigmoid + 阈值二值化，恢复到原图尺寸
5) 可视化叠加并保存输出

可修改参数（优先改这里）
------------------------
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np


# ==============================
# 修改区：默认路径与参数
# ==============================

DEFAULT_RKNN_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet/road_unet_224_int8.rknn'
DEFAULT_IMAGE_PATH = Path(__file__).resolve().parents[1] / 'data/road_dataset/images/test'
DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet/infer_outputs'

INPUT_SIZE = 224
THRESHOLD = 0.5
TARGET = 'rk3588'
DEVICE_ID = '0'


class RKNNRunner:
    def __init__(self, model_path: Path, target: str = TARGET, device_id: str = DEVICE_ID):
        self.model_path = str(model_path)
        self.target = target
        self.device_id = device_id
        self.backend = None
        self.engine = None

        # 1) 优先 rknnlite
        try:
            from rknnlite.api import RKNNLite  # type: ignore

            lite = RKNNLite(verbose=False)
            ret = lite.load_rknn(self.model_path)
            if ret != 0:
                raise RuntimeError(f'RKNNLite load_rknn failed: {ret}')
            ret = lite.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
            if ret != 0:
                raise RuntimeError(f'RKNNLite init_runtime failed: {ret}')

            self.backend = 'rknnlite'
            self.engine = lite
            print('[INFO] 使用后端: rknnlite')
            return
        except Exception as e:
            print(f'[WARN] rknnlite 不可用，尝试 rknn.api。原因: {e}')

        # 2) 回退 rknn.api
        from rknn.api import RKNN  # type: ignore

        rknn = RKNN(verbose=False)
        ret = rknn.load_rknn(self.model_path)
        if ret != 0:
            raise RuntimeError(f'RKNN load_rknn failed: {ret}')

        try:
            ret = rknn.init_runtime(target=target, device_id=device_id)
            if ret != 0:
                raise RuntimeError(f'RKNN init_runtime failed: {ret}')
        except Exception as e:
            print(f'[WARN] 指定目标初始化失败，尝试模拟器 init_runtime()。原因: {e}')
            ret = rknn.init_runtime()
            if ret != 0:
                raise RuntimeError(f'RKNN init_runtime(simulator) failed: {ret}')

        self.backend = 'rknn'
        self.engine = rknn
        print('[INFO] 使用后端: rknn.api')

    def infer(self, input_image_uint8: np.ndarray):
        # input_image_uint8: HWC, RGB, uint8
        if self.backend == 'rknnlite':
            return self.engine.inference(inputs=[input_image_uint8])
        return self.engine.inference(inputs=[input_image_uint8])

    def release(self):
        if self.engine is not None:
            self.engine.release()
            self.engine = None


def preprocess_bgr(frame_bgr: np.ndarray, input_size: int) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = frame_bgr.shape[:2]
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR)
    rgb = rgb.astype(np.uint8)
    return rgb, (h, w)


def postprocess_to_mask(output, original_hw: Tuple[int, int], threshold: float) -> np.ndarray:
    # 兼容输出格式：[1,1,H,W] / [1,H,W] / [H,W]
    if isinstance(output, list):
        out = output[0]
    else:
        out = output

    arr = np.array(out)
    if arr.ndim == 4:
        arr = arr[0, 0]
    elif arr.ndim == 3:
        arr = arr[0]

    arr = arr.astype(np.float32)

    # 如果是 logits，做 sigmoid
    if arr.min() < 0.0 or arr.max() > 1.0:
        arr = 1.0 / (1.0 + np.exp(-arr))

    mask = (arr > threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (original_hw[1], original_hw[0]), interpolation=cv2.INTER_NEAREST)
    return mask


def overlay_mask(frame_bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    color = cv2.applyColorMap(mask, cv2.COLORMAP_JET)
    return cv2.addWeighted(frame_bgr, 0.7, color, 0.3, 0)


def run_single_image(runner: RKNNRunner, image_path: Path, out_dir: Path, threshold: float):
    frame = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if frame is None:
        raise RuntimeError(f'读取图片失败: {image_path}')

    input_rgb, orig_hw = preprocess_bgr(frame, INPUT_SIZE)

    t0 = time.time()
    outputs = runner.infer(input_rgb)
    dt = time.time() - t0

    mask = postprocess_to_mask(outputs, orig_hw, threshold)
    vis = overlay_mask(frame, mask)

    out_dir.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_dir / f'{image_path.stem}_mask.png'), mask)
    cv2.imwrite(str(out_dir / f'{image_path.stem}_overlay.jpg'), vis)

    fps = 1.0 / dt if dt > 0 else 0.0
    print(f'[OK] {image_path.name}  time={dt*1000:.2f}ms  fps={fps:.2f}')


def main():
    parser = argparse.ArgumentParser(description='RK3588 Road UNet RKNN inference')
    parser.add_argument('--model', type=str, default=str(DEFAULT_RKNN_PATH), help='rknn model path')
    parser.add_argument('--image', type=str, default='', help='single image path')
    parser.add_argument('--image_dir', type=str, default=str(DEFAULT_IMAGE_PATH), help='batch image dir')
    parser.add_argument('--out_dir', type=str, default=str(DEFAULT_OUTPUT_DIR), help='output dir')
    parser.add_argument('--threshold', type=float, default=THRESHOLD, help='binary threshold')
    args = parser.parse_args()

    model_path = Path(args.model)
    out_dir = Path(args.out_dir)

    if not model_path.exists():
        raise FileNotFoundError(f'模型不存在: {model_path}')

    runner = RKNNRunner(model_path)
    try:
        if args.image:
            run_single_image(runner, Path(args.image), out_dir, args.threshold)
        else:
            image_dir = Path(args.image_dir)
            files = sorted([p for p in image_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
            if not files:
                raise RuntimeError(f'目录中无图片: {image_dir}')
            for p in files:
                run_single_image(runner, p, out_dir, args.threshold)
    finally:
        runner.release()


if __name__ == '__main__':
    main()
