#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) 按 task_runtime.cpp / ar_receiver.py 的协议，从共享内存 /shm_ar_video 取视频帧
2) 使用 RKNN 分割模型推理
3) 在原图上绘制分割区域、轮廓和包围框
4) 实时显示窗口，按 q / ESC 退出

共享内存协议（16字节头）：
- uint64 fid
- int32  width
- int32  height
后续为 RGB 图像数据，大小 width*height*3
"""

from __future__ import annotations

import struct
import time
import os
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
from multiprocessing import shared_memory, resource_tracker


# ==============================
# 修改区（上板时优先改这里）
# ==============================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model' / 'road_unet_224_int8_20260703.rknn'
OUTPUT_DIR = BASE_DIR / 'outputs_shm'

SHM_NAME = 'shm_ar_video'   # 对应 C++ 里的 "/shm_ar_video"
HEADER_SIZE = 16
HEADER_STRUCT = struct.Struct('<Qii')  # fid(uint64), w(int32), h(int32)

INPUT_SIZE = 224
THRESHOLD = 0.5
WARMUP_ROUNDS = 8

SHOW_WINDOW = True
SAVE_OUTPUT = False
SAVE_EVERY_N = 30

# 在SSH启动时若你希望板卡本地屏幕显示窗口，可设为 True
FORCE_SHOW_WINDOW = True

# SSH/无桌面环境下：可自动补 DISPLAY=:0；若未强制则降级无窗口
if not os.environ.get('DISPLAY'):
    if FORCE_SHOW_WINDOW:
        os.environ['DISPLAY'] = ':0'
    else:
        SHOW_WINDOW = False


class RKNNRunner:
    def __init__(self, model_path: Path):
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

            self.engine = engine
            print('[INFO] backend = rknnlite')
        except Exception as e:
            raise RuntimeError(f'RKNN init failed: {e}')

    def infer(self, rgb_uint8: np.ndarray):
        input_4d = np.expand_dims(rgb_uint8, axis=0)  # NHWC
        return self.engine.inference(inputs=[input_4d])

    def release(self):
        if self.engine is not None:
            self.engine.release()
            self.engine = None


def unregister_shm(name: str) -> None:
    # 避免 Python 退出时误 unlink 共享内存
    try:
        resource_tracker.unregister('/' + name, 'shared_memory')
    except Exception:
        pass


def read_frame_from_shm(shm_obj: shared_memory.SharedMemory, last_fid: int):
    buf = shm_obj.buf
    if len(buf) < HEADER_SIZE:
        return None, last_fid

    header = bytes(buf[:HEADER_SIZE])
    fid, w, h = HEADER_STRUCT.unpack(header)

    if fid == last_fid:
        return None, last_fid
    if w <= 0 or h <= 0:
        return None, last_fid

    size = w * h * 3
    if HEADER_SIZE + size > len(buf):
        return None, last_fid

    # copy 一份，避免生产者覆盖
    arr = np.frombuffer(buf[HEADER_SIZE: HEADER_SIZE + size], dtype=np.uint8).copy()

    # 再次读取头，防止撕裂
    header2 = bytes(buf[:HEADER_SIZE])
    fid2, w2, h2 = HEADER_STRUCT.unpack(header2)
    if fid != fid2 or w != w2 or h != h2:
        return None, last_fid

    frame_rgb = arr.reshape((h, w, 3))
    # 与 C++/旧脚本保持一致：翻转 + RGB2BGR
    frame_rgb = cv2.flip(frame_rgb, 0)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return frame_bgr, int(fid)


def preprocess(bgr: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
    h, w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (INPUT_SIZE, INPUT_SIZE), interpolation=cv2.INTER_LINEAR)
    return rgb.astype(np.uint8), (h, w)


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
    vis = bgr.copy()

    # 半透明绿色填充
    fill = np.zeros_like(vis, dtype=np.uint8)
    fill[:] = (0, 255, 0)
    region = mask > 0
    if np.any(region):
        src = vis[region].astype(np.float32)
        ovl = fill[region].astype(np.float32)
        vis[region] = np.clip(src * 0.60 + ovl * 0.40, 0, 255).astype(np.uint8)

    # 仅保留轮廓（与本地语义分割可视化一致）
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 120:
            continue
        cv2.drawContours(vis, [cnt], -1, (0, 0, 255), 2)

    return vis


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'模型不存在: {MODEL_PATH}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print(f'[INFO] connect shm: {SHM_NAME}')
    shm = None
    while True:
        try:
            shm = shared_memory.SharedMemory(name=SHM_NAME)
            unregister_shm(SHM_NAME)
            break
        except FileNotFoundError:
            time.sleep(0.5)

    print('[INFO] shm connected')

    runner = RKNNRunner(MODEL_PATH)

    # warmup
    warm = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
    for _ in range(WARMUP_ROUNDS):
        _ = runner.infer(warm)

    last_fid = 0
    infer_times = []
    frames = 0
    t0 = time.time()
    stat_t = time.time()

    try:
        while True:
            frame_bgr, last_fid_new = read_frame_from_shm(shm, last_fid)
            if frame_bgr is None:
                if SHOW_WINDOW:
                    k = cv2.waitKey(1) & 0xFF
                    if k in (ord('q'), 27):
                        break
                time.sleep(0.001)
                continue
            last_fid = last_fid_new

            rgb, hw = preprocess(frame_bgr)

            t_infer = time.time()
            outputs = runner.infer(rgb)
            dt = time.time() - t_infer
            infer_times.append(dt)
            frames += 1

            mask = postprocess(outputs, hw)
            marked = draw_marked_region(frame_bgr, mask)

            # 文字叠加
            fps_cur = 1.0 / dt if dt > 0 else 0.0
            cv2.putText(marked, f'Infer: {dt*1000:.2f} ms  FPS: {fps_cur:.1f}', (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(marked, f'FID: {last_fid}', (12, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            if SHOW_WINDOW:
                cv2.imshow('Seg SHM Inference', marked)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27):
                    break

            if SAVE_OUTPUT and (frames % SAVE_EVERY_N == 0):
                cv2.imwrite(str(OUTPUT_DIR / f'{last_fid}_mask.png'), mask)
                cv2.imwrite(str(OUTPUT_DIR / f'{last_fid}_marked.png'), marked)

            if time.time() - stat_t >= 2.0:
                avg = float(np.mean(infer_times[-120:])) if infer_times else 0.0
                e2e = frames / max(1e-6, (time.time() - t0))
                print(f'[STAT] frames={frames} avg_infer={avg*1000:.2f}ms '
                      f'fps_infer={(1.0/avg if avg>0 else 0):.1f} fps_e2e={e2e:.1f}')
                stat_t = time.time()

    finally:
        if shm is not None:
            shm.close()
        runner.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()

        if infer_times:
            avg = float(np.mean(infer_times))
            print('\n===== SHM INFER SUMMARY =====')
            print(f'frames      : {frames}')
            print(f'avg infer   : {avg*1000:.2f} ms')
            print(f'fps(infer)  : {(1.0/avg if avg>0 else 0):.2f}')
            print(f'output dir  : {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
