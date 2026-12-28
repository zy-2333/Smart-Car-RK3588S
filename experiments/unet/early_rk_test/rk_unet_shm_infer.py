#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：基于共享内存接收视频帧，执行 RKNN 分割推理，并实时显示“画框+掩码”结果。

说明：
1) 优先尝试复用同目录 ar_receiver.py（如果存在）
2) 若未找到可用接收器，则回退到 Python shared_memory 直连模式
3) 显示窗口支持按 q 退出

输出：
- 实时窗口：Segmentation SHM Stream
- 可选保存：OUTPUT_DIR 下保存 mask / marked 图片
"""

from __future__ import annotations

import struct
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


# ==============================
# 修改区：路径与共享内存参数
# ==============================
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model' / 'road_unet_224_int8.rknn'
OUTPUT_DIR = BASE_DIR / 'outputs_shm'

# 共享内存参数（回退模式使用）
META_SHM_NAME = 'task_runtime_meta'
FRAME_SHM_NAME = 'task_runtime_frame'

# meta结构（小端）:
# uint32 magic
# uint32 width
# uint32 height
# uint32 channels
# uint64 frame_id
# uint64 timestamp_ms
# uint32 data_size
# uint32 reserved
META_STRUCT = struct.Struct('<IIIIQQII')
META_MAGIC = 0x5A5AA5A5

INPUT_SIZE = 224
THRESHOLD = 0.5
TARGET = 'rk3588'
DEVICE_ID = '0'
WARMUP_ROUNDS = 8

SHOW_WINDOW = True
SAVE_OUTPUT = False
SAVE_EVERY_N = 10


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
        # NHWC 4D
        input_4d = np.expand_dims(rgb_uint8, axis=0)
        return self.engine.inference(inputs=[input_4d])

    def release(self):
        if self.engine is not None:
            self.engine.release()
            self.engine = None


@dataclass
class FramePacket:
    frame: np.ndarray
    frame_id: int
    ts_ms: int


class BaseReceiver:
    def read(self) -> Optional[FramePacket]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class PythonShmReceiver(BaseReceiver):
    """回退接收器：直接读取 named shared memory。"""

    def __init__(self, meta_name: str, frame_name: str):
        from multiprocessing import shared_memory

        self.meta_shm = shared_memory.SharedMemory(name=meta_name)
        self.frame_shm = shared_memory.SharedMemory(name=frame_name)
        self._last_id = -1

    def read(self) -> Optional[FramePacket]:
        meta_buf = self.meta_shm.buf
        raw = bytes(meta_buf[: META_STRUCT.size])
        magic, w, h, c, fid1, ts_ms, data_size, _ = META_STRUCT.unpack(raw)

        if magic != META_MAGIC or w <= 0 or h <= 0 or c not in (1, 3):
            return None
        if data_size <= 0 or data_size > len(self.frame_shm.buf):
            return None
        if fid1 == self._last_id:
            return None

        # 拷贝帧数据
        frame_raw = self.frame_shm.buf[:data_size]
        arr = np.frombuffer(frame_raw, dtype=np.uint8).copy()

        # 再读一次 frame_id，避免写线程覆盖导致撕裂
        raw2 = bytes(meta_buf[: META_STRUCT.size])
        _, w2, h2, c2, fid2, ts2, data_size2, _ = META_STRUCT.unpack(raw2)
        if fid1 != fid2 or w != w2 or h != h2 or c != c2 or data_size != data_size2:
            return None

        expect = w * h * c
        if arr.size < expect:
            return None

        frame = arr[:expect].reshape((h, w, c)) if c == 3 else arr[: expect].reshape((h, w))
        if c == 1:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)

        self._last_id = fid2
        return FramePacket(frame=frame, frame_id=int(fid2), ts_ms=int(ts2))

    def close(self) -> None:
        try:
            self.meta_shm.close()
        except Exception:
            pass
        try:
            self.frame_shm.close()
        except Exception:
            pass


def build_receiver() -> BaseReceiver:
    # 1) 优先使用 ar_receiver.py
    try:
        import ar_receiver  # type: ignore

        candidates = ['ARReceiver', 'SharedMemoryReceiver', 'Receiver', 'ARReceiverClient']
        methods = ['read', 'recv', 'get_frame', 'get_latest_frame', 'read_frame']

        for cls_name in candidates:
            if hasattr(ar_receiver, cls_name):
                cls = getattr(ar_receiver, cls_name)
                obj = cls()  # 默认构造

                # 包装统一接口
                class _Wrap(BaseReceiver):
                    def __init__(self, o):
                        self.o = o
                        self._last_id = -1

                    def read(self) -> Optional[FramePacket]:
                        for m in methods:
                            if hasattr(self.o, m):
                                ret = getattr(self.o, m)()
                                if ret is None:
                                    return None

                                # 兼容多种返回：frame 或 (frame, id) 或 (frame,id,ts)
                                if isinstance(ret, tuple):
                                    if len(ret) == 3:
                                        frame, fid, ts = ret
                                    elif len(ret) == 2:
                                        frame, fid = ret
                                        ts = int(time.time() * 1000)
                                    else:
                                        frame = ret[0]
                                        fid = int(time.time() * 1000)
                                        ts = int(time.time() * 1000)
                                else:
                                    frame = ret
                                    fid = int(time.time() * 1000)
                                    ts = int(time.time() * 1000)

                                if frame is None:
                                    return None
                                if isinstance(frame, np.ndarray) and frame.ndim == 2:
                                    frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2BGR)
                                if not isinstance(frame, np.ndarray):
                                    return None
                                if int(fid) == self._last_id:
                                    return None
                                self._last_id = int(fid)
                                return FramePacket(frame=frame, frame_id=int(fid), ts_ms=int(ts))
                        return None

                    def close(self) -> None:
                        for m in ['close', 'release', 'stop']:
                            if hasattr(self.o, m):
                                try:
                                    getattr(self.o, m)()
                                except Exception:
                                    pass

                print('[INFO] receiver backend = ar_receiver.py')
                return _Wrap(obj)
    except Exception as e:
        print(f'[WARN] ar_receiver backend unavailable: {e}')

    # 2) 回退直连共享内存
    print('[INFO] receiver backend = Python shared_memory fallback')
    return PythonShmReceiver(META_SHM_NAME, FRAME_SHM_NAME)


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


def draw_marked_with_boxes(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    vis = bgr.copy()

    # 区域填充
    fill = np.zeros_like(vis)
    fill[:, :] = (0, 255, 0)
    region = mask > 0
    vis[region] = cv2.addWeighted(vis[region], 0.55, fill[region], 0.45, 0)

    # 轮廓+包围框
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for cnt in contours:
        area = cv2.contourArea(cnt)
        if area < 120:
            continue
        x, y, w, h = cv2.boundingRect(cnt)
        cv2.drawContours(vis, [cnt], -1, (0, 0, 255), 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), (255, 200, 0), 2)

    return vis


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f'模型不存在: {MODEL_PATH}')

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    runner = RKNNRunner(MODEL_PATH)
    receiver = build_receiver()

    infer_times = []
    frame_count = 0
    t_start = time.time()
    last_print = time.time()

    try:
        # warmup
        warm_img = np.zeros((INPUT_SIZE, INPUT_SIZE, 3), dtype=np.uint8)
        for _ in range(WARMUP_ROUNDS):
            _ = runner.infer(warm_img)

        while True:
            pkt = receiver.read()
            if pkt is None:
                if SHOW_WINDOW:
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord('q'):
                        break
                time.sleep(0.002)
                continue

            bgr = pkt.frame
            rgb, hw = preprocess(bgr)

            t0 = time.time()
            outputs = runner.infer(rgb)
            dt = time.time() - t0
            infer_times.append(dt)
            frame_count += 1

            mask = postprocess(outputs, hw)
            marked = draw_marked_with_boxes(bgr, mask)

            # 显示信息
            cur_fps = 1.0 / dt if dt > 0 else 0.0
            cv2.putText(marked, f'Infer: {dt*1000:.2f} ms  FPS: {cur_fps:.1f}', (12, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(marked, f'FrameID: {pkt.frame_id}', (12, 62),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)

            if SHOW_WINDOW:
                cv2.imshow('Segmentation SHM Stream', marked)
                key = cv2.waitKey(1) & 0xFF
                if key == ord('q'):
                    break

            if SAVE_OUTPUT and (frame_count % SAVE_EVERY_N == 0):
                cv2.imwrite(str(OUTPUT_DIR / f'{pkt.frame_id}_mask.png'), mask)
                cv2.imwrite(str(OUTPUT_DIR / f'{pkt.frame_id}_marked.png'), marked)

            now = time.time()
            if now - last_print >= 2.0:
                avg_infer = float(np.mean(infer_times[-120:])) if infer_times else 0.0
                e2e_fps = frame_count / max(1e-6, (now - t_start))
                print(f'[STAT] frames={frame_count} avg_infer={avg_infer*1000:.2f}ms '
                      f'fps_infer={(1.0/avg_infer if avg_infer>0 else 0):.1f} fps_e2e={e2e_fps:.1f}')
                last_print = now

    finally:
        receiver.close()
        runner.release()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()

        if infer_times:
            avg = float(np.mean(infer_times))
            print('\n===== SHM INFER SUMMARY =====')
            print(f'frames      : {frame_count}')
            print(f'avg infer   : {avg*1000:.2f} ms')
            print(f'fps(infer)  : {(1.0/avg if avg>0 else 0):.2f}')
            print(f'output dir  : {OUTPUT_DIR}')


if __name__ == '__main__':
    main()
