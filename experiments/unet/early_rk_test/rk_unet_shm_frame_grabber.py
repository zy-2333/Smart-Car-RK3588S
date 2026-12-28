#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) 按 task_runtime/ar_receiver 协议从共享内存 `shm_ar_video` 读取实时视频帧
2) 按设定抓帧率保存图片（仅抓帧，不做模型推理）
3) 可选实时预览与状态打印
4) 按 q / ESC 退出

共享内存协议（16字节头）：
- uint64 fid
- int32  width
- int32  height
后续为 RGB 图像数据（width * height * 3）
"""

from __future__ import annotations

import os
import struct
import time
from pathlib import Path

import cv2
import numpy as np
from multiprocessing import shared_memory, resource_tracker


# ==============================
# 修改区（上板时优先改这里）
# ==============================
BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / 'captured_frames'

SHM_NAME = 'shm_ar_video'   # 对应 C++ 里的 /shm_ar_video
HEADER_SIZE = 16
HEADER_STRUCT = struct.Struct('<Qii')  # fid(uint64), w(int32), h(int32)

SAVE_FPS = 5.0              # 抓帧率：每秒保存几张
MAX_SAVE_FRAMES = 0         # 0=不限制；>0 时达到数量后自动退出
JPEG_QUALITY = 95           # jpg质量

SHOW_WINDOW = True          # 是否显示预览窗口
FORCE_SHOW_WINDOW = True    # SSH下自动补 DISPLAY=:0
PRINT_EVERY_SEC = 2.0       # 统计打印间隔（秒）


if not os.environ.get('DISPLAY'):
    if FORCE_SHOW_WINDOW:
        os.environ['DISPLAY'] = ':0'
    else:
        SHOW_WINDOW = False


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

    # 二次校验，避免读到撕裂帧
    header2 = bytes(buf[:HEADER_SIZE])
    fid2, w2, h2 = HEADER_STRUCT.unpack(header2)
    if fid != fid2 or w != w2 or h != h2:
        return None, last_fid

    frame_rgb = arr.reshape((h, w, 3))
    # 与现有链路保持一致：flip + RGB2BGR
    frame_rgb = cv2.flip(frame_rgb, 0)
    frame_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    return frame_bgr, int(fid)


def main() -> None:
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

    print(f'[INFO] shm connected, output: {OUTPUT_DIR}')
    print(f'[INFO] save fps={SAVE_FPS}, max_frames={MAX_SAVE_FRAMES if MAX_SAVE_FRAMES > 0 else "unlimited"}')

    last_fid = 0
    recv_frames = 0
    saved_frames = 0

    t_start = time.time()
    t_last_stat = time.time()
    t_last_save = 0.0
    save_interval = 1.0 / max(1e-6, SAVE_FPS)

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
            recv_frames += 1
            now = time.time()

            # 按目标抓帧率保存
            if now - t_last_save >= save_interval:
                out_name = f'{last_fid:010d}.jpg'
                out_path = OUTPUT_DIR / out_name
                cv2.imwrite(str(out_path), frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), int(JPEG_QUALITY)])
                saved_frames += 1
                t_last_save = now

            if SHOW_WINDOW:
                vis = frame_bgr.copy()
                cv2.putText(vis, f'FID: {last_fid}', (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 0), 2)
                cv2.putText(vis, f'Recv: {recv_frames}  Saved: {saved_frames}', (12, 62), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
                cv2.putText(vis, f'Target Save FPS: {SAVE_FPS:.2f}', (12, 94), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
                cv2.imshow('SHM Frame Grabber', vis)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord('q'), 27):
                    break

            if now - t_last_stat >= PRINT_EVERY_SEC:
                elapsed = max(1e-6, now - t_start)
                recv_fps = recv_frames / elapsed
                save_fps = saved_frames / elapsed
                print(f'[STAT] recv={recv_frames} saved={saved_frames} recv_fps={recv_fps:.2f} save_fps={save_fps:.2f}')
                t_last_stat = now

            if MAX_SAVE_FRAMES > 0 and saved_frames >= MAX_SAVE_FRAMES:
                print('[INFO] reached MAX_SAVE_FRAMES, exit.')
                break

    finally:
        if shm is not None:
            shm.close()
        if SHOW_WINDOW:
            cv2.destroyAllWindows()

        elapsed = max(1e-6, time.time() - t_start)
        print('\n===== FRAME GRAB SUMMARY =====')
        print(f'output dir : {OUTPUT_DIR}')
        print(f'recv frames : {recv_frames}')
        print(f'saved frame : {saved_frames}')
        print(f'recv fps    : {recv_frames / elapsed:.2f}')
        print(f'save fps    : {saved_frames / elapsed:.2f}')


if __name__ == '__main__':
    main()
