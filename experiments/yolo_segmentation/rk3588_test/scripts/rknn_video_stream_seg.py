#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RK3588 视频流分割推理（RKNN + YOLOv8-seg）。
支持：
1) 摄像头实时推理；
2) 本地视频文件推理并可保存输出。
"""

from __future__ import annotations

# ============================= 修改区（默认参数） =============================
DEFAULT_MODEL = "../models/best_rk3588_i8_ref_20260408.rknn"
DEFAULT_SOURCE = "0"  # "0" 表示摄像头0，也可传入视频路径
DEFAULT_IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.55
MASK_THRES = 0.42
MIN_AREA = 0
ROI_TOP_RATIO = 0.0
# ============================================================================

import argparse
import importlib
from pathlib import Path

import cv2

from rknn_seg_postprocess import draw_result, letterbox, postprocess_yolov8_seg


def parse_source(src: str):
    if src.isdigit():
        return int(src)
    return src


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str((Path(__file__).resolve().parent / DEFAULT_MODEL).resolve()))
    ap.add_argument("--source", type=str, default=DEFAULT_SOURCE)
    ap.add_argument("--imgsz", type=int, default=DEFAULT_IMG_SIZE)
    ap.add_argument("--save", type=str, default="", help="输出视频路径，空则不保存")
    args = ap.parse_args()

    rknnlite_api = importlib.import_module("rknnlite.api")
    RKNNLite = getattr(rknnlite_api, "RKNNLite")

    rk = RKNNLite()
    ret = rk.load_rknn(args.model)
    if ret != 0:
        raise RuntimeError(f"load_rknn failed: {ret}")
    ret = rk.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
    if ret != 0:
        raise RuntimeError(f"init_runtime failed: {ret}")

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"open source failed: {args.source}")

    writer = None
    fps_smooth = 0.0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = cv2.getTickCount()
        lb, meta = letterbox(frame, (args.imgsz, args.imgsz))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)

        outs = rk.inference(inputs=[rgb])
        result = postprocess_yolov8_seg(
            outs,
            orig_hw=frame.shape[:2],
            meta=meta,
            conf_thres=CONF_THRES,
            iou_thres=IOU_THRES,
            mask_thres=MASK_THRES,
            min_area=MIN_AREA,
            roi_top_ratio=ROI_TOP_RATIO,
        )

        vis = draw_result(frame, result)

        dt = (cv2.getTickCount() - t0) / cv2.getTickFrequency()
        fps = 1.0 / max(dt, 1e-6)
        fps_smooth = fps if fps_smooth <= 0 else (0.9 * fps_smooth + 0.1 * fps)
        cv2.putText(vis, f"FPS: {fps_smooth:.2f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 220, 20), 2)

        if args.save:
            if writer is None:
                h, w = vis.shape[:2]
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                writer = cv2.VideoWriter(args.save, fourcc, 25.0, (w, h))
            writer.write(vis)

        cv2.imshow("rk3588 rknn seg", vis)
        key = cv2.waitKey(1) & 0xFF
        if key in (27, ord('q')):
            break

    cap.release()
    if writer is not None:
        writer.release()
    rk.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
