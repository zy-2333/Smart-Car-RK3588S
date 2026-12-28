#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) RKNN YOLOv8-seg 输出后处理（output0 + output1 -> 实例掩码）。
2) 提供 letterbox 与逆变换，保证 box/mask 坐标一致。
3) 提供可视化辅助函数，便于快速检查结果。
"""

from __future__ import annotations

# ============================= 修改区（默认参数） =============================
NUM_CLASSES = 1
MASK_DIM = 32
MASK_CROP_TO_BOX = True
# ============================================================================

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class LetterboxMeta:
    ratio: float
    left: int
    top: int
    new_w: int
    new_h: int
    in_w: int
    in_h: int


def letterbox(img_bgr: np.ndarray, new_shape=(640, 640), color=(114, 114, 114)):
    h0, w0 = img_bgr.shape[:2]
    in_w, in_h = int(new_shape[0]), int(new_shape[1])

    r = min(in_w / w0, in_h / h0)
    new_w = int(round(w0 * r))
    new_h = int(round(h0 * r))

    dw = in_w - new_w
    dh = in_h - new_h
    left = int(round(dw / 2 - 0.1))
    right = int(round(dw / 2 + 0.1))
    top = int(round(dh / 2 - 0.1))
    bottom = int(round(dh / 2 + 0.1))

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    return out, LetterboxMeta(r, left, top, new_w, new_h, in_w, in_h)


def _sigmoid(x: np.ndarray):
    return 1.0 / (1.0 + np.exp(-x))


def _xywh2xyxy(x: np.ndarray):
    y = x.copy()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def _nms(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thres: float):
    if boxes_xyxy.size == 0:
        return []
    x1, y1, x2, y2 = boxes_xyxy[:, 0], boxes_xyxy[:, 1], boxes_xyxy[:, 2], boxes_xyxy[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        if order.size == 1:
            break
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


def postprocess_yolov8_seg(
    outputs: list[np.ndarray],
    orig_hw: tuple[int, int],
    meta: LetterboxMeta,
    conf_thres=0.25,
    iou_thres=0.55,
    mask_thres=0.42,
    min_area=0,
    roi_top_ratio=0.0,
) -> dict[str, Any]:
    """将 RKNN 两路输出解码为 box、scores、instance_masks、merged_mask。"""
    h0, w0 = orig_hw
    if len(outputs) < 2:
        raise ValueError("outputs length < 2")

    out0 = np.asarray(outputs[0])
    out1 = np.asarray(outputs[1])

    # det: [1, C, N] -> [N, C]
    det = out0[0]
    if det.shape[0] < det.shape[1]:
        det = det.transpose(1, 0)

    # proto: [1, 32, H, W]
    proto = out1[0]
    if proto.shape[0] != MASK_DIM:
        # fallback: [H,W,32]
        proto = proto.transpose(2, 0, 1)

    c = det.shape[1]
    nc = c - 4 - MASK_DIM
    if nc <= 0:
        raise ValueError(f"invalid channels: C={c}, nc={nc}")

    boxes_xywh = det[:, :4]
    cls_scores = det[:, 4:4 + nc]
    coeff = det[:, 4 + nc:4 + nc + MASK_DIM]

    # score处理：兼容已激活或logit
    if cls_scores.max() > 1.0 or cls_scores.min() < 0.0:
        cls_scores = _sigmoid(cls_scores)

    scores = cls_scores.max(axis=1)
    class_ids = cls_scores.argmax(axis=1)

    keep = scores >= float(conf_thres)
    boxes_xywh, coeff, scores, class_ids = boxes_xywh[keep], coeff[keep], scores[keep], class_ids[keep]

    if boxes_xywh.shape[0] == 0:
        z = np.zeros((h0, w0), dtype=np.uint8)
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "class_ids": np.zeros((0,), dtype=np.int32),
            "instance_masks": np.zeros((0, h0, w0), dtype=np.uint8),
            "merged_mask": z,
        }

    boxes_xyxy = _xywh2xyxy(boxes_xywh)
    keep_nms = _nms(boxes_xyxy, scores, float(iou_thres))
    boxes_xyxy, coeff, scores, class_ids = boxes_xyxy[keep_nms], coeff[keep_nms], scores[keep_nms], class_ids[keep_nms]

    # box逆变换
    boxes_xyxy[:, [0, 2]] -= meta.left
    boxes_xyxy[:, [1, 3]] -= meta.top
    boxes_xyxy[:, :4] /= max(meta.ratio, 1e-6)
    boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, w0 - 1)
    boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, w0 - 1)
    boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, h0 - 1)
    boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, h0 - 1)

    # mask解码
    c_proto, mh, mw = proto.shape
    proto_flat = proto.reshape(c_proto, -1)
    masks = _sigmoid(coeff @ proto_flat).reshape(-1, mh, mw)

    out_masks = np.zeros((masks.shape[0], h0, w0), dtype=np.uint8)
    for i in range(masks.shape[0]):
        m = cv2.resize(masks[i], (meta.in_w, meta.in_h), interpolation=cv2.INTER_LINEAR)
        m = m[meta.top:meta.top + meta.new_h, meta.left:meta.left + meta.new_w]
        if m.size == 0:
            continue
        m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
        m = (m > float(mask_thres)).astype(np.uint8) * 255

        if MASK_CROP_TO_BOX and i < boxes_xyxy.shape[0]:
            x1, y1, x2, y2 = boxes_xyxy[i]
            x1 = int(np.clip(np.floor(x1), 0, w0 - 1))
            y1 = int(np.clip(np.floor(y1), 0, h0 - 1))
            x2 = int(np.clip(np.ceil(x2), 0, w0 - 1))
            y2 = int(np.clip(np.ceil(y2), 0, h0 - 1))
            if x2 > x1 and y2 > y1:
                mm = np.zeros_like(m)
                mm[y1:y2 + 1, x1:x2 + 1] = m[y1:y2 + 1, x1:x2 + 1]
                m = mm
            else:
                m[:] = 0

        if roi_top_ratio > 0:
            y0 = int(float(roi_top_ratio) * h0)
            m[:y0, :] = 0
        if min_area > 0:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            mm = np.zeros_like(m)
            for k in range(1, n):
                if int(stats[k, cv2.CC_STAT_AREA]) >= int(min_area):
                    mm[labels == k] = 255
            m = mm

        out_masks[i] = m

    merged = np.max(out_masks, axis=0) if out_masks.shape[0] else np.zeros((h0, w0), dtype=np.uint8)

    return {
        "boxes": boxes_xyxy.astype(np.float32),
        "scores": scores.astype(np.float32),
        "class_ids": class_ids.astype(np.int32),
        "instance_masks": out_masks,
        "merged_mask": merged,
    }


def draw_result(img_bgr: np.ndarray, result: dict[str, Any], alpha=0.35):
    vis = img_bgr.copy()
    m = result.get("merged_mask")
    if m is not None and m.size > 0:
        layer = np.zeros_like(vis)
        layer[m > 0] = (60, 200, 60)
        vis = cv2.addWeighted(vis, 1.0, layer, alpha, 0)

    boxes = result.get("boxes", np.zeros((0, 4)))
    scores = result.get("scores", np.zeros((0,)))
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(vis, f"road {float(scores[i]):.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis
