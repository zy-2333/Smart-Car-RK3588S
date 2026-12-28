from __future__ import annotations

"""
RKNN YOLOv8-seg（车道轮廓）后处理工具。

适配常见 RKNN 输出：
- det:   [1, C, N] 或 [1, N, C]，其中 C = 4 + nc + 32
- proto: [1, 32, H, W]

默认按单类车道（nc=1）工作，也支持自动推断 nc。
仅依赖 numpy + opencv。
"""

from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np


@dataclass
class PreprocessMeta:
    ratio: float
    left: int
    top: int
    new_w: int
    new_h: int
    in_w: int
    in_h: int


class LaneTemporalFilter:
    """对合并车道掩码做时序平滑，降低抖动。"""

    def __init__(self, alpha: float = 0.4):
        self.alpha = float(alpha)
        self._prev: np.ndarray | None = None

    def apply(self, mask_u8: np.ndarray) -> np.ndarray:
        cur = (mask_u8.astype(np.float32) / 255.0)
        if self._prev is None or self._prev.shape != cur.shape:
            self._prev = cur
        else:
            self._prev = self.alpha * cur + (1.0 - self.alpha) * self._prev
        return (self._prev > 0.5).astype(np.uint8) * 255


# -------------------- 预处理 --------------------
def letterbox(
    img_bgr: np.ndarray,
    new_shape: tuple[int, int] = (640, 640),
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, PreprocessMeta]:
    """等比例缩放 + padding，返回 NHWC 输入图与反变换元数据。"""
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

    meta = PreprocessMeta(
        ratio=r,
        left=left,
        top=top,
        new_w=new_w,
        new_h=new_h,
        in_w=in_w,
        in_h=in_h,
    )
    return out, meta


# -------------------- 后处理核心 --------------------
def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = x.copy()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def _nms(boxes: np.ndarray, scores: np.ndarray, iou_thres: float) -> list[int]:
    if boxes.size == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]

    keep: list[int] = []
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
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union

        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


def _parse_outputs(outputs: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """从 RKNN outputs 中识别 det 与 proto。"""
    det = None
    proto = None

    for out in outputs:
        arr = np.asarray(out)
        if arr.ndim == 4 and 32 in arr.shape:
            # [1, 32, H, W] 或 [1, H, W, 32]
            if arr.shape[1] == 32:
                proto = arr[0]
            elif arr.shape[-1] == 32:
                proto = arr[0].transpose(2, 0, 1)
        elif arr.ndim == 3:
            det = arr[0]

    if det is None or proto is None:
        raise ValueError("无法从 outputs 中识别 det/proto，请检查模型输出顺序与维度。")

    # 统一为 [N, C]
    if det.shape[0] < det.shape[1]:  # 常见 [C, N]
        det = det.transpose(1, 0)

    return det, proto


def _scale_boxes_to_orig(boxes_xyxy: np.ndarray, meta: PreprocessMeta, orig_hw: tuple[int, int]) -> np.ndarray:
    h0, w0 = orig_hw
    b = boxes_xyxy.copy().astype(np.float32)
    b[:, [0, 2]] -= meta.left
    b[:, [1, 3]] -= meta.top
    b[:, :4] /= max(meta.ratio, 1e-6)

    b[:, 0] = np.clip(b[:, 0], 0, w0 - 1)
    b[:, 2] = np.clip(b[:, 2], 0, w0 - 1)
    b[:, 1] = np.clip(b[:, 1], 0, h0 - 1)
    b[:, 3] = np.clip(b[:, 3], 0, h0 - 1)
    return b


def _decode_masks(
    coeff: np.ndarray,
    proto: np.ndarray,
    meta: PreprocessMeta,
    orig_hw: tuple[int, int],
    mask_thres: float,
) -> np.ndarray:
    # coeff: [n, 32], proto: [32, mh, mw]
    n = coeff.shape[0]
    if n == 0:
        return np.zeros((0, orig_hw[0], orig_hw[1]), dtype=np.uint8)

    c, mh, mw = proto.shape
    proto_flat = proto.reshape(c, -1)  # [32, mh*mw]

    masks = _sigmoid(coeff @ proto_flat).reshape(n, mh, mw)  # [n, mh, mw]

    out = np.zeros((n, orig_hw[0], orig_hw[1]), dtype=np.uint8)
    for i in range(n):
        m = masks[i]
        m = cv2.resize(m, (meta.in_w, meta.in_h), interpolation=cv2.INTER_LINEAR)

        # 去除 letterbox padding
        m = m[meta.top : meta.top + meta.new_h, meta.left : meta.left + meta.new_w]
        if m.size == 0:
            continue

        # 回原图
        m = cv2.resize(m, (orig_hw[1], orig_hw[0]), interpolation=cv2.INTER_LINEAR)
        out[i] = (m > mask_thres).astype(np.uint8) * 255
    return out


def _clean_lane_mask(mask_u8: np.ndarray, min_area: int, roi_top_ratio: float) -> np.ndarray:
    """车道专用掩码清理：ROI + 闭运算 + 小连通域过滤。"""
    h, w = mask_u8.shape[:2]
    out = mask_u8.copy()

    # 只保留图像下半部（车道先验）
    y0 = int(np.clip(roi_top_ratio, 0.0, 1.0) * h)
    out[:y0, :] = 0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, kernel, iterations=1)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(out, connectivity=8)
    keep = np.zeros_like(out)
    for i in range(1, num_labels):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if area >= int(min_area):
            keep[labels == i] = 255
    return keep


def _extract_contours(mask_u8: np.ndarray, min_contour_area: float = 200.0) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    valid = [c for c in contours if cv2.contourArea(c) >= float(min_contour_area)]
    valid.sort(key=cv2.contourArea, reverse=True)
    return valid


def postprocess_yolov8_seg_lane(
    outputs: list[np.ndarray],
    orig_hw: tuple[int, int],
    meta: PreprocessMeta,
    conf_thres: float = 0.30,
    iou_thres: float = 0.50,
    mask_thres: float = 0.45,
    min_area: int = 500,
    roi_top_ratio: float = 0.45,
    temporal_filter: LaneTemporalFilter | None = None,
) -> dict[str, Any]:
    """
    将 RKNN YOLOv8-seg 原始输出解码为车道轮廓结果。

    返回字段：
    - boxes: [n,4] 原图坐标 xyxy
    - scores: [n]
    - class_ids: [n]
    - instance_masks: [n,H,W] uint8
    - merged_mask: [H,W] uint8
    - smoothed_mask: [H,W] uint8
    - contours: list[np.ndarray]
    """
    det, proto = _parse_outputs(outputs)

    c = det.shape[1]
    mask_dim = 32
    nc = c - 4 - mask_dim
    if nc <= 0:
        raise ValueError(f"检测输出通道异常: C={c}, 推断类别数 nc={nc}")

    boxes_xywh = det[:, :4]
    cls_scores = det[:, 4 : 4 + nc]
    coeff = det[:, 4 + nc : 4 + nc + mask_dim]

    class_ids = np.argmax(cls_scores, axis=1)
    scores = np.max(cls_scores, axis=1)

    keep = scores >= float(conf_thres)
    boxes_xywh = boxes_xywh[keep]
    coeff = coeff[keep]
    class_ids = class_ids[keep]
    scores = scores[keep]

    if boxes_xywh.shape[0] == 0:
        h0, w0 = orig_hw
        empty = np.zeros((h0, w0), dtype=np.uint8)
        return {
            "boxes": np.zeros((0, 4), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "class_ids": np.zeros((0,), dtype=np.int32),
            "instance_masks": np.zeros((0, h0, w0), dtype=np.uint8),
            "merged_mask": empty,
            "smoothed_mask": empty,
            "contours": [],
        }

    boxes_xyxy = _xywh2xyxy(boxes_xywh)
    keep_nms = _nms(boxes_xyxy, scores, iou_thres=float(iou_thres))

    boxes_xyxy = boxes_xyxy[keep_nms]
    coeff = coeff[keep_nms]
    class_ids = class_ids[keep_nms]
    scores = scores[keep_nms]

    boxes_orig = _scale_boxes_to_orig(boxes_xyxy, meta, orig_hw)
    instance_masks = _decode_masks(coeff, proto, meta, orig_hw, mask_thres=float(mask_thres))

    merged = np.max(instance_masks, axis=0) if instance_masks.shape[0] > 0 else np.zeros(orig_hw, dtype=np.uint8)
    merged = _clean_lane_mask(merged, min_area=int(min_area), roi_top_ratio=float(roi_top_ratio))

    if temporal_filter is not None:
        smoothed = temporal_filter.apply(merged)
    else:
        smoothed = merged

    contours = _extract_contours(smoothed)

    return {
        "boxes": boxes_orig.astype(np.float32),
        "scores": scores.astype(np.float32),
        "class_ids": class_ids.astype(np.int32),
        "instance_masks": instance_masks,
        "merged_mask": merged,
        "smoothed_mask": smoothed,
        "contours": contours,
    }


# -------------------- 可视化辅助 --------------------
def draw_lane_result(
    img_bgr: np.ndarray,
    result: dict[str, Any],
    mask_color: tuple[int, int, int] = (60, 200, 60),
    contour_color: tuple[int, int, int] = (0, 255, 255),
    alpha: float = 0.35,
) -> np.ndarray:
    vis = img_bgr.copy()
    mask = result.get("smoothed_mask", None)
    if mask is not None and mask.size > 0:
        layer = np.zeros_like(vis, dtype=np.uint8)
        layer[mask > 0] = mask_color
        vis = cv2.addWeighted(vis, 1.0, layer, alpha, 0)

    for c in result.get("contours", []):
        cv2.polylines(vis, [c], isClosed=True, color=contour_color, thickness=2)

    return vis
