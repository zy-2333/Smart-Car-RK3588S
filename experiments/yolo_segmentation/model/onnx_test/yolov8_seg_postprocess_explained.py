#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明：
1) 详细演示 YOLOv8-seg 的后处理“组合”流程：
   - output0(检测+mask系数) + output1(proto) -> 实例掩码
2) 支持 ONNX 输出（numpy）直接解码。
3) 输出可视化结果：边框、分数、实例掩码叠加。

适配当前模型输出：
- output0: [1, 37, 8400] = 4(box) + 1(cls) + 32(mask coeff)
- output1: [1, 32, 160, 160] = mask proto
"""

from __future__ import annotations

# ============================= 修改区（参数总开关） =============================
ONNX_MODEL_PATH = "artifacts/rknn_seg_int8/0403/best/onnx/best_op19_0403.onnx"
TEST_IMAGE_PATH = "onnx_test/sampled_images/000001.jpg"  # 可换任意图片
OUT_IMAGE_PATH = "onnx_test/outputs/postprocess_demo.jpg"

IMG_SIZE = 640                  # 模型输入尺寸
NUM_CLASSES = 1                 # road 单类
MASK_DIM = 32                   # yolov8-seg 常见为32
CONF_THRES = 0.25
IOU_THRES = 0.55
MASK_THRES = 0.45

# 预处理归一化（与导出/转换保持一致）
# 当前链路 mean=[0,0,0], std=[255,255,255]，等价于 img/255.0
INPUT_DIV_255 = True

# 可视化参数
MASK_COLOR = (60, 200, 60)
BOX_COLOR = (0, 255, 255)
TEXT_COLOR = (0, 255, 255)
ALPHA = 0.35
# ============================================================================

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO


@dataclass
class LetterBoxMeta:
    ratio: float
    left: int
    top: int
    new_w: int
    new_h: int
    in_w: int
    in_h: int


def letterbox_bgr(img: np.ndarray, new_shape=(640, 640), color=(114, 114, 114)):
    h0, w0 = img.shape[:2]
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

    resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)

    meta = LetterBoxMeta(ratio=r, left=left, top=top, new_w=new_w, new_h=new_h, in_w=in_w, in_h=in_h)
    return out, meta


def preprocess_for_onnx(img_bgr: np.ndarray, img_size=640):
    lb, meta = letterbox_bgr(img_bgr, (img_size, img_size))
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32)
    if INPUT_DIV_255:
        x = x / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]  # BCHW
    return x, meta


def sigmoid(x: np.ndarray):
    return 1.0 / (1.0 + np.exp(-x))


def xywh2xyxy(x: np.ndarray):
    y = x.copy()
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms(boxes_xyxy: np.ndarray, scores: np.ndarray, iou_thres: float):
    if boxes_xyxy.size == 0:
        return []

    x1 = boxes_xyxy[:, 0]
    y1 = boxes_xyxy[:, 1]
    x2 = boxes_xyxy[:, 2]
    y2 = boxes_xyxy[:, 3]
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
        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union

        inds = np.where(iou <= iou_thres)[0]
        order = order[inds + 1]
    return keep


def decode_yolov8_seg_outputs(output0: np.ndarray, output1: np.ndarray, meta: LetterBoxMeta, orig_hw):
    """
    后处理关键组合逻辑：
    1) output0 -> box / cls / coeff
    2) conf筛选 + NMS，得到 final_idx
    3) coeff[final_idx] 与 proto(output1) 相乘并 sigmoid
    4) mask 逆 letterbox 回原图
    """
    h0, w0 = orig_hw

    # output0: [1, 37, 8400] -> [8400, 37]
    det = output0[0].transpose(1, 0)

    box_xywh = det[:, 0:4]
    cls_logits = det[:, 4:4 + NUM_CLASSES]
    coeff = det[:, 4 + NUM_CLASSES:4 + NUM_CLASSES + MASK_DIM]

    # 单类时等价取该类分数（这里用 sigmoid 兼容输出分布）
    cls_scores = sigmoid(cls_logits)
    scores = cls_scores.max(axis=1)
    class_ids = cls_scores.argmax(axis=1)

    keep_conf = scores >= CONF_THRES
    box_xywh = box_xywh[keep_conf]
    coeff = coeff[keep_conf]
    scores = scores[keep_conf]
    class_ids = class_ids[keep_conf]

    if box_xywh.shape[0] == 0:
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), np.zeros((0, h0, w0), dtype=np.uint8)

    box_xyxy = xywh2xyxy(box_xywh)
    keep_nms = nms(box_xyxy, scores, IOU_THRES)

    box_xyxy = box_xyxy[keep_nms]
    coeff = coeff[keep_nms]
    scores = scores[keep_nms]
    class_ids = class_ids[keep_nms]

    # box 逆 letterbox
    box_xyxy[:, [0, 2]] -= meta.left
    box_xyxy[:, [1, 3]] -= meta.top
    box_xyxy[:, :4] /= max(meta.ratio, 1e-6)
    box_xyxy[:, 0] = np.clip(box_xyxy[:, 0], 0, w0 - 1)
    box_xyxy[:, 2] = np.clip(box_xyxy[:, 2], 0, w0 - 1)
    box_xyxy[:, 1] = np.clip(box_xyxy[:, 1], 0, h0 - 1)
    box_xyxy[:, 3] = np.clip(box_xyxy[:, 3], 0, h0 - 1)

    # proto: [1, 32, 160, 160]
    proto = output1[0]  # [32, mh, mw]
    c, mh, mw = proto.shape
    proto_flat = proto.reshape(c, -1)

    # mask 组合：coeff @ proto -> [n, mh*mw] -> [n, mh, mw]
    masks = sigmoid(coeff @ proto_flat).reshape(-1, mh, mw)

    # 逆 letterbox + 回原图
    out_masks = np.zeros((masks.shape[0], h0, w0), dtype=np.uint8)
    for i in range(masks.shape[0]):
        m = cv2.resize(masks[i], (meta.in_w, meta.in_h), interpolation=cv2.INTER_LINEAR)
        m = m[meta.top:meta.top + meta.new_h, meta.left:meta.left + meta.new_w]
        if m.size == 0:
            continue
        m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
        out_masks[i] = (m > MASK_THRES).astype(np.uint8) * 255

    return box_xyxy.astype(np.float32), scores.astype(np.float32), out_masks


def visualize(img_bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray, masks: np.ndarray):
    vis = img_bgr.copy()

    # 先叠加 mask
    if masks.shape[0] > 0:
        merged = np.max(masks, axis=0)
        layer = np.zeros_like(vis)
        layer[merged > 0] = MASK_COLOR
        vis = cv2.addWeighted(vis, 1.0, layer, ALPHA, 0)

    # 再画框和分数
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), BOX_COLOR, 2)
        cv2.putText(vis, f"road {scores[i]:.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, TEXT_COLOR, 2)

    return vis


def main():
    root = Path(__file__).resolve().parents[1]
    onnx_path = (root / ONNX_MODEL_PATH).resolve()
    img_path = (root / TEST_IMAGE_PATH).resolve()
    out_path = (root / OUT_IMAGE_PATH).resolve()

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX 不存在: {onnx_path}")
    if not img_path.exists():
        raise FileNotFoundError(f"测试图不存在: {img_path}")

    img = cv2.imread(str(img_path))
    if img is None:
        raise RuntimeError(f"图片读取失败: {img_path}")

    # 这里用 ultralytics 的 ONNX backend 仅做前向，后处理全手写
    model = YOLO(str(onnx_path), task="segment")

    x, meta = preprocess_for_onnx(img, IMG_SIZE)
    # 通过 predictor 拿原始输出（numpy）
    pred = model.predict(source=x, verbose=False)

    # 兼容不同版本：从结果对象中取原始输出
    # 优先使用 onnx runtime session 手工推理（更稳定）
    import onnxruntime as ort
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    raw = sess.run(None, {in_name: x})
    output0, output1 = raw[0], raw[1]

    boxes, scores, masks = decode_yolov8_seg_outputs(output0, output1, meta, img.shape[:2])
    vis = visualize(img, boxes, scores, masks)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), vis)

    print("=" * 68)
    print(f"ONNX     : {onnx_path}")
    print(f"Image    : {img_path}")
    print(f"Det count: {len(scores)}")
    print(f"Save vis : {out_path}")
    print("=" * 68)


if __name__ == "__main__":
    main()
