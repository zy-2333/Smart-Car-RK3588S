#!/usr/bin/env python3
"""
ONNX模型推理测试: 对所有验证集图片进行推理，画框并保存结果。
后处理逻辑与 RK3588 C++ demo (postprocess.cc) 和 Python demo 保持一致。
"""

from pathlib import Path
import os
import time
import numpy as np
import onnxruntime as ort
import cv2
from PIL import Image

# ===== 配置 =====
ONNX_MODEL = str(Path(__file__).resolve().parents[1] / "ppyoloe_custom.onnx")
VAL_DIR = str(Path(__file__).resolve().parents[1] / "data_coco/val")
OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / "onnx_test_result")
IMG_SIZE = (640, 640)  # (width, height)
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
CLASS_NAMES = ["ban", "coin", "door", "go_and_stop", "speed", "stone", "traffif_light"]
COLORS = [
    (0, 0, 255),    # ban - red
    (0, 255, 0),    # coin - green
    (255, 0, 0),    # door - blue
    (255, 255, 0),  # go_and_stop - cyan
    (0, 255, 255),  # speed - yellow
    (255, 0, 255),  # stone - magenta
    (128, 128, 0),  # traffif_light - olive
]
# =================


def letter_box(img, new_shape, pad_color=(0, 0, 0)):
    """保持宽高比resize + 黑边填充到目标尺寸"""
    h, w = img.shape[:2]
    scale = min(new_shape[1] / h, new_shape[0] / w)
    new_w, new_h = int(w * scale), int(h * scale)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    canvas = np.full((new_shape[1], new_shape[0], 3), pad_color, dtype=np.uint8)
    pad_x = (new_shape[0] - new_w) // 2
    pad_y = (new_shape[1] - new_h) // 2
    canvas[pad_y:pad_y+new_h, pad_x:pad_x+new_w] = img_resized

    return canvas, scale, pad_x, pad_y


def dfl_numpy(position):
    """Distribution Focal Loss — 纯numpy实现"""
    n, c, h, w = position.shape
    p_num = 4
    mc = c // p_num  # 68/4 = 17
    # reshape: [1, 4, 17, h, w]
    y = position.reshape(n, p_num, mc, h, w)
    # softmax on axis=2
    y_max = y.max(axis=2, keepdims=True)
    y_exp = np.exp(y - y_max)
    y_softmax = y_exp / y_exp.sum(axis=2, keepdims=True)
    # accumulate: sum(i * softmax_i) for i in 0..16
    acc = np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)
    y = (y_softmax * acc).sum(axis=2)
    return y


def box_process(position):
    """将reg_dist输出转为xyxy坐标"""
    grid_h, grid_w = position.shape[2:4]
    col, row = np.meshgrid(np.arange(grid_w), np.arange(grid_h))
    col = col.reshape(1, 1, grid_h, grid_w).astype(np.float32)
    row = row.reshape(1, 1, grid_h, grid_w).astype(np.float32)
    grid = np.concatenate((col, row), axis=1)  # [1, 2, h, w]
    stride = np.array([IMG_SIZE[0] // grid_w, IMG_SIZE[1] // grid_h], dtype=np.float32).reshape(1, 2, 1, 1)

    position = dfl_numpy(position)  # [1, 4, h, w]
    box_xy = grid + 0.5 - position[:, 0:2, :, :]
    box_xy2 = grid + 0.5 + position[:, 2:4, :, :]
    xyxy = np.concatenate((box_xy * stride, box_xy2 * stride), axis=1)  # [1, 4, h, w]
    return xyxy


def nms_boxes(boxes, scores, threshold):
    """非极大值抑制"""
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]

    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1)
        h = np.maximum(0.0, yy2 - yy1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        inds = np.where(ovr <= threshold)[0]
        order = order[inds + 1]
    return keep


def post_process(outputs):
    """后处理：与 ppyoloe.py 和 postprocess.cc 一致"""
    boxes_list, scores_list, classes_list = [], [], []
    n_branches = 3
    per_branch = len(outputs) // n_branches  # should be 3

    for i in range(n_branches):
        reg_dist = outputs[per_branch * i]       # [1, 68, H, W]
        cls_score = outputs[per_branch * i + 1]  # [1, 7, H, W]  already sigmoid
        # score_sum = outputs[per_branch * i + 2]  # [1, 1, H, W]  used in C++ only

        boxes_list.append(box_process(reg_dist))
        classes_list.append(cls_score)
        scores_list.append(np.ones_like(cls_score[:, :1, :, :], dtype=np.float32))

    # Flatten
    def sp_flatten(x):
        return x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1])

    boxes = np.concatenate([sp_flatten(b) for b in boxes_list])      # [N, 4]
    cls_conf = np.concatenate([sp_flatten(c) for c in classes_list]) # [N, 7]
    scores = np.concatenate([sp_flatten(s) for s in scores_list])    # [N, 1]

    # Filter by threshold
    scores = scores.reshape(-1)
    class_max_score = cls_conf.max(axis=-1)
    classes = cls_conf.argmax(axis=-1)

    mask = (class_max_score * scores) >= OBJ_THRESH
    boxes = boxes[mask]
    classes = classes[mask]
    final_scores = (class_max_score * scores)[mask]

    if len(boxes) == 0:
        return [], [], []

    # NMS per class
    nboxes, nclasses, nscores = [], [], []
    for c in np.unique(classes):
        inds = np.where(classes == c)[0]
        keep = nms_boxes(boxes[inds], final_scores[inds], NMS_THRESH)
        if keep:
            nboxes.append(boxes[inds][keep])
            nclasses.append(classes[inds][keep])
            nscores.append(final_scores[inds][keep])

    if not nboxes:
        return [], [], []

    boxes = np.concatenate(nboxes)
    classes = np.concatenate(nclasses)
    scores = np.concatenate(nscores)

    return boxes, classes, scores


def get_real_box(boxes, scale, pad_x, pad_y, orig_w, orig_h):
    """将letterbox空间中的框映射回原图坐标"""
    real_boxes = boxes.copy()
    real_boxes[:, [0, 2]] -= pad_x
    real_boxes[:, [1, 3]] -= pad_y
    real_boxes /= scale
    # Clip to original image bounds
    real_boxes[:, 0] = np.clip(real_boxes[:, 0], 0, orig_w)
    real_boxes[:, 1] = np.clip(real_boxes[:, 1], 0, orig_h)
    real_boxes[:, 2] = np.clip(real_boxes[:, 2], 0, orig_w)
    real_boxes[:, 3] = np.clip(real_boxes[:, 3], 0, orig_h)
    return real_boxes.astype(np.int32)


def draw_boxes(img, boxes, classes, scores):
    """画框：类别名 + 置信度"""
    for box, cls_id, score in zip(boxes, classes, scores):
        x1, y1, x2, y2 = box
        cls_name = CLASS_NAMES[int(cls_id)]
        color = COLORS[int(cls_id) % len(COLORS)]

        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        label = f"{cls_name} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    print("=" * 60)
    print("  ONNX 模型推理测试")
    print("=" * 60)

    # Create output directory
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Load ONNX model
    print(f"\n[1] Loading ONNX model: {ONNX_MODEL}")
    session = ort.InferenceSession(ONNX_MODEL, providers=['CPUExecutionProvider'])
    input_name = session.get_inputs()[0].name
    print(f"     Input: {input_name}")
    print(f"     Outputs: {len(session.get_outputs())}")

    # Collect images
    img_files = sorted([f for f in os.listdir(VAL_DIR) if f.endswith(('.jpg', '.png', '.jpeg'))])
    print(f"\n[2] Found {len(img_files)} images in {VAL_DIR}")

    # Warmup
    print("\n[3] Warmup inference...")
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)
    _ = session.run(None, {input_name: dummy})
    print("     Warmup done.")

    # Inference all images
    print(f"\n[4] Running inference on {len(img_files)} images...")
    total_time = 0.0
    total_detections = 0

    for idx, fname in enumerate(img_files):
        img_path = os.path.join(VAL_DIR, fname)

        # Load image
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"     [{idx+1}/{len(img_files)}] {fname}: FAILED to load")
            continue
        orig_h, orig_w = img_bgr.shape[:2]

        # Preprocess: letterbox + normalize
        img_letterbox, scale, pad_x, pad_y = letter_box(img_bgr, IMG_SIZE)
        img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
        input_data = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        input_data = input_data.reshape(1, 3, 640, 640)

        # Inference
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: input_data})
        t1 = time.perf_counter()
        elapsed = (t1 - t0) * 1000  # ms
        total_time += elapsed

        # Post-process
        boxes, classes, scores = post_process(outputs)

        # Map boxes back to original image
        if len(boxes) > 0:
            real_boxes = get_real_box(boxes, scale, pad_x, pad_y, orig_w, orig_h)
            total_detections += len(real_boxes)

            # Draw
            draw_boxes(img_bgr, real_boxes, classes, scores)

        # Save result
        out_path = os.path.join(OUTPUT_DIR, fname)
        cv2.imwrite(out_path, img_bgr)

        if (idx + 1) % 10 == 0 or idx == len(img_files) - 1:
            avg_time = total_time / (idx + 1)
            print(f"     [{idx+1}/{len(img_files)}] avg={avg_time:.1f}ms/img, "
                  f"detections={total_detections}, current: {fname}")

    # Summary
    print("\n" + "=" * 60)
    print("  Results Summary")
    print("=" * 60)
    print(f"  Total images:       {len(img_files)}")
    print(f"  Total time:         {total_time:.1f} ms")
    print(f"  Avg per image:      {total_time/len(img_files):.2f} ms")
    print(f"  FPS (incl post):    {1000 * len(img_files) / total_time:.1f}")
    print(f"  Total detections:   {total_detections}")
    print(f"  Avg detections/img: {total_detections/len(img_files):.1f}")
    print(f"  Output saved to:    {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()
