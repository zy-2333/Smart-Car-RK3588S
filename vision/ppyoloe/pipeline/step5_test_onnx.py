#!/usr/bin/env python3
"""
================================================================================
  Step 5: ONNX 模型推理测试
================================================================================
  功能:
    1. 加载 ONNX 模型，对所有验证集图片进行推理
    2. 将检测框画在原图上 (含类别名和置信度)
    3. 统计推理速度和检测数量
    4. 后处理逻辑与 RK3588 C++ demo 完全一致 (DFL+NMS)

  用法:
    python3 step5_test_onnx.py

  输入: ONNX_MODEL_PATH + TEST_IMAGE_DIR
  输出: OUTPUT_DIR/*.jpg (所有图片的推理结果)

  依赖: pip install onnxruntime opencv-python numpy pillow
================================================================================
"""

import os, time, json
import numpy as np
import onnxruntime as ort
import cv2

# ==============================================================================
#  >>> 参数修改区 <<<
# ==============================================================================

# ---- 模型路径 ----
ONNX_MODEL_PATH = "../ppyoloe_custom.onnx"       # ONNX 模型路径

# ---- 测试图片 ----
TEST_IMAGE_DIR  = "../data_coco/val"             # 测试图片目录 (或单张图片路径)
OUTPUT_DIR      = "../onnx_test_result"          # 结果输出目录

# ---- 检测参数 ----
IMG_SIZE        = (640, 640)                     # 模型输入尺寸 (width, height)
OBJ_THRESH      = 0.25                           # 目标置信度阈值
NMS_THRESH      = 0.45                           # NMS 阈值

# ---- 类别配置 ----
CLASS_NAMES     = [                              # 类别列表 (必须与训练时一致!)
    "ban", "coin", "door", "go_and_stop",
    "speed", "stone", "traffif_light"
]
# 画框颜色 (BGR格式)
COLORS = [
    (0, 0, 255), (0, 255, 0), (255, 0, 0),      # ban=red, coin=green, door=blue
    (255, 255, 0), (0, 255, 255),                # go_and_stop=cyan, speed=yellow
    (255, 0, 255), (128, 128, 0)                 # stone=magenta, traffif_light=olive
]

# ---- 推理配置 ----
USE_GPU          = False                         # 是否用GPU推理 (需要 onnxruntime-gpu)
SAVE_RESULTS     = True                          # 是否保存画框后的图片
SHOW_DETAILS     = True                          # 是否打印每个检测框的详细信息

# ==============================================================================
#  以下是推理逻辑 (与 RK3588 C++ postprocess.cc 一致)
# ==============================================================================


def letter_box(img, new_shape, pad_color=(0, 0, 0)):
    """保持宽高比resize + 黑边填充 (与C++ convert_image_with_letterbox一致)"""
    h, w = img.shape[:2]
    scale = min(new_shape[1] / h, new_shape[0] / w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape[1], new_shape[0], 3), pad_color, dtype=np.uint8)
    px, py = (new_shape[0] - nw) // 2, (new_shape[1] - nh) // 2
    canvas[py:py+nh, px:px+nw] = resized
    return canvas, scale, px, py


def dfl_numpy(x):
    """Distribution Focal Loss — 纯numpy实现 (与 C++ compute_dfl 一致)"""
    n, c, h, w = x.shape
    p_num, mc = 4, c // 4  # mc = 17 for reg_max=16
    y = x.reshape(n, p_num, mc, h, w)
    y_max = y.max(axis=2, keepdims=True)
    y_exp = np.exp(y - y_max)
    y_soft = y_exp / y_exp.sum(axis=2, keepdims=True)
    return (y_soft * np.arange(mc, dtype=np.float32).reshape(1, 1, mc, 1, 1)).sum(axis=2)


def box_process(reg_dist):
    """将 reg_dist 输出解码为 xyxy 坐标 (与 C++ box_process 一致)"""
    gh, gw = reg_dist.shape[2:4]
    col, row = np.meshgrid(np.arange(gw), np.arange(gh))
    grid = np.concatenate((col.reshape(1, 1, gh, gw), row.reshape(1, 1, gh, gw)), axis=1).astype(np.float32)
    stride = np.array([IMG_SIZE[0] // gw, IMG_SIZE[1] // gh], dtype=np.float32).reshape(1, 2, 1, 1)

    pos = dfl_numpy(reg_dist)       # [1, 4, h, w]
    xy1 = (grid + 0.5 - pos[:, 0:2]) * stride
    xy2 = (grid + 0.5 + pos[:, 2:4]) * stride
    return np.concatenate((xy1, xy2), axis=1)  # [1, 4, h, w]


def nms(boxes, scores, thresh):
    """非极大值抑制"""
    x1, y1 = boxes[:, 0], boxes[:, 1]
    x2, y2 = boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0., xx2 - xx1) * np.maximum(0., yy2 - yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def post_process(outputs):
    """
    后处理: 与 RK3588 C++ postprocess.cc / Python ppyoloe.py 完全一致
    outputs: 9个tensor [reg_dist, cls_score, score_sum] × 3分支
    """
    n_branches, per_branch = 3, len(outputs) // 3
    all_boxes, all_cls, all_scores = [], [], []

    for i in range(n_branches):
        reg = outputs[per_branch * i]        # [1, 68, H, W]
        cls = outputs[per_branch * i + 1]    # [1, num_classes, H, W] (已sigmoid)
        # score_sum = outputs[per_branch * i + 2]  # [1, 1, H, W] (C++用, Python忽略)

        all_boxes.append(box_process(reg))
        all_cls.append(cls)
        all_scores.append(np.ones_like(cls[:, :1, :, :], dtype=np.float32))

    # Flatten
    def flat(x):
        return x.transpose(0, 2, 3, 1).reshape(-1, x.shape[1])

    boxes    = np.concatenate([flat(b) for b in all_boxes])       # [N, 4]
    cls_conf = np.concatenate([flat(c) for c in all_cls])         # [N, num_cls]
    scores   = np.concatenate([flat(s) for s in all_scores]).reshape(-1)  # [N]

    # 过滤低置信度
    class_max = cls_conf.max(axis=-1)
    classes   = cls_conf.argmax(axis=-1)
    mask      = (class_max * scores) >= OBJ_THRESH
    boxes, classes, scores = boxes[mask], classes[mask], (class_max * scores)[mask]

    if len(boxes) == 0:
        return [], [], []

    # 按类别做 NMS
    nboxes, nclasses, nscores = [], [], []
    for c in np.unique(classes):
        inds = np.where(classes == c)[0]
        keep = nms(boxes[inds], scores[inds], NMS_THRESH)
        if keep:
            nboxes.append(boxes[inds][keep])
            nclasses.append(classes[inds][keep])
            nscores.append(scores[inds][keep])

    if not nboxes:
        return [], [], []
    return np.concatenate(nboxes), np.concatenate(nclasses), np.concatenate(nscores)


def get_real_box(boxes, scale, px, py, ow, oh):
    """letterbox坐标映射回原图"""
    b = boxes.copy()
    b[:, [0, 2]] = (b[:, [0, 2]] - px) / scale
    b[:, [1, 3]] = (b[:, [1, 3]] - py) / scale
    b[:, 0], b[:, 2] = np.clip(b[:, 0], 0, ow), np.clip(b[:, 2], 0, ow)
    b[:, 1], b[:, 3] = np.clip(b[:, 1], 0, oh), np.clip(b[:, 3], 0, oh)
    return b.astype(np.int32)


def draw_boxes(img, boxes, classes, scores):
    """画框 + 类别名 + 置信度"""
    for box, cls_id, score in zip(boxes, classes, scores):
        x1, y1, x2, y2 = box
        color = COLORS[int(cls_id) % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

        label = f"{CLASS_NAMES[int(cls_id)]} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(img, label, (x1 + 2, y1 - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)


def main():
    print("=" * 60)
    print("  Step 5: ONNX 模型推理测试")
    print("=" * 60)

    # 加载模型
    print(f"\n[1] Loading: {ONNX_MODEL_PATH}")
    providers = ['CUDAExecutionProvider', 'CPUExecutionProvider'] if USE_GPU else ['CPUExecutionProvider']
    session = ort.InferenceSession(ONNX_MODEL_PATH, providers=providers)
    input_name = session.get_inputs()[0].name
    print(f"     {len(session.get_outputs())} outputs, provider: {session.get_providers()[0]}")

    # 收集图片
    if os.path.isfile(TEST_IMAGE_DIR):
        img_paths = [TEST_IMAGE_DIR]
    else:
        img_paths = sorted([
            os.path.join(TEST_IMAGE_DIR, f) for f in os.listdir(TEST_IMAGE_DIR)
            if f.lower().endswith(('.jpg', '.jpeg', '.png'))
        ])
    print(f"\n[2] 测试图片: {len(img_paths)} 张")

    if SAVE_RESULTS:
        os.makedirs(OUTPUT_DIR, exist_ok=True)

    # Warmup
    dummy = np.random.randn(1, 3, 640, 640).astype(np.float32)
    _ = session.run(None, {input_name: dummy})

    # 推理
    print(f"\n[3] 推理中...")
    total_time, total_dets = 0.0, 0
    per_image_results = []

    for idx, img_path in enumerate(img_paths):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            continue
        oh, ow = img_bgr.shape[:2]

        # 预处理: letterbox + normalize
        img_lb, scale, px, py = letter_box(img_bgr, IMG_SIZE)
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)
        inp = img_rgb.transpose(2, 0, 1).astype(np.float32) / 255.0
        inp = inp.reshape(1, 3, 640, 640)

        # 推理
        t0 = time.perf_counter()
        outputs = session.run(None, {input_name: inp})
        t1 = time.perf_counter()
        elapsed_ms = (t1 - t0) * 1000
        total_time += elapsed_ms

        # 后处理
        boxes, classes, scores = post_process(outputs)
        n_dets = len(boxes)
        total_dets += n_dets

        # 画框保存
        if n_dets > 0 and SAVE_RESULTS:
            real_boxes = get_real_box(boxes, scale, px, py, ow, oh)
            draw_boxes(img_bgr, real_boxes, classes, scores)

        if SAVE_RESULTS:
            cv2.imwrite(os.path.join(OUTPUT_DIR, os.path.basename(img_path)), img_bgr)

        if SHOW_DETAILS and n_dets > 0:
            real_boxes = get_real_box(boxes, scale, px, py, ow, oh)
            print(f"\n  [{idx+1}/{len(img_paths)}] {os.path.basename(img_path)}  "
                  f"({n_dets} objects, {elapsed_ms:.1f}ms)")
            for b, c, s in zip(real_boxes, classes, scores):
                print(f"    {CLASS_NAMES[int(c)]:<16} {s:.3f}  [{b[0]},{b[1]},{b[2]},{b[3]}]")
        elif (idx + 1) % 20 == 0:
            avg = total_time / (idx + 1)
            print(f"  [{idx+1}/{len(img_paths)}] avg={avg:.1f}ms/img, dets={total_dets}")

    # 输出统计
    avg_ms = total_time / len(img_paths)
    fps = 1000 / avg_ms
    print(f"\n{'='*60}")
    print(f"  Results Summary")
    print(f"{'='*60}")
    print(f"  Images:       {len(img_paths)}")
    print(f"  Total time:   {total_time:.0f} ms")
    print(f"  Avg/img:      {avg_ms:.1f} ms")
    print(f"  FPS:          {fps:.1f}")
    print(f"  Detections:   {total_dets} ({total_dets/len(img_paths):.1f}/img)")
    print(f"  Output:       {OUTPUT_DIR}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
