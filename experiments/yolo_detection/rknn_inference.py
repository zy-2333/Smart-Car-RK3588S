#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) 在 RK3588 等平台上，对 RKNN 目标检测模型进行批量图片推理。
2) 采用经典流程：读图 -> 预处理(letterbox) -> RKNN 推理 -> 置信度过滤 + NMS -> 可视化保存。
3) 自动兼容 rknnlite 与 rknn.api 两种后端，便于板端与开发机调试切换。
4) 输出完整输入输出信息：模型路径、输入路径、输出目录、输出 tensor 形状、单图耗时与 FPS 汇总。
5) 结果输出到 ./result_images_rknn/<model_tag>/images 与 labels 两个目录。
"""

from __future__ import annotations

import glob
import time
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np


BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR
INPUT_DIR = BASE_DIR / "test_images"
OUTPUT_ROOT = BASE_DIR / "result_images_rknn"

# ==============================
# 参数修改区（上板时优先改这里）
# ==============================
# 模型路径：你的 RKNN 检测模型文件
RKNN_MODEL_PATH = MODEL_DIR / "best.rknn"

# 输入路径：可填单张图路径，或图片目录路径
INPUT_PATH = INPUT_DIR

# 模型输入尺寸（必须与导出/转换时一致）
# 例如导出时是 640x640，这里必须也是 (640, 640)
INPUT_SIZE = (640, 640)  # (width, height)

# 是否使用 letterbox 预处理
# True: 等比例缩放 + 填充，推荐用于 YOLO 系列
# False: 直接 resize，速度略快但可能影响精度
USE_LETTERBOX = True

# 预处理填充颜色（letterbox 时生效）
LETTERBOX_COLOR = (114, 114, 114)

# 置信度阈值：越大越严格，检出更少
CONF_THRESHOLD = 0.25

# NMS 阈值：越大保留重叠框越多，越小抑制更强
NMS_THRESHOLD = 0.45

# 预热轮数（用于稳定测速）
WARMUP_ROUNDS = 5

# 运行时参数（rknn.api 后端生效）
# 开发机模拟常填 rk3568/rk3588；板端 rknnlite 一般可忽略
TARGET = "rk3588"
DEVICE_ID = "0"

# 显示与保存
SHOW_WINDOW = False
SAVE_IMAGE = True
SAVE_LABEL = True

# 类别名（按训练类别顺序填写）
# 为空时默认显示 class_0, class_1 ...
CLASS_NAMES: List[str] = []

IMAGE_EXTENSIONS = ("*.jpg", "*.jpeg", "*.png", "*.bmp", "*.tif", "*.tiff")


class RKNNRunner:
    def __init__(self, model_path: Path):
        self.backend = None
        self.engine = None

        try:
            from rknnlite.api import RKNNLite  # type: ignore

            engine = RKNNLite(verbose=False)
            ret = engine.load_rknn(str(model_path))
            if ret != 0:
                raise RuntimeError(f"RKNNLite load_rknn failed: {ret}")
            ret = engine.init_runtime(core_mask=RKNNLite.NPU_CORE_0_1_2)
            if ret != 0:
                raise RuntimeError(f"RKNNLite init_runtime failed: {ret}")

            self.backend = "rknnlite"
            self.engine = engine
            print("[INFO] backend = rknnlite")
            return
        except Exception as e:
            print(f"[WARN] rknnlite 不可用，尝试 rknn.api: {e}")

        from rknn.api import RKNN  # type: ignore

        engine = RKNN(verbose=False)
        ret = engine.load_rknn(str(model_path))
        if ret != 0:
            raise RuntimeError(f"RKNN load_rknn failed: {ret}")

        runtime_kwargs = {}
        if TARGET:
            runtime_kwargs["target"] = TARGET
        if DEVICE_ID:
            runtime_kwargs["device_id"] = DEVICE_ID

        ret = engine.init_runtime(**runtime_kwargs)
        if ret != 0:
            raise RuntimeError(f"RKNN init_runtime failed: {ret}")

        self.backend = "rknn.api"
        self.engine = engine
        print(f"[INFO] backend = rknn.api, runtime_args={runtime_kwargs}")

    def infer(self, rgb_uint8_nhwc: np.ndarray):
        inp = np.expand_dims(rgb_uint8_nhwc, axis=0)
        return self.engine.inference(inputs=[inp])

    def release(self):
        if self.engine is not None:
            self.engine.release()
            self.engine = None


def collect_images(input_path: Path) -> List[Path]:
    if input_path.is_file():
        return [input_path]

    if not input_path.is_dir():
        return []

    files: List[Path] = []
    for ext in IMAGE_EXTENSIONS:
        files.extend([Path(x) for x in glob.glob(str(input_path / ext))])
    files.sort()
    return files


def letterbox(image: np.ndarray, new_shape: Tuple[int, int], color: Tuple[int, int, int]):
    """等比例缩放并填充到目标尺寸，返回图像、缩放比例、pad 偏移。"""
    src_h, src_w = image.shape[:2]
    dst_w, dst_h = new_shape

    r = min(dst_w / src_w, dst_h / src_h)
    new_unpad_w, new_unpad_h = int(round(src_w * r)), int(round(src_h * r))

    dw = (dst_w - new_unpad_w) / 2.0
    dh = (dst_h - new_unpad_h) / 2.0

    if (src_w, src_h) != (new_unpad_w, new_unpad_h):
        image = cv2.resize(image, (new_unpad_w, new_unpad_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return image, r, (dw, dh)


def preprocess(bgr: np.ndarray):
    """
    预处理流程：
    1) BGR -> RGB
    2) letterbox 或 resize 到 INPUT_SIZE
    3) 保持 uint8、NHWC（配合 convert_onnx_to_rknn.py 中 mean/std 配置）
    """
    src_h, src_w = bgr.shape[:2]
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    if USE_LETTERBOX:
        inp, ratio, pad = letterbox(rgb, INPUT_SIZE, LETTERBOX_COLOR)
    else:
        inp = cv2.resize(rgb, INPUT_SIZE, interpolation=cv2.INTER_LINEAR)
        ratio = min(INPUT_SIZE[0] / src_w, INPUT_SIZE[1] / src_h)
        pad = (0.0, 0.0)

    return inp.astype(np.uint8), (src_h, src_w), ratio, pad


def xywh2xyxy(boxes: np.ndarray) -> np.ndarray:
    out = np.copy(boxes)
    out[:, 0] = boxes[:, 0] - boxes[:, 2] / 2.0
    out[:, 1] = boxes[:, 1] - boxes[:, 3] / 2.0
    out[:, 2] = boxes[:, 0] + boxes[:, 2] / 2.0
    out[:, 3] = boxes[:, 1] + boxes[:, 3] / 2.0
    return out


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> List[int]:
    if len(boxes) == 0:
        return []

    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]

    areas = (x2 - x1).clip(0) * (y2 - y1).clip(0)
    order = scores.argsort()[::-1]

    keep: List[int] = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = (xx2 - xx1).clip(0)
        h = (yy2 - yy1).clip(0)
        inter = w * h

        union = areas[i] + areas[order[1:]] - inter + 1e-6
        iou = inter / union
        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def decode_single_output(output: np.ndarray) -> np.ndarray:
    """将单个输出统一为 [N, 4 + num_classes]。"""
    arr = np.array(output)
    if arr.ndim == 3 and arr.shape[0] == 1:
        arr = arr[0]

    if arr.ndim != 2:
        raise ValueError(f"不支持的输出形状: {arr.shape}")

    # 常见情况：
    # [84, 8400] -> 转置
    # [8400, 84] -> 保持
    if arr.shape[0] in (84, 85) and arr.shape[1] > arr.shape[0]:
        arr = arr.T
    elif arr.shape[1] < 6 and arr.shape[0] >= 6:
        arr = arr.T

    if arr.shape[1] < 6:
        raise ValueError(f"输出通道异常: {arr.shape}")

    return arr.astype(np.float32)


def decode_outputs(outputs: Sequence[np.ndarray]) -> np.ndarray:
    """
    支持两类常见输出：
    1) 单输出 YOLOv8: [1, 84, 8400] 或 [1, 8400, 84]
    2) 多输出（同通道）: 将每个输出解码后按候选框维拼接
    """
    decoded = [decode_single_output(out) for out in outputs]
    if len(decoded) == 1:
        return decoded[0]

    chs = [x.shape[1] for x in decoded]
    if len(set(chs)) != 1:
        raise ValueError(f"多输出通道不一致，无法拼接: {chs}")
    return np.concatenate(decoded, axis=0)


def postprocess(
    pred: np.ndarray,
    conf_thres: float,
    nms_thres: float,
    input_size: Tuple[int, int],
    ratio: float,
    pad: Tuple[float, float],
    original_hw: Tuple[int, int],
):
    boxes = pred[:, :4]
    cls_scores = pred[:, 4:]

    class_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(len(cls_scores)), class_ids]

    keep = scores >= conf_thres
    boxes = boxes[keep]
    scores = scores[keep]
    class_ids = class_ids[keep]

    if len(boxes) == 0:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32)

    # 若输出是归一化坐标，则映射回模型输入尺寸
    if float(np.max(boxes)) <= 1.5:
        boxes[:, [0, 2]] *= float(input_size[0])
        boxes[:, [1, 3]] *= float(input_size[1])

    boxes = xywh2xyxy(boxes)

    # 反 letterbox
    dw, dh = pad
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    boxes /= max(ratio, 1e-6)

    src_h, src_w = original_hw
    boxes[:, [0, 2]] = boxes[:, [0, 2]].clip(0, src_w - 1)
    boxes[:, [1, 3]] = boxes[:, [1, 3]].clip(0, src_h - 1)

    final_boxes = []
    final_scores = []
    final_ids = []

    for cls_id in np.unique(class_ids):
        idxs = np.where(class_ids == cls_id)[0]
        cls_boxes = boxes[idxs]
        cls_sc = scores[idxs]
        keep_ids = nms(cls_boxes, cls_sc, nms_thres)
        if keep_ids:
            final_boxes.append(cls_boxes[keep_ids])
            final_scores.append(cls_sc[keep_ids])
            final_ids.append(np.full(len(keep_ids), int(cls_id), dtype=np.int32))

    if not final_boxes:
        return np.empty((0, 4), dtype=np.float32), np.empty((0,), dtype=np.float32), np.empty((0,), dtype=np.int32)

    return (
        np.concatenate(final_boxes, axis=0).astype(np.float32),
        np.concatenate(final_scores, axis=0).astype(np.float32),
        np.concatenate(final_ids, axis=0).astype(np.int32),
    )


def class_name(cls_id: int) -> str:
    if 0 <= cls_id < len(CLASS_NAMES):
        return CLASS_NAMES[cls_id]
    return f"class_{cls_id}"


def draw_detections(bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray, class_ids: np.ndarray) -> np.ndarray:
    vis = bgr.copy()
    for box, score, cid in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = box.astype(int).tolist()
        label = f"{class_name(int(cid))} {float(score):.2f}"
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(vis, label, (x1, max(0, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return vis


def save_yolo_label(label_path: Path, boxes: np.ndarray, class_ids: np.ndarray, img_hw: Tuple[int, int]):
    h, w = img_hw
    lines = []
    for box, cid in zip(boxes, class_ids):
        x1, y1, x2, y2 = box.astype(np.float32)
        xc = ((x1 + x2) / 2.0) / max(w, 1)
        yc = ((y1 + y2) / 2.0) / max(h, 1)
        bw = (x2 - x1) / max(w, 1)
        bh = (y2 - y1) / max(h, 1)
        lines.append(f"{int(cid)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
    label_path.write_text("\n".join(lines), encoding="utf-8")


def main():
    model_path = Path(RKNN_MODEL_PATH).expanduser().resolve()
    input_path = Path(INPUT_PATH).expanduser().resolve()

    if not model_path.exists():
        raise FileNotFoundError(f"模型不存在: {model_path}")

    image_paths = collect_images(input_path)
    if not image_paths:
        raise RuntimeError(f"未找到输入图片: {input_path}")

    model_tag = model_path.stem
    out_root = OUTPUT_ROOT / model_tag
    out_img_dir = out_root / "images"
    out_label_dir = out_root / "labels"
    out_img_dir.mkdir(parents=True, exist_ok=True)
    out_label_dir.mkdir(parents=True, exist_ok=True)

    print("\n===== RKNN DETECT CONFIG =====")
    print(f"model path    : {model_path}")
    print(f"input path    : {input_path}")
    print(f"images total  : {len(image_paths)}")
    print(f"input size    : {INPUT_SIZE}")
    print(f"letterbox     : {USE_LETTERBOX}")
    print(f"conf/nms      : {CONF_THRESHOLD:.3f} / {NMS_THRESHOLD:.3f}")
    print(f"warmup rounds : {WARMUP_ROUNDS}")
    print(f"save image    : {SAVE_IMAGE}")
    print(f"save label    : {SAVE_LABEL}")
    print(f"output image  : {out_img_dir}")
    print(f"output label  : {out_label_dir}")

    runner = RKNNRunner(model_path)
    infer_times = []
    total_det = 0

    try:
        warmup_bgr = cv2.imread(str(image_paths[0]), cv2.IMREAD_COLOR)
        if warmup_bgr is None:
            raise RuntimeError("首张图片无法读取，无法预热")
        warmup_inp, _, _, _ = preprocess(warmup_bgr)
        for _ in range(max(0, WARMUP_ROUNDS)):
            _ = runner.infer(warmup_inp)

        total_start = time.time()
        printed_output_shape = False

        for idx, img_path in enumerate(image_paths, start=1):
            bgr = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
            if bgr is None:
                print(f"[WARN] 跳过损坏图片: {img_path.name}")
                continue

            inp, original_hw, ratio, pad = preprocess(bgr)

            t0 = time.time()
            outputs = runner.infer(inp)
            infer_dt = time.time() - t0
            infer_times.append(infer_dt)

            if outputs is None or len(outputs) == 0:
                print(f"[WARN] 推理失败: {img_path.name}")
                continue

            if not printed_output_shape:
                shape_list = [tuple(np.array(x).shape) for x in outputs]
                print(f"model outputs : {shape_list}")
                printed_output_shape = True

            pred = decode_outputs(outputs)
            boxes, scores, class_ids = postprocess(
                pred=pred,
                conf_thres=CONF_THRESHOLD,
                nms_thres=NMS_THRESHOLD,
                input_size=INPUT_SIZE,
                ratio=ratio,
                pad=pad,
                original_hw=original_hw,
            )
            total_det += int(len(boxes))

            vis = draw_detections(bgr, boxes, scores, class_ids)

            if SAVE_IMAGE:
                cv2.imwrite(str(out_img_dir / img_path.name), vis)

            if SAVE_LABEL:
                save_yolo_label(out_label_dir / f"{img_path.stem}.txt", boxes, class_ids, original_hw)

            fps = 1.0 / infer_dt if infer_dt > 0 else 0.0
            print(
                f"[{idx}/{len(image_paths)}] {img_path.name} -> det={len(boxes)} | "
                f"infer={infer_dt * 1000:.2f} ms | fps={fps:.2f}"
            )

            if SHOW_WINDOW:
                cv2.imshow("RKNN Detect", vis)
                key = cv2.waitKey(1)
                if key == 27 or key == ord("q"):
                    print("[INFO] 用户中断显示")
                    break

        if SHOW_WINDOW:
            cv2.destroyAllWindows()

        total_time = time.time() - total_start
        n = len(infer_times)
        avg_infer = sum(infer_times) / max(1, n)
        min_infer = min(infer_times) if infer_times else 0.0
        max_infer = max(infer_times) if infer_times else 0.0
        fps_infer = (1.0 / avg_infer) if avg_infer > 0 else 0.0
        fps_e2e = n / total_time if total_time > 0 else 0.0

        print("\n===== RKNN DETECT RESULT =====")
        print(f"backend      : {runner.backend}")
        print(f"model tag    : {model_tag}")
        print(f"images       : {n}")
        print(f"total det    : {total_det}")
        print(f"avg infer    : {avg_infer * 1000:.2f} ms")
        print(f"min/max      : {min_infer * 1000:.2f} / {max_infer * 1000:.2f} ms")
        print(f"fps(infer)   : {fps_infer:.2f}")
        print(f"fps(e2e)     : {fps_e2e:.2f}")
        print(f"out images   : {out_img_dir}")
        print(f"out labels   : {out_label_dir}")

    finally:
        runner.release()


if __name__ == "__main__":
    main()
