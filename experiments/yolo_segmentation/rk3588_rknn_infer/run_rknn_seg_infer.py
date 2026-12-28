#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
文件名: run_rknn_seg_infer.py
重构日期: 2026-04-08

核心功能：
1) 读取图片（单图/目录）
2) RKNN 推理（YOLOv8-seg）
3) 后处理（boxes + mask）
4) 输出可视化、二值掩码、report.json

说明：
- 仅保留核心推理路径，移除了冗余分支和过多调试逻辑。
- 推荐先用当前默认模型验证，再按需调阈值。
"""

from __future__ import annotations

# ============================= 修改区（按需修改） =============================
INPUT_PATH = "./inputs"
# 作用：输入数据路径，支持“单张图片”或“图片目录”。

MODEL_PATH = "./models/best_rk3588_INT8_20260408_tk210.rknn"
# 作用：RKNN 模型文件路径。

OUTPUT_DIR = "./outputs"
# 作用：输出根目录（可视化图、mask图、report.json 会写到这里）。

# 1) 速度/精度核心参数
IMG_SIZE = 640
# 作用：模型输入分辨率（经典值 640）。
# 影响：越小越快，但小目标与边界细节会变差；越大更准但更慢。

CONF_THRES = 0.25
# 作用：置信度阈值（经典值 0.25）。
# 影响：越高候选更少更快但可能漏检；越低召回更高但后处理更慢。

IOU_THRES = 0.55
# 作用：NMS 的 IoU 阈值（常用值 0.45~0.65，默认 0.55）。
# 影响：越低抑制越强（框更少更快）；越高保留更多（更慢，重复框可能增多）。

MASK_THRES = 0.50
# 作用：掩码二值化阈值（经典值 0.50）。
# 影响：越高掩码更“瘦”更保守；越低掩码更“厚”更易连片。

MASK_CROP_TO_BOX = True
# 作用：是否将每个实例掩码裁剪到对应检测框内（推荐开启）。
# 影响：可显著降低“整图涂满”的假阳性；关闭时更容易出现大面积误涂。

MIN_AREA = 0
# 作用：连通域最小面积过滤阈值（0 表示不启用）。
# 影响：>0 可去噪，但会增加CPU后处理开销。

ROI_TOP_RATIO = 0.0
# 作用：屏蔽顶部区域比例（例如 0.2 表示忽略上方 20% 区域）。
# 影响：可减少天空/远景误检，CPU后处理略快。

MAX_IMAGES = 0
# 作用：处理图片数量上限。
# 影响：0=全部；>0=仅前N张，适合快速回归与压测。

SAVE_MASK_PNG = True
SAVE_VIS_JPG = True
# 作用：是否保存 mask 与可视化图片。
# 影响：关闭可减少磁盘IO，整体吞吐更高（尤其慢速存储）。

# 输入布局默认用 NHWC（以板端 rknnlite 实际要求为准，可避免强制转换告警）
INPUT_LAYOUT = "nhwc"  # "nhwc" | "nchw"
# 作用：指定输入张量布局。
# 影响：布局不匹配会直接报错或结果错误；必须与板端/模型要求一致。

DEBUG_PRINT_ONCE = False
# 作用：仅首张图打印输出shape与数值范围。
# 影响：开启便于排障；关闭可减少终端IO干扰（推荐默认 False）。

OUTPUT_DEQUANT_MODE = "auto"  # "auto" | "on" | "off"
# 作用：控制是否对 RKNN 输出做反量化。
# 影响：INT8 模型通常需要反量化后再做后处理；关闭可能导致分数塌缩为全空。

OUTPUT_QPARAMS = {
    # 作用：手工指定输出反量化参数（可覆盖自动探测）。
    # 影响：当 Lite 版本无法查询 output attr 时，可用该项强制对齐。
    # 格式：输出索引 -> {"scale": float, "zp": int}
    # 例子：0: {"scale": 0.09375, "zp": -128}
}

AUTO_DECODE_DET_LAYOUT = True
# 作用：对 det 输出自动尝试 [C,N] 与 [N,C] 两种解释并择优。
# 影响：可提升不同导出布局下的兼容性；开销很小。

DEBUG_LOW_CONF_THRES = 0.0
# 作用：仅调试时临时降低置信度阈值（0 表示禁用）。
# 影响：用于排障验证，不建议作为长期默认值。
# ============================================================================

import importlib
import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

MASK_DIM = 32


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

    dw, dh = in_w - new_w, in_h - new_h
    left = int(round(dw / 2 - 0.1))
    right = int(round(dw / 2 + 0.1))
    top = int(round(dh / 2 - 0.1))
    bottom = int(round(dh / 2 + 0.1))

    resized = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
    out = cv2.copyMakeBorder(resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return out, LetterboxMeta(r, left, top, new_w, new_h, in_w, in_h)


def sigmoid(x: np.ndarray):
    x = np.clip(x, -60.0, 60.0)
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
        order = order[np.where(iou <= iou_thres)[0] + 1]
    return keep


def crop_mask_proto(masks: np.ndarray, boxes_proto: np.ndarray):
    """在 proto 分辨率上按 bbox 裁剪（经典 YOLOv8-seg 做法）。
    masks: [n, mh, mw]
    boxes_proto: [n,4] in proto scale, xyxy
    """
    n, mh, mw = masks.shape
    if n == 0:
        return masks
    out = masks.copy()
    for i in range(n):
        x1, y1, x2, y2 = boxes_proto[i]
        x1 = int(np.clip(np.floor(x1), 0, mw - 1))
        y1 = int(np.clip(np.floor(y1), 0, mh - 1))
        x2 = int(np.clip(np.ceil(x2), 0, mw - 1))
        y2 = int(np.clip(np.ceil(y2), 0, mh - 1))
        if x2 <= x1 or y2 <= y1:
            out[i, :, :] = 0.0
            continue
        m = np.zeros((mh, mw), dtype=out.dtype)
        m[y1:y2 + 1, x1:x2 + 1] = out[i, y1:y2 + 1, x1:x2 + 1]
        out[i] = m
    return out


def normalize_outputs(outputs: list[np.ndarray]):
    if len(outputs) < 2:
        raise ValueError(f"outputs length < 2, got {len(outputs)}")

    a = np.asarray(outputs[0])
    b = np.asarray(outputs[1])

    def is_proto(x: np.ndarray):
        return x.ndim == 4 and (x.shape[1] == MASK_DIM or x.shape[-1] == MASK_DIM)

    det_out, proto_out = (b, a) if is_proto(a) and not is_proto(b) else (a, b)

    det = det_out[0]
    if det.ndim != 2:
        raise ValueError(f"det shape invalid: {det.shape}")
    if det.shape[0] < det.shape[1]:
        det = det.transpose(1, 0)

    proto = proto_out[0]
    if proto.ndim != 3:
        raise ValueError(f"proto shape invalid: {proto.shape}")
    if proto.shape[0] == MASK_DIM:
        pass
    elif proto.shape[-1] == MASK_DIM:
        proto = proto.transpose(2, 0, 1)
    else:
        raise ValueError(f"proto channel invalid: {proto.shape}")

    return det, proto


def _pick_attr_value(attr, keys: list[str]):
    if attr is None:
        return None
    if isinstance(attr, dict):
        for k in keys:
            if k in attr and attr[k] is not None:
                return attr[k]
        return None
    for k in keys:
        if hasattr(attr, k):
            v = getattr(attr, k)
            if v is not None:
                return v
    return None


def query_output_qparams(rknn, num_outputs: int):
    qparams: dict[int, tuple[float, int]] = {}
    if OUTPUT_QPARAMS:
        for idx, v in OUTPUT_QPARAMS.items():
            try:
                qparams[int(idx)] = (float(v["scale"]), int(v["zp"]))
            except Exception:
                pass
    if not hasattr(rknn, "query"):
        return qparams

    query_cmds = []
    for n in ("RKNN_QUERY_OUTPUT_ATTR", "RKNN_QUERY_OUTPUT_ATTRS", "QUERY_OUTPUT_ATTR"):
        if hasattr(rknn, n):
            query_cmds.append(getattr(rknn, n))

    for i in range(num_outputs):
        if i in qparams:
            continue
        attr = None
        for cmd in query_cmds:
            try:
                attr = rknn.query(cmd, i)
                if attr is not None:
                    break
            except Exception:
                continue
        if attr is None:
            continue

        scale = _pick_attr_value(attr, ["scale", "qnt_scale", "quant_scale", "zp_scale"])
        zp = _pick_attr_value(attr, ["zp", "qnt_zp", "zero_point", "quant_zp"])
        if scale is None:
            continue
        try:
            qparams[i] = (float(scale), int(zp) if zp is not None else 0)
        except Exception:
            continue
    return qparams


def maybe_dequantize_outputs(outputs: list[np.ndarray], qparams: dict[int, tuple[float, int]]):
    mode = OUTPUT_DEQUANT_MODE.lower().strip()
    out = []
    for i, o in enumerate(outputs):
        arr = np.asarray(o)
        if mode == "off":
            out.append(arr.astype(np.float32, copy=False))
            continue

        use_dequant = False
        if mode == "on":
            use_dequant = i in qparams
        elif mode == "auto":
            use_dequant = i in qparams and np.issubdtype(arr.dtype, np.integer)

        if use_dequant:
            sc, zp = qparams[i]
            arr = (arr.astype(np.float32) - float(zp)) * float(sc)
        else:
            arr = arr.astype(np.float32, copy=False)
        out.append(arr)
    return out


def _decode_det(det: np.ndarray, conf_thres: float):
    c = det.shape[1]
    nc = c - 4 - MASK_DIM
    if nc <= 0:
        return None

    boxes_xywh = det[:, :4]
    cls_scores = det[:, 4:4 + nc]
    coeff = det[:, 4 + nc:4 + nc + MASK_DIM]

    if cls_scores.max() > 1.0 or cls_scores.min() < 0.0:
        cls_scores = sigmoid(cls_scores)

    scores = cls_scores.max(axis=1)
    keep = scores >= conf_thres
    kept_num = int(keep.sum())
    if kept_num == 0:
        return {
            "boxes_xywh": np.zeros((0, 4), dtype=np.float32),
            "coeff": np.zeros((0, MASK_DIM), dtype=np.float32),
            "scores": np.zeros((0,), dtype=np.float32),
            "kept_num": 0,
            "nc": int(nc),
        }
    return {
        "boxes_xywh": boxes_xywh[keep],
        "coeff": coeff[keep],
        "scores": scores[keep],
        "kept_num": kept_num,
        "nc": int(nc),
    }


def choose_det_layout(det: np.ndarray, conf_thres: float):
    cand = []
    # 候选1：当前形状直接按 [N,C] 解释
    d1 = det
    if d1.ndim == 2:
        r1 = _decode_det(d1, conf_thres)
        if r1 is not None:
            cand.append(("nc", d1, r1))
    # 候选2：转置后按 [N,C] 解释
    d2 = det.transpose(1, 0)
    r2 = _decode_det(d2, conf_thres)
    if r2 is not None:
        cand.append(("cn", d2, r2))

    if not cand:
        raise ValueError(f"invalid det channels/layout: {det.shape}")

    # 评分：优先保留候选框更多、类别数更合理（小 nc 优先）
    cand.sort(key=lambda x: (x[2]["kept_num"], -x[2]["nc"]), reverse=True)
    return cand[0]


def postprocess(outputs: list[np.ndarray], orig_hw: tuple[int, int], meta: LetterboxMeta):
    h0, w0 = orig_hw
    det, proto = normalize_outputs(outputs)

    conf_used = DEBUG_LOW_CONF_THRES if DEBUG_LOW_CONF_THRES > 0 else CONF_THRES
    if AUTO_DECODE_DET_LAYOUT:
        layout_name, det_chosen, parsed = choose_det_layout(det, conf_used)
        det = det_chosen
    else:
        layout_name, parsed = "nc", _decode_det(det, conf_used)
        if parsed is None:
            raise ValueError(f"invalid det channels/layout: {det.shape}")

    boxes_xywh = parsed["boxes_xywh"]
    coeff = parsed["coeff"]
    scores = parsed["scores"]

    if boxes_xywh.shape[0] == 0:
        z = np.zeros((h0, w0), dtype=np.uint8)
        return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32), z

    boxes_xyxy_input = xywh2xyxy(boxes_xywh)
    keep_idx = nms(boxes_xyxy_input, scores, IOU_THRES)
    boxes_xyxy_input = boxes_xyxy_input[keep_idx]
    coeff = coeff[keep_idx]
    scores = scores[keep_idx]

    boxes_xyxy = boxes_xyxy_input.copy()

    boxes_xyxy[:, [0, 2]] -= meta.left
    boxes_xyxy[:, [1, 3]] -= meta.top
    boxes_xyxy[:, :4] /= max(meta.ratio, 1e-6)
    boxes_xyxy[:, 0] = np.clip(boxes_xyxy[:, 0], 0, w0 - 1)
    boxes_xyxy[:, 2] = np.clip(boxes_xyxy[:, 2], 0, w0 - 1)
    boxes_xyxy[:, 1] = np.clip(boxes_xyxy[:, 1], 0, h0 - 1)
    boxes_xyxy[:, 3] = np.clip(boxes_xyxy[:, 3], 0, h0 - 1)

    c_proto, mh, mw = proto.shape
    masks = sigmoid(coeff @ proto.reshape(c_proto, -1)).reshape(-1, mh, mw)

    # 经典路径：先在 proto 分辨率按 bbox 裁剪，再上采样
    scale_x = mw / max(float(meta.in_w), 1e-6)
    scale_y = mh / max(float(meta.in_h), 1e-6)
    boxes_proto = boxes_xyxy_input.copy()
    boxes_proto[:, [0, 2]] *= scale_x
    boxes_proto[:, [1, 3]] *= scale_y
    masks = crop_mask_proto(masks, boxes_proto)

    merged = np.zeros((h0, w0), dtype=np.uint8)
    for i in range(masks.shape[0]):
        m = cv2.resize(masks[i], (meta.in_w, meta.in_h), interpolation=cv2.INTER_LINEAR)
        m = m[meta.top:meta.top + meta.new_h, meta.left:meta.left + meta.new_w]
        if m.size == 0:
            continue
        m = cv2.resize(m, (w0, h0), interpolation=cv2.INTER_LINEAR)
        m = (m > MASK_THRES).astype(np.uint8) * 255

        if MASK_CROP_TO_BOX and i < boxes_xyxy.shape[0]:
            x1, y1, x2, y2 = boxes_xyxy[i]
            x1 = int(np.clip(np.floor(x1), 0, w0 - 1))
            y1 = int(np.clip(np.floor(y1), 0, h0 - 1))
            x2 = int(np.clip(np.ceil(x2), 0, w0 - 1))
            y2 = int(np.clip(np.ceil(y2), 0, h0 - 1))
            if x2 <= x1 or y2 <= y1:
                continue
            mm = np.zeros_like(m)
            mm[y1:y2 + 1, x1:x2 + 1] = m[y1:y2 + 1, x1:x2 + 1]
            m = mm

        if ROI_TOP_RATIO > 0:
            y0 = int(ROI_TOP_RATIO * h0)
            m[:y0, :] = 0
        if MIN_AREA > 0:
            n, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
            mm = np.zeros_like(m)
            for k in range(1, n):
                if int(stats[k, cv2.CC_STAT_AREA]) >= MIN_AREA:
                    mm[labels == k] = 255
            m = mm

        merged = np.maximum(merged, m)

    if DEBUG_PRINT_ONCE:
        print(f"[DEBUG] det layout={layout_name}, kept={boxes_xywh.shape[0]}")

    return boxes_xyxy.astype(np.float32), scores.astype(np.float32), merged


def draw(img_bgr: np.ndarray, boxes: np.ndarray, scores: np.ndarray, mask: np.ndarray):
    vis = img_bgr.copy()
    if mask.size > 0:
        layer = np.zeros_like(vis)
        layer[mask > 0] = (60, 200, 60)
        vis = cv2.addWeighted(vis, 1.0, layer, 0.35, 0)

    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = map(int, b)
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 255, 255), 2)
        cv2.putText(vis, f"road {float(scores[i]):.2f}", (x1, max(15, y1 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return vis


def list_images(path: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if path.is_file():
        return [path]
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in exts])


def rknn_infer(rknn, rgb_hwc: np.ndarray):
    if INPUT_LAYOUT.lower() == "nchw":
        x = np.transpose(rgb_hwc, (2, 0, 1))[None, ...].astype(np.uint8)
        return rknn.inference(inputs=[x], data_format=["nchw"])
    x = rgb_hwc[None, ...].astype(np.uint8)
    return rknn.inference(inputs=[x])


def main():
    root = Path(__file__).resolve().parent
    input_path = (root / INPUT_PATH).resolve() if not Path(INPUT_PATH).is_absolute() else Path(INPUT_PATH)
    model_path = (root / MODEL_PATH).resolve() if not Path(MODEL_PATH).is_absolute() else Path(MODEL_PATH)
    out_root = (root / OUTPUT_DIR).resolve() if not Path(OUTPUT_DIR).is_absolute() else Path(OUTPUT_DIR)

    vis_dir = out_root / "vis"
    mask_dir = out_root / "mask"
    out_root.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"RKNN model not found: {model_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"input path not found: {input_path}")

    images = list_images(input_path)
    if MAX_IMAGES > 0:
        images = images[:MAX_IMAGES]
    if not images:
        raise RuntimeError(f"no images found under: {input_path}")

    rknnlite_api = importlib.import_module("rknnlite.api")
    RKNNLite = getattr(rknnlite_api, "RKNNLite")

    rknn = RKNNLite()
    if rknn.load_rknn(str(model_path)) != 0:
        raise RuntimeError("load_rknn failed")
    if rknn.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO) != 0:
        raise RuntimeError("init_runtime failed")

    output_qparams = query_output_qparams(rknn, num_outputs=2)
    if output_qparams:
        print(f"[INFO] output qparams: {output_qparams}")
    else:
        print("[WARN] output qparams not found, fallback to raw float decode")

    report = {
        "model": str(model_path),
        "input": str(input_path),
        "output": str(out_root),
        "params": {
            "img_size": IMG_SIZE,
            "conf": CONF_THRES,
            "iou": IOU_THRES,
            "mask_thres": MASK_THRES,
            "input_layout": INPUT_LAYOUT,
        },
        "num_images": len(images),
        "num_images_with_mask": 0,
        "items": [],
    }

    printed_debug = False
    for idx, img_path in enumerate(images, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        lb, meta = letterbox(img, (IMG_SIZE, IMG_SIZE))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        outputs = rknn_infer(rknn, rgb)
        outputs = maybe_dequantize_outputs(outputs, output_qparams)

        if DEBUG_PRINT_ONCE and not printed_debug and outputs is not None and len(outputs) >= 2:
            o0, o1 = np.asarray(outputs[0]), np.asarray(outputs[1])
            print(f"[DEBUG] output0: shape={o0.shape}, min={o0.min():.6f}, max={o0.max():.6f}")
            print(f"[DEBUG] output1: shape={o1.shape}, min={o1.min():.6f}, max={o1.max():.6f}")
            printed_debug = True

        boxes, scores, merged_mask = postprocess(outputs, img.shape[:2], meta)

        has_mask = int((merged_mask > 0).any())
        report["num_images_with_mask"] += has_mask

        if SAVE_VIS_JPG:
            vis = draw(img, boxes, scores, merged_mask)
            cv2.imwrite(str(vis_dir / f"{img_path.stem}_vis.jpg"), vis)
        if SAVE_MASK_PNG:
            cv2.imwrite(str(mask_dir / f"{img_path.stem}_mask.png"), merged_mask)

        item = {
            "image": img_path.name,
            "num_boxes": int(len(boxes)),
            "has_mask": bool(has_mask),
            "mask_pixels": int((merged_mask > 0).sum()),
        }
        report["items"].append(item)
        print(f"[{idx}/{len(images)}] {item['image']} -> boxes={item['num_boxes']}, has_mask={item['has_mask']}")

    rknn.release()

    report_path = out_root / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"[DONE] model : {model_path}")
    print(f"[DONE] input : {input_path}")
    print(f"[DONE] out   : {out_root}")
    print(f"[DONE] report: {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
