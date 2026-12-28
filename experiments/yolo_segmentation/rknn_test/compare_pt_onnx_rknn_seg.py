#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
1) 在 rknn_test 目录下执行“功能级检查”并做 PT/ONNX/RKNN 对齐验证。
2) 从数据集中抽样图片，分别用 PT、ONNX、RKNN 推理。
3) 统一转为二值掩码后，与 GT（YOLO 分割 txt）计算 IoU/Dice。
4) 输出汇总报告与逐图明细，便于定位误差来源。
"""

from __future__ import annotations

# ============================= 修改区（可调参数） =============================
PT_MODEL = "runs/segment/runs/segment/road_yolov8m_seg/weights/best.pt"
ONNX_MODEL = "artifacts/rknn_seg_int8/0403/best/onnx/best_op19_0403.onnx"
RKNN_MODEL = "artifacts/rknn_seg_int8/0403/best/rknn/best_rk3588_i8_0403.rknn"

IMAGE_DIR = "datasets/100withtag_yolo_seg/images/val"
LABEL_DIR = "datasets/100withtag_yolo_seg/labels/val"

WORK_DIR = "rknn_test"
SAMPLED_DIR = "rknn_test/sampled_images"
OUTPUT_DIR = "rknn_test/outputs"

SAMPLE_COUNT = 80
RANDOM_SEED = 42
IMG_SIZE = 640

CONF_THRES = 0.25
IOU_THRES = 0.55
MASK_THRES = 0.42
USE_RKNN_IF_AVAILABLE = True  # 无板卡时会自动降级为仅 PT/ONNX 对齐

# 为了对齐验证，关闭额外先验过滤
MIN_AREA = 0
ROI_TOP_RATIO = 0.0
# ============================================================================

import csv
import json
import random
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
from rknn.api import RKNN
from ultralytics import YOLO

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from rknn_yolov8_seg_postprocess import letterbox, postprocess_yolov8_seg_lane


def iter_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def sample_images(src: Path, dst: Path, k: int, seed: int) -> list[Path]:
    all_imgs = list(iter_images(src))
    if not all_imgs:
        raise RuntimeError(f"no images in {src}")
    random.seed(seed)
    pick = random.sample(all_imgs, min(k, len(all_imgs)))

    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)

    out = []
    for p in sorted(pick):
        q = dst / p.name
        shutil.copy2(p, q)
        out.append(q)
    return out


def yolo_txt_to_mask(label_path: Path, h: int, w: int) -> np.ndarray:
    m = np.zeros((h, w), dtype=np.uint8)
    if not label_path.exists():
        return m
    txt = label_path.read_text(encoding="utf-8").strip().splitlines()
    for line in txt:
        sp = line.strip().split()
        if len(sp) < 7:
            continue
        nums = [float(x) for x in sp[1:]]
        if len(nums) % 2 != 0:
            continue
        pts = []
        for i in range(0, len(nums), 2):
            x = int(np.clip(nums[i] * w, 0, w - 1))
            y = int(np.clip(nums[i + 1] * h, 0, h - 1))
            pts.append([x, y])
        if len(pts) >= 3:
            poly = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
            cv2.fillPoly(m, [poly], 255)
    return m


def merged_mask_from_ultralytics_result(res, h: int, w: int) -> np.ndarray:
    out = np.zeros((h, w), dtype=np.uint8)
    if res.masks is None:
        return out
    polys = res.masks.xy
    for pts in polys:
        if pts is None or len(pts) < 3:
            continue
        poly = np.asarray(pts, dtype=np.int32).reshape((-1, 1, 2))
        cv2.fillPoly(out, [poly], 255)
    return out


def iou_dice(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    p = pred > 0
    g = gt > 0
    inter = np.logical_and(p, g).sum()
    union = np.logical_or(p, g).sum()
    iou = float(inter / union) if union > 0 else 1.0
    dice = float(2 * inter / (p.sum() + g.sum())) if (p.sum() + g.sum()) > 0 else 1.0
    return iou, dice


def run_rknn_mask(rknn: RKNN, img_bgr: np.ndarray) -> np.ndarray:
    h, w = img_bgr.shape[:2]
    lb, meta = letterbox(img_bgr, (IMG_SIZE, IMG_SIZE))
    inp = np.expand_dims(lb, 0)  # NHWC uint8
    outputs = rknn.inference(inputs=[inp])
    res = postprocess_yolov8_seg_lane(
        outputs=outputs,
        orig_hw=(h, w),
        meta=meta,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        mask_thres=MASK_THRES,
        min_area=MIN_AREA,
        roi_top_ratio=ROI_TOP_RATIO,
        temporal_filter=None,
    )
    return res["merged_mask"].astype(np.uint8)


def main():
    root = Path(__file__).resolve().parents[1]
    pt_path = (root / PT_MODEL).resolve()
    onnx_path = (root / ONNX_MODEL).resolve()
    rknn_path = (root / RKNN_MODEL).resolve()
    image_dir = (root / IMAGE_DIR).resolve()
    label_dir = (root / LABEL_DIR).resolve()

    sampled_dir = (root / SAMPLED_DIR).resolve()
    out_dir = (root / OUTPUT_DIR).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for p in [pt_path, onnx_path, rknn_path, image_dir, label_dir]:
        if not p.exists():
            raise FileNotFoundError(p)

    sampled = sample_images(image_dir, sampled_dir, SAMPLE_COUNT, RANDOM_SEED)

    pt_model = YOLO(str(pt_path), task="segment")
    onnx_model = YOLO(str(onnx_path), task="segment")

    rknn = None
    run_rknn = False
    rknn_init_msg = "skipped"
    if USE_RKNN_IF_AVAILABLE:
        try:
            rknn = RKNN(verbose=False)
            assert rknn.load_rknn(str(rknn_path)) == 0
            # 1) 尝试板端目标初始化（需连接 RK3588）
            if rknn.init_runtime(target="rk3588") == 0:
                run_rknn = True
                rknn_init_msg = "init_runtime(target='rk3588') ok"
            # 2) 若失败，尝试 simulator（部分 load_rknn 不支持）
            elif rknn.init_runtime() == 0:
                run_rknn = True
                rknn_init_msg = "init_runtime(simulator) ok"
            else:
                rknn_init_msg = "RKNN runtime unavailable, fallback to PT/ONNX only"
        except Exception as e:
            rknn_init_msg = f"RKNN unavailable: {e}"
            run_rknn = False

    rows = []
    sum_pt_iou = sum_onnx_iou = sum_rknn_iou = 0.0
    sum_pt_dice = sum_onnx_dice = sum_rknn_dice = 0.0
    sum_align_pt_onnx = sum_align_pt_rknn = 0.0

    for img_path in sampled:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        gt = yolo_txt_to_mask(label_dir / f"{img_path.stem}.txt", h, w)

        pt_res = pt_model.predict(source=str(img_path), imgsz=IMG_SIZE, conf=CONF_THRES, iou=IOU_THRES, device="cpu", verbose=False)[0]
        onnx_res = onnx_model.predict(source=str(img_path), imgsz=IMG_SIZE, conf=CONF_THRES, iou=IOU_THRES, device="cpu", verbose=False)[0]

        pt_mask = merged_mask_from_ultralytics_result(pt_res, h, w)
        onnx_mask = merged_mask_from_ultralytics_result(onnx_res, h, w)
        if run_rknn and rknn is not None:
            rknn_mask = run_rknn_mask(rknn, img)
        else:
            rknn_mask = np.zeros((h, w), dtype=np.uint8)

        pt_iou, pt_dice = iou_dice(pt_mask, gt)
        onnx_iou, onnx_dice = iou_dice(onnx_mask, gt)
        rknn_iou, rknn_dice = iou_dice(rknn_mask, gt) if run_rknn else (float("nan"), float("nan"))

        align_pt_onnx, _ = iou_dice(pt_mask, onnx_mask)
        align_pt_rknn, _ = iou_dice(pt_mask, rknn_mask) if run_rknn else (float("nan"), float("nan"))

        sum_pt_iou += pt_iou
        sum_onnx_iou += onnx_iou
        if run_rknn:
            sum_rknn_iou += rknn_iou
        sum_pt_dice += pt_dice
        sum_onnx_dice += onnx_dice
        if run_rknn:
            sum_rknn_dice += rknn_dice
        sum_align_pt_onnx += align_pt_onnx
        if run_rknn:
            sum_align_pt_rknn += align_pt_rknn

        rows.append(
            {
                "image": img_path.name,
                "pt_iou": pt_iou,
                "onnx_iou": onnx_iou,
                "rknn_iou": rknn_iou,
                "pt_dice": pt_dice,
                "onnx_dice": onnx_dice,
                "rknn_dice": rknn_dice,
                "align_pt_onnx_iou": align_pt_onnx,
                "align_pt_rknn_iou": align_pt_rknn,
            }
        )

    n = max(len(rows), 1)
    summary = {
        "count": len(rows),
        "pt_mean_iou": sum_pt_iou / n,
        "onnx_mean_iou": sum_onnx_iou / n,
        "rknn_mean_iou": (sum_rknn_iou / n) if run_rknn else None,
        "pt_mean_dice": sum_pt_dice / n,
        "onnx_mean_dice": sum_onnx_dice / n,
        "rknn_mean_dice": (sum_rknn_dice / n) if run_rknn else None,
        "align_pt_onnx_mean_iou": sum_align_pt_onnx / n,
        "align_pt_rknn_mean_iou": (sum_align_pt_rknn / n) if run_rknn else None,
    }

    detail_csv = out_dir / "detail_metrics.csv"
    with detail_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()) if rows else ["image"])
        writer.writeheader()
        for r in rows:
            writer.writerow(r)

    report = {
        "models": {
            "pt": str(pt_path),
            "onnx": str(onnx_path),
            "rknn": str(rknn_path),
        },
        "dataset": {
            "image_dir": str(image_dir),
            "label_dir": str(label_dir),
            "sampled_dir": str(sampled_dir),
            "sample_count": len(sampled),
        },
        "params": {
            "imgsz": IMG_SIZE,
            "conf": CONF_THRES,
            "iou": IOU_THRES,
            "mask_thres": MASK_THRES,
            "min_area": MIN_AREA,
            "roi_top_ratio": ROI_TOP_RATIO,
        },
        "summary": summary,
        "rknn_runtime": {
            "enabled": USE_RKNN_IF_AVAILABLE,
            "running": run_rknn,
            "message": rknn_init_msg,
        },
        "detail_csv": str(detail_csv),
    }

    report_json = out_dir / "report.json"
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if rknn is not None:
        rknn.release()

    print("=" * 72)
    print("功能级对齐验证完成")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print(f"detail: {detail_csv}")
    print(f"report: {report_json}")
    print("=" * 72)


if __name__ == "__main__":
    main()
