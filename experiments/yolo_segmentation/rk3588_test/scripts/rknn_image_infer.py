#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RK3588 图片/目录推理脚本（RKNN + YOLOv8-seg）。

功能：
1) 输入单图或目录；
2) 批量推理并输出可视化 + mask + report.json；
3) 与 run_on_board.sh 对接，便于上板一键验证。
"""

from __future__ import annotations

# ============================= 修改区（默认参数） =============================
MODEL_PATH = "../models/best_rk3588_i8_ref_20260408.rknn"
INPUT_PATH = "../data/images"
OUTPUT_DIR = "../outputs/infer"
IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.55
MASK_THRES = 0.42
MIN_AREA = 0
ROI_TOP_RATIO = 0.0
MAX_IMAGES = 80
SAVE_VIS = True
SAVE_MASK = True
# ============================================================================

import argparse
import importlib
import json
from pathlib import Path

import cv2

from rknn_seg_postprocess import draw_result, letterbox, postprocess_yolov8_seg


def list_images(path: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    if path.is_file():
        return [path]
    return sorted([p for p in path.iterdir() if p.is_file() and p.suffix.lower() in exts])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=str, default=str((Path(__file__).resolve().parent / MODEL_PATH).resolve()))
    ap.add_argument("--input", type=str, default=str((Path(__file__).resolve().parent / INPUT_PATH).resolve()))
    ap.add_argument("--output", type=str, default=str((Path(__file__).resolve().parent / OUTPUT_DIR).resolve()))
    ap.add_argument("--imgsz", type=int, default=IMG_SIZE)
    ap.add_argument("--max-images", type=int, default=MAX_IMAGES)
    args = ap.parse_args()

    model_path = Path(args.model)
    input_path = Path(args.input)
    out_root = Path(args.output)

    vis_dir = out_root / "vis"
    mask_dir = out_root / "mask"
    out_root.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)

    if not model_path.exists():
        raise FileNotFoundError(f"model not found: {model_path}")
    if not input_path.exists():
        raise FileNotFoundError(f"input not found: {input_path}")

    images = list_images(input_path)
    if args.max_images > 0:
        images = images[: int(args.max_images)]
    if not images:
        raise RuntimeError(f"no images under {input_path}")

    rknnlite_api = importlib.import_module("rknnlite.api")
    RKNNLite = getattr(rknnlite_api, "RKNNLite")

    rk = RKNNLite()
    ret = rk.load_rknn(str(model_path))
    if ret != 0:
        raise RuntimeError(f"load_rknn failed: {ret}")
    ret = rk.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
    if ret != 0:
        raise RuntimeError(f"init_runtime failed: {ret}")

    report = {
        "model": str(model_path),
        "input": str(input_path),
        "num_images": len(images),
        "num_images_with_mask": 0,
        "items": [],
    }

    for idx, img_path in enumerate(images, 1):
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        lb, meta = letterbox(img, (args.imgsz, args.imgsz))
        rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        outs = rk.inference(inputs=[rgb])

        result = postprocess_yolov8_seg(
            outs,
            orig_hw=img.shape[:2],
            meta=meta,
            conf_thres=CONF_THRES,
            iou_thres=IOU_THRES,
            mask_thres=MASK_THRES,
            min_area=MIN_AREA,
            roi_top_ratio=ROI_TOP_RATIO,
        )

        merged_mask = result["merged_mask"]
        boxes = result["boxes"]
        has_mask = int((merged_mask > 0).any())
        report["num_images_with_mask"] += has_mask

        if SAVE_VIS:
            vis = draw_result(img, result)
            cv2.imwrite(str(vis_dir / f"{img_path.stem}_vis.jpg"), vis)
        if SAVE_MASK:
            cv2.imwrite(str(mask_dir / f"{img_path.stem}_mask.png"), merged_mask)

        item = {
            "image": img_path.name,
            "num_boxes": int(len(boxes)),
            "has_mask": bool(has_mask),
            "mask_pixels": int((merged_mask > 0).sum()),
        }
        report["items"].append(item)
        print(f"[{idx}/{len(images)}] {item['image']} -> boxes={item['num_boxes']}, has_mask={item['has_mask']}")

    rk.release()

    report_path = out_root / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print("=" * 72)
    print(f"[DONE] report: {report_path}")
    print("=" * 72)


if __name__ == "__main__":
    main()
