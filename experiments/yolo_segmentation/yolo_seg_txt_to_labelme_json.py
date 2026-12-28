#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能：
把 YOLOv8 分割 txt 标签批量转换为 Labelme 可直接显示的 json。
转换后，Labelme 打开图片目录即可看到多边形覆盖层。

说明：
- 输入 txt 格式：class_id x1 y1 x2 y2 ...（归一化坐标）
- 输出 json 文件名与图片同名，默认写到图片目录
"""

from __future__ import annotations

# ============================= 修改区 =============================
IMAGES_DIR = "artifacts/rknn_seg_int8/0403/best/quant_dataset/images"
LABELS_DIR = "artifacts/rknn_seg_int8/0403/best/quant_dataset/labels"
OUTPUT_JSON_DIR = "artifacts/rknn_seg_int8/0403/best/quant_dataset/images"  # 建议与图片同目录
CLASS_NAMES = {0: "road"}
# ================================================================

import json
from pathlib import Path

import cv2


def parse_seg_line(line: str):
    sp = line.strip().split()
    if len(sp) < 7:
        return None
    cls_id = int(float(sp[0]))
    nums = [float(x) for x in sp[1:]]
    if len(nums) % 2 != 0:
        return None
    pts = []
    for i in range(0, len(nums), 2):
        pts.append((nums[i], nums[i + 1]))
    return cls_id, pts


def main():
    images_dir = Path(IMAGES_DIR)
    labels_dir = Path(LABELS_DIR)
    out_dir = Path(OUTPUT_JSON_DIR)

    if not images_dir.exists():
        raise FileNotFoundError(f"images dir not found: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"labels dir not found: {labels_dir}")

    out_dir.mkdir(parents=True, exist_ok=True)

    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    images = [p for p in sorted(images_dir.iterdir()) if p.is_file() and p.suffix.lower() in exts]

    n_ok = 0
    n_skip = 0
    for img_path in images:
        txt_path = labels_dir / f"{img_path.stem}.txt"
        if not txt_path.exists():
            n_skip += 1
            continue

        img = cv2.imread(str(img_path))
        if img is None:
            n_skip += 1
            continue
        h, w = img.shape[:2]

        shapes = []
        for line in txt_path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            parsed = parse_seg_line(line)
            if parsed is None:
                continue
            cls_id, pts_n = parsed

            pts = []
            for x_n, y_n in pts_n:
                x = max(0.0, min(float(w - 1), x_n * w))
                y = max(0.0, min(float(h - 1), y_n * h))
                pts.append([x, y])

            if len(pts) < 3:
                continue

            shapes.append(
                {
                    "label": CLASS_NAMES.get(cls_id, str(cls_id)),
                    "points": pts,
                    "group_id": None,
                    "description": f"class_id={cls_id}",
                    "shape_type": "polygon",
                    "flags": {},
                }
            )

        payload = {
            "version": "5.2.1",
            "flags": {},
            "shapes": shapes,
            "imagePath": img_path.name,
            "imageData": None,
            "imageHeight": int(h),
            "imageWidth": int(w),
        }

        out_json = out_dir / f"{img_path.stem}.json"
        out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        n_ok += 1

    print(f"done: {n_ok} json generated, skipped: {n_skip}")
    print(f"json dir: {out_dir}")


if __name__ == "__main__":
    main()
