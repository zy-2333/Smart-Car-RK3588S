#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明：
1) 从指定数据集目录随机抽样约100张图片，复制到 onnx_test/sampled_images。
2) 使用 ONNX 分割模型进行推理（YOLOv8-seg）。
3) 输出两类结果：
   - 直观可视化图（叠加轮廓和置信度）
   - Labelme 可读 JSON（同名 json，包含 polygon）
4) 生成简要统计报告，便于确认 ONNX 模型可用性。
"""

from __future__ import annotations

# ============================= 修改区（可调参数） =============================
ONNX_MODEL_PATH = "artifacts/rknn_seg_int8/0403/best/onnx/best_op19_0403.onnx"
SOURCE_IMAGE_DIR = "datasets/zzj_result"

WORK_DIR = "onnx_test"
SAMPLED_IMAGE_DIR = "onnx_test/sampled_images"
VIS_DIR = "onnx_test/outputs/vis"
JSON_DIR = "onnx_test/outputs/labelme_json"
REPORT_JSON = "onnx_test/outputs/report.json"

SAMPLE_COUNT = 100
RANDOM_SEED = 42

IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.50
DEVICE = "cpu"  # 可改为 "0"代表 GPU

CLASS_NAMES = {0: "road"}
MASK_COLOR = (60, 200, 60)
LINE_COLOR = (0, 255, 255)
TEXT_COLOR = (0, 255, 255)
# ============================================================================

import json
import random
import shutil
from pathlib import Path

import cv2
from ultralytics import YOLO


def iter_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def safe_mkdirs(*dirs: Path):
    for d in dirs:
        d.mkdir(parents=True, exist_ok=True)


def sample_images(src_dir: Path, dst_dir: Path, k: int, seed: int) -> list[Path]:
    all_imgs = list(iter_images(src_dir))
    if not all_imgs:
        raise RuntimeError(f"未找到图片: {src_dir}")

    random.seed(seed)
    if len(all_imgs) > k:
        chosen = random.sample(all_imgs, k)
    else:
        chosen = all_imgs

    # 清空旧采样目录
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True, exist_ok=True)

    out = []
    for p in sorted(chosen):
        dst = dst_dir / p.name
        shutil.copy2(p, dst)
        out.append(dst)
    return out


def to_polygon_i32(points_xy):
    if points_xy is None or len(points_xy) < 3:
        return None
    pts = points_xy.astype("float32")
    return pts.astype("int32").reshape((-1, 1, 2))


def to_labelme_json_payload(img_path: Path, image_h: int, image_w: int, shapes: list[dict]):
    return {
        "version": "5.2.1",
        "flags": {},
        "shapes": shapes,
        "imagePath": img_path.name,
        "imageData": None,
        "imageHeight": int(image_h),
        "imageWidth": int(image_w),
    }


def main():
    proj = Path(__file__).resolve().parents[1]
    onnx_path = (proj / ONNX_MODEL_PATH).resolve()
    src_dir = (proj / SOURCE_IMAGE_DIR).resolve()

    work_dir = (proj / WORK_DIR).resolve()
    sampled_dir = (proj / SAMPLED_IMAGE_DIR).resolve()
    vis_dir = (proj / VIS_DIR).resolve()
    json_dir = (proj / JSON_DIR).resolve()
    report_json = (proj / REPORT_JSON).resolve()

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX 模型不存在: {onnx_path}")
    if not src_dir.exists():
        raise FileNotFoundError(f"源图片目录不存在: {src_dir}")

    safe_mkdirs(work_dir, vis_dir, json_dir)

    sampled = sample_images(src_dir, sampled_dir, SAMPLE_COUNT, RANDOM_SEED)
    model = YOLO(str(onnx_path), task="segment")

    n_images = 0
    n_images_with_obj = 0
    n_instances = 0

    for img_path in sampled:
        img = cv2.imread(str(img_path))
        if img is None:
            continue

        res = model.predict(
            source=str(img_path),
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=DEVICE,
            verbose=False,
        )[0]

        vis = img.copy()
        shapes = []

        if res.masks is not None and res.boxes is not None:
            polys = res.masks.xy
            cls_arr = res.boxes.cls.tolist() if res.boxes.cls is not None else []
            conf_arr = res.boxes.conf.tolist() if res.boxes.conf is not None else []

            n_inst = min(len(polys), len(cls_arr))
            if n_inst > 0:
                n_images_with_obj += 1
            n_instances += n_inst

            for i in range(n_inst):
                poly = to_polygon_i32(polys[i])
                if poly is None:
                    continue

                cls_id = int(cls_arr[i])
                score = float(conf_arr[i]) if i < len(conf_arr) else 0.0
                cls_name = CLASS_NAMES.get(cls_id, str(cls_id))

                # 可视化
                cv2.polylines(vis, [poly], True, LINE_COLOR, 2)
                mask_layer = vis.copy()
                cv2.fillPoly(mask_layer, [poly], MASK_COLOR)
                vis = cv2.addWeighted(mask_layer, 0.30, vis, 0.70, 0)

                m = cv2.moments(poly)
                if m["m00"] != 0:
                    cx = int(m["m10"] / m["m00"])
                    cy = int(m["m01"] / m["m00"])
                    cv2.putText(
                        vis,
                        f"{cls_name} {score:.2f}",
                        (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        TEXT_COLOR,
                        2,
                        cv2.LINE_AA,
                    )

                # Labelme shape
                pts = [[float(x), float(y)] for x, y in polys[i]]
                if len(pts) >= 3:
                    shapes.append(
                        {
                            "label": cls_name,
                            "points": pts,
                            "group_id": None,
                            "description": f"score={score:.6f};class_id={cls_id}",
                            "shape_type": "polygon",
                            "flags": {},
                        }
                    )

        # 输出
        cv2.imwrite(str(vis_dir / img_path.name), vis)
        h, w = img.shape[:2]
        payload = to_labelme_json_payload(img_path, h, w, shapes)
        (json_dir / f"{img_path.stem}.json").write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        n_images += 1

    report = {
        "onnx_model": str(onnx_path),
        "sample_source": str(src_dir),
        "sampled_image_dir": str(sampled_dir),
        "vis_dir": str(vis_dir),
        "labelme_json_dir": str(json_dir),
        "sampled_count": len(sampled),
        "processed_images": n_images,
        "images_with_instances": n_images_with_obj,
        "total_instances": n_instances,
        "params": {
            "imgsz": IMG_SIZE,
            "conf": CONF_THRES,
            "iou": IOU_THRES,
            "device": DEVICE,
        },
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 70)
    print(f"ONNX      : {onnx_path}")
    print(f"Sampled   : {len(sampled)} images -> {sampled_dir}")
    print(f"VIS       : {vis_dir}")
    print(f"Labelme   : {json_dir}")
    print(f"Report    : {report_json}")
    print(f"Instances : {n_instances} (images with obj: {n_images_with_obj})")
    print("=" * 70)


if __name__ == "__main__":
    main()
