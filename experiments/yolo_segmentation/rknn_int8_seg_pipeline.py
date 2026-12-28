#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明：
1) 使用已有 YOLOv8-seg 的 PT 模型导出 ONNX（固定 opset=19，面向 RKNN-Toolkit2）。
2) 按“图片+标签成对”规则，创建量化校准数据文件夹（images/ + labels/）。
3) 生成 RKNN INT8 所需 dataset.txt（每行一张校准图片路径）。
4) 按 RK 官方流程将 ONNX 转为 RK3588 的 INT8 RKNN。
5) 额外输出一份转换报告，记录参数与产物路径，便于复现实验。

注意：
- 本脚本面向 YOLOv8-seg（分割）。后处理建议保持 PT/ONNX/RKNN 一致（box+mask+letterbox逆变换）。
- 为避免 ONNX 兼容问题，导出采用 opset 19、静态尺寸。
"""

from __future__ import annotations

# ============================= 修改区（可按需调整） =============================
# 1) 模型与数据
PT_MODEL = "runs/segment/runs/segment/road_yolov8m_seg/weights/best.pt"
DATASET_YAML = "datasets/100withtag_yolo_seg/dataset.yaml"

# 2) 目标平台与转换参数
TARGET_PLATFORM = "rk3588"
IMG_SIZE = 640
ONNX_OPSET = 19
SIMPLIFY_ONNX = False
QUANT_DTYPE = "i8"  # 固定 i8

# 3) 校准集构建参数
#    建议 100~500 张即可；本项目总量较少，可直接全量或取 200。
CALIB_MAX_IMAGES = 200
CALIB_SPLIT = "train"          # train / val / test
COPY_MODE = "copy"             # copy / symlink
SEED = 42

# 4) 命名参数
#    模型名会包含日期标签（MMDD）。可手工指定；留空则自动按系统时间生成。
DATE_TAG_OVERRIDE = "0403"

# 5) 输出根目录
ARTIFACT_ROOT = "artifacts/rknn_seg_int8"
# ===============================================================================

import json
import random
import shutil
from datetime import datetime
from pathlib import Path

import yaml
from rknn.api import RKNN
from ultralytics import YOLO


def _resolve_date_tag() -> str:
    if DATE_TAG_OVERRIDE.strip():
        return DATE_TAG_OVERRIDE.strip()
    return datetime.now().strftime("%m%d")


def _iter_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def _load_dataset_yaml(dataset_yaml: Path, project_root: Path) -> tuple[Path, Path]:
    cfg = yaml.safe_load(dataset_yaml.read_text(encoding="utf-8"))
    raw_root = str(cfg.get("path", "."))
    # 优先按项目根目录解析（常见写法：datasets/xxx）；失败再按 yaml 所在目录解析。
    cand1 = (project_root / raw_root).resolve()
    cand2 = (dataset_yaml.parent / raw_root).resolve()
    root = cand1 if cand1.exists() else cand2

    split_key = CALIB_SPLIT
    images_rel = cfg.get(split_key, f"images/{split_key}")
    if not isinstance(images_rel, str):
        raise ValueError(f"dataset.yaml 的 {split_key} 字段不是字符串: {images_rel}")

    images_dir = (root / images_rel).resolve()
    labels_dir = Path(str(images_dir).replace("/images/", "/labels/")).resolve()
    return images_dir, labels_dir


def _pair_image_label(images_dir: Path, labels_dir: Path) -> list[tuple[Path, Path]]:
    pairs: list[tuple[Path, Path]] = []
    for img in _iter_images(images_dir):
        rel = img.relative_to(images_dir)
        lab = (labels_dir / rel).with_suffix(".txt")
        if lab.exists():
            pairs.append((img, lab))
    return pairs


def _materialize_calib_pairs(
    pairs: list[tuple[Path, Path]], out_images: Path, out_labels: Path, max_images: int, seed: int
) -> list[tuple[Path, Path]]:
    random.seed(seed)
    use = pairs
    if len(use) > max_images:
        use = random.sample(use, max_images)

    out_images.mkdir(parents=True, exist_ok=True)
    out_labels.mkdir(parents=True, exist_ok=True)

    materialized: list[tuple[Path, Path]] = []
    for img, lab in sorted(use):
        dst_img = out_images / img.name
        dst_lab = out_labels / (img.stem + ".txt")

        if COPY_MODE == "symlink":
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()
            if dst_lab.exists() or dst_lab.is_symlink():
                dst_lab.unlink()
            dst_img.symlink_to(img)
            dst_lab.symlink_to(lab)
        else:
            shutil.copy2(img, dst_img)
            shutil.copy2(lab, dst_lab)

        materialized.append((dst_img, dst_lab))

    return materialized


def _write_dataset_txt(calib_images_dir: Path, dataset_txt: Path) -> int:
    imgs = [p for p in sorted(calib_images_dir.iterdir()) if p.is_file()]
    dataset_txt.parent.mkdir(parents=True, exist_ok=True)
    with dataset_txt.open("w", encoding="utf-8") as f:
        for p in imgs:
            f.write(str(p.as_posix()) + "\n")
    return len(imgs)


def _export_onnx(pt_path: Path, onnx_path: Path):
    model = YOLO(str(pt_path))
    model.export(
        format="onnx",
        imgsz=IMG_SIZE,
        opset=ONNX_OPSET,
        simplify=SIMPLIFY_ONNX,
        dynamic=False,
    )

    default_onnx = pt_path.with_suffix(".onnx")
    if not default_onnx.exists():
        raise FileNotFoundError(f"导出失败，未找到 ONNX: {default_onnx}")

    onnx_path.parent.mkdir(parents=True, exist_ok=True)
    if onnx_path.exists():
        onnx_path.unlink()
    shutil.move(str(default_onnx), str(onnx_path))


def _build_rknn_int8(onnx_path: Path, dataset_txt: Path, rknn_out: Path):
    rknn = RKNN(verbose=False)

    ret = rknn.config(
        target_platform=TARGET_PLATFORM,
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        optimization_level=3,
    )
    if ret != 0:
        raise RuntimeError(f"rknn.config failed: {ret}")

    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx failed: {ret}")

    ret = rknn.build(
        do_quantization=True,
        dataset=str(dataset_txt),
    )
    if ret != 0:
        raise RuntimeError(f"rknn.build failed: {ret}")

    rknn_out.parent.mkdir(parents=True, exist_ok=True)
    ret = rknn.export_rknn(str(rknn_out))
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn failed: {ret}")

    rknn.release()


def main():
    proj = Path(__file__).resolve().parent
    pt_path = (proj / PT_MODEL).resolve()
    dataset_yaml = (proj / DATASET_YAML).resolve()

    if not pt_path.exists():
        raise FileNotFoundError(f"PT 模型不存在: {pt_path}")
    if not dataset_yaml.exists():
        raise FileNotFoundError(f"dataset.yaml 不存在: {dataset_yaml}")

    date_tag = _resolve_date_tag()
    model_stem = pt_path.stem

    run_root = (proj / ARTIFACT_ROOT / date_tag / model_stem).resolve()
    quant_root = run_root / "quant_dataset"
    quant_images = quant_root / "images"
    quant_labels = quant_root / "labels"
    dataset_txt = quant_root / "dataset.txt"
    onnx_out = run_root / "onnx" / f"{model_stem}_op{ONNX_OPSET}_{date_tag}.onnx"
    rknn_out = run_root / "rknn" / f"{model_stem}_{TARGET_PLATFORM}_{QUANT_DTYPE}_{date_tag}.rknn"
    report_json = run_root / "report.json"

    images_dir, labels_dir = _load_dataset_yaml(dataset_yaml, proj)
    if not images_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"标签目录不存在: {labels_dir}")

    pairs = _pair_image_label(images_dir, labels_dir)
    if not pairs:
        raise RuntimeError("未找到任何成对的图片+标签，无法构建量化集")

    # 清理旧量化目录后重建
    if quant_root.exists():
        shutil.rmtree(quant_root)

    materialized = _materialize_calib_pairs(
        pairs=pairs,
        out_images=quant_images,
        out_labels=quant_labels,
        max_images=CALIB_MAX_IMAGES,
        seed=SEED,
    )

    n_calib = _write_dataset_txt(quant_images, dataset_txt)
    if n_calib == 0:
        raise RuntimeError("dataset.txt 为空")

    print("[1/3] 导出 ONNX...")
    _export_onnx(pt_path, onnx_out)

    print("[2/3] 执行 RKNN INT8 转换...")
    _build_rknn_int8(onnx_out, dataset_txt, rknn_out)

    print("[3/3] 写出报告...")
    report = {
        "date_tag": date_tag,
        "pt_model": str(pt_path),
        "target": TARGET_PLATFORM,
        "dtype": QUANT_DTYPE,
        "imgsz": IMG_SIZE,
        "onnx_opset": ONNX_OPSET,
        "simplify_onnx": SIMPLIFY_ONNX,
        "dataset_yaml": str(dataset_yaml),
        "calib_split": CALIB_SPLIT,
        "calib_selected": len(materialized),
        "calib_images_dir": str(quant_images),
        "calib_labels_dir": str(quant_labels),
        "dataset_txt": str(dataset_txt),
        "onnx_out": str(onnx_out),
        "rknn_out": str(rknn_out),
    }
    report_json.parent.mkdir(parents=True, exist_ok=True)
    report_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    print("=" * 72)
    print(f"PT      : {pt_path}")
    print(f"ONNX    : {onnx_out}")
    print(f"RKNN I8 : {rknn_out}")
    print(f"量化图像: {quant_images}")
    print(f"量化标签: {quant_labels}")
    print(f"dataset : {dataset_txt} ({n_calib} images)")
    print(f"报告    : {report_json}")
    print("=" * 72)


if __name__ == "__main__":
    main()
