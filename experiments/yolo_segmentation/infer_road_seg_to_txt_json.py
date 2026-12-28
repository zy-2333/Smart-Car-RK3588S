"""
使用 YOLOv8 分割模型进行批量推理，并输出两种标签格式：
1) YOLOv8 分割 txt（可用于后续训练/评估）
2) Labelme 可视化 json（可直接在 Labelme 中查看多边形）

使用方式：
- 直接修改下面“可配置参数区”后运行
- 或按默认参数直接运行:
  D:/app/python311/python.exe infer_road_seg_to_txt_json.py
"""

from __future__ import annotations

import gc
import json
import os
from pathlib import Path
from typing import Iterable

# 在导入 torch 前配置显存分配策略（兼容性版本，避免平台不支持告警）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

import torch
from ultralytics import YOLO


# ========================= 可配置参数区 =========================
# 模型候选（至少包含 pt 与 onnx）
MODEL_CANDIDATES = {
    "pt": Path("./runs/segment/runs/segment/road_yolov8m_seg/weights/best.pt"),
    "onnx": Path("./runs/segment/runs/segment/road_yolov8m_seg/weights/best.onnx"),
}

# 选择使用哪种模型："pt" 或 "onnx"
# 也可通过环境变量 MODEL_VARIANT 覆盖，如：MODEL_VARIANT=onnx
MODEL_VARIANT = os.environ.get("MODEL_VARIANT", "pt").strip().lower()

# 输入路径：包含大量图片的文件夹
INPUT_DIR = Path("./datasets/100road_segmentation/images")

# 输出根目录：会自动创建 txt 与 json 子目录
OUTPUT_DIR = Path("./outputs/100road_segmentation")
# 是否按模型后缀区分输出目录，避免 pt/onnx 结果互相覆盖
OUTPUT_DIR_APPEND_MODEL_VARIANT = True

# 推理参数
IMG_SIZE = 512
CONF_THRES = 0.25
IOU_THRES = 0.5
DEVICE = os.environ.get("INFER_DEVICE", "0")  # "0" 表示 GPU0；若无 GPU 可改为 "cpu"
BATCH_SIZE = 16  # 低显存场景建议固定为1
HALF = True     # NVIDIA GPU 建议开启半精度，降低显存占用

# 单次送入 predict 的图片路径数量，防止 "Too many open files"
SOURCE_CHUNK_SIZE = 64

# 类别映射（本项目为单类别 road）
CLASS_NAMES = {0: "road"}
# ==============================================================


def get_model_path_and_format() -> tuple[Path, str]:
    """根据 MODEL_VARIANT 选择模型路径并返回模型格式。"""
    if MODEL_VARIANT not in MODEL_CANDIDATES:
        allow = ", ".join(sorted(MODEL_CANDIDATES.keys()))
        raise ValueError(f"MODEL_VARIANT 无效: {MODEL_VARIANT}，可选: {allow}")

    model_path = MODEL_CANDIDATES[MODEL_VARIANT]
    model_fmt = model_path.suffix.lower().lstrip(".")
    return model_path, model_fmt


def resolve_output_dir(base_output_dir: Path, model_variant: str) -> Path:
    """按模型变体生成输出目录，防止不同模型推理结果互相覆盖。"""
    if not OUTPUT_DIR_APPEND_MODEL_VARIANT:
        return base_output_dir
    return base_output_dir.with_name(f"{base_output_dir.name}_{model_variant}")


def resolve_runtime_device(requested_device: str) -> str:
    """若请求 GPU 但当前不可用，自动回退 CPU。"""
    dev = str(requested_device).strip().lower()
    if dev != "cpu" and not torch.cuda.is_available():
        print(f"[提示] CUDA 不可用，设备从 {requested_device} 自动回退为 cpu")
        return "cpu"
    return requested_device


def iter_images(folder: Path) -> Iterable[Path]:
    """遍历输入目录中的常见图片文件。"""
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def ensure_dirs(root: Path) -> tuple[Path, Path, Path]:
    """创建输出目录结构。"""
    txt_dir = root / "txt"
    json_dir = root / "json"
    conf_dir = root / "conf"
    txt_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)
    conf_dir.mkdir(parents=True, exist_ok=True)
    return txt_dir, json_dir, conf_dir


def chunked(items: list[Path], chunk_size: int):
    """按固定大小分块，避免一次性打开过多文件。"""
    if chunk_size <= 0:
        chunk_size = 1
    for i in range(0, len(items), chunk_size):
        yield items[i : i + chunk_size]


def is_oom_error(exc: BaseException) -> bool:
    msg = str(exc).lower()
    return "out of memory" in msg or "cuda out of memory" in msg


def build_predict_params(model_fmt: str, imgsz: int, image_chunk: list[Path], runtime_device: str) -> dict:
    """按模型格式构建 predict 参数，处理 pt/onnx 兼容性。"""
    params = {
        "source": [str(p) for p in image_chunk],
        "imgsz": imgsz,
        "conf": CONF_THRES,
        "iou": IOU_THRES,
        "verbose": False,
        "stream": True,
    }

    # pt 支持 device/batch/half；onnx 走 ORT 时半精度参数通常不适用
    if model_fmt == "pt":
        # CPU 场景下 half 无效，且大 batch 常导致速度/稳定性问题
        use_batch = BATCH_SIZE if str(runtime_device).lower() != "cpu" else 1
        use_half = HALF if str(runtime_device).lower() != "cpu" else False
        params.update(
            {
                "device": runtime_device,
                "batch": use_batch,
                "half": use_half,
            }
        )
    else:
        params.update(
            {
                "device": runtime_device,
                "batch": 1,
                "half": False,
            }
        )
    return params


def run_predict_with_fallback(model: YOLO, image_chunk: list[Path], model_fmt: str, runtime_device: str):
    """
    对单个分块执行推理：
    - 优先使用配置的 IMG_SIZE
    - 若显存不足，自动降到更小分辨率重试
    """
    sizes = []
    if model_fmt == "onnx":
        # 常见导出的 YOLOv8 ONNX 为固定输入 640x640
        sizes = [640]
    else:
        for s in [IMG_SIZE, 512, 448, 384, 320]:
            if s not in sizes:
                sizes.append(s)

    last_exc = None
    oom_happened = False
    for sz in sizes:
        try:
            if torch.cuda.is_available() and str(runtime_device) != "cpu":
                torch.cuda.empty_cache()

            return model.predict(**build_predict_params(model_fmt, sz, image_chunk, runtime_device))
        except Exception as e:
            last_exc = e
            if is_oom_error(e):
                oom_happened = True
                print(f"[警告] OOM，自动降分辨率重试: imgsz={sz}")
                continue
            raise

    # GPU 下持续 OOM 时，自动回退该分块到 CPU，避免整任务中断
    if oom_happened and str(runtime_device) != "cpu":
        print("[警告] 当前分块在GPU上持续OOM，自动切换CPU处理该分块。")
        fallback_params = build_predict_params(model_fmt, 320, image_chunk, runtime_device)
        fallback_params.update({"device": "cpu", "batch": 1, "half": False})
        return model.predict(**fallback_params)

    # 所有降级方案都失败，抛出最后一个异常
    raise RuntimeError(f"分块推理在所有 imgsz 下均失败，最后错误: {last_exc}")


def to_yolo_seg_line(class_id: int, points_xy, w: int, h: int) -> str:
    """将像素坐标多边形转换为 YOLO 分割 txt 单行（归一化坐标）。"""
    coords = []
    for x, y in points_xy:
        nx = max(0.0, min(1.0, float(x) / w))
        ny = max(0.0, min(1.0, float(y) / h))
        coords.append(f"{nx:.6f} {ny:.6f}")
    return f"{class_id} " + " ".join(coords)


def to_labelme_shape(class_name: str, points_xy, score: float | None):
    """转换为 Labelme 的 polygon shape 结构。"""
    points = [[float(x), float(y)] for x, y in points_xy]
    flags = {}
    if score is not None:
        # 把置信度放到 flags 中，便于可视化时查看
        flags["score"] = round(float(score), 6)
    return {
        "label": class_name,
        "points": points,
        "group_id": None,
        "description": "",
        "shape_type": "polygon",
        "flags": flags,
    }


def save_labelme_json(json_path: Path, image_path: Path, image_h: int, image_w: int, shapes: list[dict]):
    """保存 Labelme 可视化 json。"""
    payload = {
        "version": "5.2.1",
        "flags": {},
        "shapes": shapes,
        # 使用绝对路径，避免 json 与图片不在同目录时找不到图片
        "imagePath": str(image_path.resolve()),
        "imageData": None,
        "imageHeight": int(image_h),
        "imageWidth": int(image_w),
    }
    with json_path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


def unique_output_stem(image_path: Path, input_root: Path) -> str:
    """根据相对路径生成唯一输出名，避免同名图片覆盖。"""
    try:
        rel = image_path.resolve().relative_to(input_root.resolve())
    except Exception:
        rel = Path(image_path.name)
    no_suffix = rel.with_suffix("")
    return str(no_suffix).replace("\\", "__").replace("/", "__")


def main():
    model_path, model_fmt = get_model_path_and_format()
    runtime_device = resolve_runtime_device(DEVICE)
    output_dir = resolve_output_dir(OUTPUT_DIR, MODEL_VARIANT)
    runtime_device_is_cpu = str(runtime_device).lower() == "cpu"

    if not model_path.exists():
        raise FileNotFoundError(f"模型不存在: {model_path}")
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"输入目录不存在: {INPUT_DIR}")

    txt_dir, json_dir, conf_dir = ensure_dirs(output_dir)

    model = YOLO(str(model_path))

    image_list = list(iter_images(INPUT_DIR))
    if not image_list:
        raise RuntimeError(f"输入目录中未找到图片: {INPUT_DIR}")

    print("=" * 70)
    print(f"模型: {model_path} ({model_fmt})")
    print(f"模型选择: MODEL_VARIANT={MODEL_VARIANT}")
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {output_dir}")
    print(f"图片数量: {len(image_list)}")
    if model_fmt == "pt":
        show_batch = BATCH_SIZE if not runtime_device_is_cpu else 1
        show_half = HALF if not runtime_device_is_cpu else False
        print(f"推理设备: {runtime_device}, batch={show_batch}, half={show_half}")
    else:
        print(f"推理设备: {runtime_device}, batch=1, half=False (非pt后端兼容模式)")
    print("开始推理...")

    n_done = 0
    n_with_obj = 0

    # 分块推理，避免一次性传入超大列表导致句柄耗尽
    # 注意：很多 onnx 导出为固定 batch=1，故此处按单图分块可避免维度不匹配
    chunk_size = SOURCE_CHUNK_SIZE if model_fmt == "pt" else 1
    for image_chunk in chunked(image_list, chunk_size):
        results = run_predict_with_fallback(model, image_chunk, model_fmt, runtime_device)

        for r in results:
            img_path = Path(r.path)
            stem = unique_output_stem(img_path, INPUT_DIR)
            h, w = r.orig_shape

            txt_lines = []
            json_shapes = []
            conf_lines = []

            if r.masks is not None and r.boxes is not None:
                polys = r.masks.xy  # 每个实例对应一个多边形点集（像素坐标）
                cls_arr = r.boxes.cls.tolist() if r.boxes.cls is not None else []
                conf_arr = r.boxes.conf.tolist() if r.boxes.conf is not None else []

                n_inst = min(len(polys), len(cls_arr))
                for i in range(n_inst):
                    points_xy = polys[i]
                    if points_xy is None or len(points_xy) < 3:
                        continue

                    class_id = int(cls_arr[i])
                    class_name = CLASS_NAMES.get(class_id, str(class_id))
                    score = conf_arr[i] if i < len(conf_arr) else None

                    txt_lines.append(to_yolo_seg_line(class_id, points_xy, w, h))
                    json_shapes.append(to_labelme_shape(class_name, points_xy, score))

                    conf_val = "" if score is None else f"{float(score):.6f}"
                    conf_lines.append(f"{i},{class_id},{class_name},{conf_val}")

            if txt_lines:
                n_with_obj += 1

            # 输出 txt（无目标时会写空文件，便于与图片一一对应）
            txt_path = txt_dir / f"{stem}.txt"
            txt_path.write_text("\n".join(txt_lines), encoding="utf-8")

            # 输出 json（Labelme 可视化）
            json_path = json_dir / f"{stem}.json"
            save_labelme_json(json_path, img_path, h, w, json_shapes)

            # 单独输出每张图的置信度文件（一图一文件）
            # 格式: instance_index,class_id,class_name,confidence
            conf_path = conf_dir / f"{stem}.txt"
            if conf_lines:
                conf_path.write_text("\n".join(conf_lines), encoding="utf-8")
            else:
                conf_path.write_text("", encoding="utf-8")

            n_done += 1
            if n_done % 50 == 0 or n_done == len(image_list):
                print(f"进度: {n_done}/{len(image_list)}")

        if torch.cuda.is_available() and str(runtime_device) != "cpu":
            torch.cuda.empty_cache()
        gc.collect()

    print("推理完成")
    print(f"总图片数: {n_done}")
    print(f"检出目标图片数: {n_with_obj}")
    print(f"TXT目录: {txt_dir}")
    print(f"JSON目录: {json_dir}")
    print(f"置信度目录(一图一文件): {conf_dir}")
    print("=" * 70)


if __name__ == "__main__":
    main()
