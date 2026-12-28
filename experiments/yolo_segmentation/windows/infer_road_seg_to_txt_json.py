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
import statistics
import time
from pathlib import Path
from typing import Iterable

# 在导入 torch 前配置显存分配策略（兼容性版本，避免平台不支持告警）
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:64")

import torch
from ultralytics import YOLO


# ========================= 可配置参数区 =========================
# 模型路径（默认使用本次训练得到的 best.pt）
MODEL_PATH = Path("./runs/segment/runs/segment/road_yolov8m_seg/weights/best.pt")

# 输入路径：包含大量图片的文件夹
INPUT_DIR = Path("./datasets/100road_segmentation/images")

# 输出根目录：会自动创建 txt 与 json 子目录
OUTPUT_DIR = Path("./outputs/100road_segmentation")

# 推理参数
IMG_SIZE = 512
CONF_THRES = 0.25
IOU_THRES = 0.5
DEVICE = "0"  # "0" 表示 GPU0；若无 GPU 可改为 "cpu"
BATCH_SIZE = 16  # 低显存场景建议固定为1
HALF = True     # NVIDIA GPU 建议开启半精度，降低显存占用

# 单次送入 predict 的图片路径数量，防止 "Too many open files"
SOURCE_CHUNK_SIZE = 64

# 运行模式：
# - "export": 批量推理并导出 txt/json/conf（原逻辑）
# - "benchmark": 仅测速，不写任何输出文件
RUN_MODE = "export"

# 基准测试参数
WARMUP_IMAGES = 32      # 预热图片数（不计入统计）
BENCHMARK_MAX_IMAGES = 0  # 参与统计的图片数量，0 表示全量
BENCHMARK_REPEAT = 1    # 重复测试轮数（>=1）

# 类别映射（本项目为单类别 road）
CLASS_NAMES = {0: "road"}
# ==============================================================


def _env_int(name: str, default: int) -> int:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    try:
        return int(v)
    except Exception:
        return default


def _env_float(name: str, default: float) -> float:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    try:
        return float(v)
    except Exception:
        return default


def _env_bool(name: str, default: bool) -> bool:
    v = os.getenv(name)
    if v is None or v == "":
        return default
    return str(v).strip().lower() in {"1", "true", "yes", "y", "on"}


def _env_str(name: str, default: str) -> str:
    v = os.getenv(name)
    return default if v is None or v == "" else str(v)


# 支持通过环境变量覆盖关键参数，便于快速压测
# 例如：$env:BENCH_BATCH_SIZE='32'; python infer_road_seg_to_txt_json.py
IMG_SIZE = _env_int("BENCH_IMG_SIZE", IMG_SIZE)
CONF_THRES = _env_float("BENCH_CONF", CONF_THRES)
IOU_THRES = _env_float("BENCH_IOU", IOU_THRES)
DEVICE = _env_str("BENCH_DEVICE", DEVICE)
BATCH_SIZE = _env_int("BENCH_BATCH_SIZE", BATCH_SIZE)
HALF = _env_bool("BENCH_HALF", HALF)
SOURCE_CHUNK_SIZE = _env_int("BENCH_SOURCE_CHUNK", SOURCE_CHUNK_SIZE)
RUN_MODE = _env_str("BENCH_RUN_MODE", RUN_MODE)
WARMUP_IMAGES = _env_int("BENCH_WARMUP_IMAGES", WARMUP_IMAGES)
BENCHMARK_MAX_IMAGES = _env_int("BENCH_MAX_IMAGES", BENCHMARK_MAX_IMAGES)
BENCHMARK_REPEAT = _env_int("BENCH_REPEAT", BENCHMARK_REPEAT)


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


def run_predict_with_fallback(model: YOLO, image_chunk: list[Path]):
    """
    对单个分块执行推理：
    - 优先使用配置的 IMG_SIZE
    - 若显存不足，自动降到更小分辨率重试
    """
    sizes = []
    for s in [IMG_SIZE, 512, 448, 384, 320]:
        if s not in sizes:
            sizes.append(s)

    last_exc = None
    oom_happened = False
    for sz in sizes:
        try:
            if torch.cuda.is_available() and str(DEVICE) != "cpu":
                torch.cuda.empty_cache()

            return model.predict(
                source=[str(p) for p in image_chunk],
                imgsz=sz,
                conf=CONF_THRES,
                iou=IOU_THRES,
                device=DEVICE,
                batch=BATCH_SIZE,
                half=HALF,
                verbose=False,
                stream=True,
            )
        except Exception as e:
            last_exc = e
            if is_oom_error(e):
                oom_happened = True
                print(f"[警告] OOM，自动降分辨率重试: imgsz={sz}")
                continue
            raise

    # GPU 下持续 OOM 时，自动回退该分块到 CPU，避免整任务中断
    if oom_happened and str(DEVICE) != "cpu":
        print("[警告] 当前分块在GPU上持续OOM，自动切换CPU处理该分块。")
        return model.predict(
            source=[str(p) for p in image_chunk],
            imgsz=320,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device="cpu",
            batch=1,
            half=False,
            verbose=False,
            stream=True,
        )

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


def sync_if_cuda(device: str):
    """在 GPU 上进行同步，确保计时准确。"""
    if torch.cuda.is_available() and str(device) != "cpu":
        torch.cuda.synchronize()


def run_single_predict(model: YOLO, image_chunk: list[Path], imgsz: int, device: str, batch: int, half: bool):
    """执行单次 predict，不做导出，仅用于测速。"""
    return model.predict(
        source=[str(p) for p in image_chunk],
        imgsz=imgsz,
        conf=CONF_THRES,
        iou=IOU_THRES,
        device=device,
        batch=batch,
        half=half,
        verbose=False,
        stream=False,
    )


def benchmark_model(model: YOLO, image_list: list[Path]):
    """测试模型主要性能指标：平均延迟、分位数延迟、吞吐率。"""
    if not image_list:
        raise RuntimeError(f"输入目录中未找到图片: {INPUT_DIR}")

    repeat = max(1, int(BENCHMARK_REPEAT))
    max_images = int(BENCHMARK_MAX_IMAGES)
    if max_images > 0:
        image_list = image_list[:max_images]

    warmup_n = max(0, int(WARMUP_IMAGES))
    warmup_list = image_list[:warmup_n]

    latency_ms_per_image_all = []
    chunk_time_all = []
    total_images_all = 0

    print("=" * 70)
    print("[Benchmark] YOLOv8 分割推理测速")
    print(f"模型: {MODEL_PATH}")
    print(f"输入目录: {INPUT_DIR}")
    print(f"统计图片数: {len(image_list)}")
    print(f"预热图片数: {len(warmup_list)}")
    print(f"重复轮数: {repeat}")
    print(f"设备: {DEVICE}, batch={BATCH_SIZE}, half={HALF}, imgsz={IMG_SIZE}")

    # 预热（不计入统计）
    if warmup_list:
        print("[Benchmark] 开始预热...")
        for chunk in chunked(warmup_list, SOURCE_CHUNK_SIZE):
            sync_if_cuda(DEVICE)
            _ = run_single_predict(model, chunk, IMG_SIZE, DEVICE, BATCH_SIZE, HALF)
            sync_if_cuda(DEVICE)
        print("[Benchmark] 预热完成")

    print("[Benchmark] 开始正式计时...")
    for ridx in range(repeat):
        round_start = time.perf_counter()
        n_done_round = 0

        for image_chunk in chunked(image_list, SOURCE_CHUNK_SIZE):
            sync_if_cuda(DEVICE)
            t0 = time.perf_counter()
            _ = run_single_predict(model, image_chunk, IMG_SIZE, DEVICE, BATCH_SIZE, HALF)
            sync_if_cuda(DEVICE)
            t1 = time.perf_counter()

            chunk_s = t1 - t0
            n_img = len(image_chunk)
            if n_img > 0:
                latency_ms = (chunk_s / n_img) * 1000.0
                for _ in range(n_img):
                    latency_ms_per_image_all.append(latency_ms)

            chunk_time_all.append(chunk_s)
            total_images_all += n_img
            n_done_round += n_img

            if n_done_round % 100 == 0 or n_done_round == len(image_list):
                print(f"[Benchmark][Round {ridx + 1}/{repeat}] 进度: {n_done_round}/{len(image_list)}")

        round_end = time.perf_counter()
        print(f"[Benchmark][Round {ridx + 1}] 用时: {(round_end - round_start):.3f}s")

        if torch.cuda.is_available() and str(DEVICE) != "cpu":
            torch.cuda.empty_cache()
        gc.collect()

    total_time_s = sum(chunk_time_all)
    if total_images_all == 0 or total_time_s <= 0:
        raise RuntimeError("基准测试失败：未统计到有效推理数据。")

    avg_latency_ms = statistics.mean(latency_ms_per_image_all)
    min_latency_ms = min(latency_ms_per_image_all)
    max_latency_ms = max(latency_ms_per_image_all)

    sorted_lat = sorted(latency_ms_per_image_all)

    def percentile(data: list[float], p: float) -> float:
        if not data:
            return float("nan")
        k = max(0, min(len(data) - 1, int(round((p / 100.0) * (len(data) - 1)))))
        return data[k]

    p50 = percentile(sorted_lat, 50)
    p90 = percentile(sorted_lat, 90)
    p95 = percentile(sorted_lat, 95)
    p99 = percentile(sorted_lat, 99)

    throughput_img_s = total_images_all / total_time_s
    fps_equivalent = throughput_img_s

    print("=" * 70)
    print("[Benchmark] 结果")
    print(f"总推理图片数: {total_images_all}")
    print(f"总计时耗时: {total_time_s:.3f} s")
    print(f"平均延迟: {avg_latency_ms:.3f} ms/张")
    print(f"最小延迟: {min_latency_ms:.3f} ms/张")
    print(f"最大延迟: {max_latency_ms:.3f} ms/张")
    print(f"P50 延迟: {p50:.3f} ms/张")
    print(f"P90 延迟: {p90:.3f} ms/张")
    print(f"P95 延迟: {p95:.3f} ms/张")
    print(f"P99 延迟: {p99:.3f} ms/张")
    print(f"吞吐率: {throughput_img_s:.3f} 张/秒")
    print(f"FPS(等价): {fps_equivalent:.3f}")
    print("=" * 70)


def main():
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型不存在: {MODEL_PATH}")
    if not INPUT_DIR.exists():
        raise FileNotFoundError(f"输入目录不存在: {INPUT_DIR}")

    model = YOLO(str(MODEL_PATH))

    image_list = list(iter_images(INPUT_DIR))
    if not image_list:
        raise RuntimeError(f"输入目录中未找到图片: {INPUT_DIR}")

    if RUN_MODE.lower() == "benchmark":
        benchmark_model(model, image_list)
        return

    txt_dir, json_dir, conf_dir = ensure_dirs(OUTPUT_DIR)

    print("=" * 70)
    print(f"模型: {MODEL_PATH}")
    print(f"输入目录: {INPUT_DIR}")
    print(f"输出目录: {OUTPUT_DIR}")
    print(f"图片数量: {len(image_list)}")
    print(f"推理设备: {DEVICE}, batch={BATCH_SIZE}, half={HALF}")
    print("开始推理...")

    n_done = 0
    n_with_obj = 0

    # 分块推理，避免一次性传入超大列表导致句柄耗尽
    for image_chunk in chunked(image_list, SOURCE_CHUNK_SIZE):
        results = run_predict_with_fallback(model, image_chunk)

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

        if torch.cuda.is_available() and str(DEVICE) != "cpu":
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
