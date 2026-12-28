from __future__ import annotations

"""
功能说明（极速版，直接运行）：
1) 读取数据集图片（固定输入路径）。
2) 缩放 + ROI 裁剪（只看下半图）。
3) Gray + Gaussian + CLAHE + Sobel/Canny 融合边缘（兼顾速度与召回）。
4) 从底部开始逐行局部搜索左右边界点（速度优先）。
5) 输出：
    - boundary 可视化图（只画红色离散点）
    - 点坐标 txt（每行 x y）
6) 统计总耗时、单张平均耗时、近似 FPS。

注意：
- 本文件不需要命令行参数，直接执行即可。
- 想改路径/参数，只改“可修改区”。
"""

import glob
import os
import time
from typing import List, Optional, Tuple

import cv2
import numpy as np


# ===================== 可修改区（只改这里） =====================
CFG = {
    # 输入输出路径
    "input_glob": "../datasets/images/*.jpg",
    "out_dir": "output/boundary_fast",
    "points_dir": "output/boundary_points_fast",

    # 分辨率与ROI
    "width": 640,
    "height": 360,
    "roi_start": 0.55,  # 从图像高度55%开始处理

    # 检测参数（速度优先）
    "row_step": 1,          # 行步长，越小点越密、召回更高
    "search_band": 70,      # 局部搜索带宽
    "edge_percentile": 80,  # 边缘阈值分位数（降低可提升召回）
    "min_width": 35,        # 最小边界宽度（放宽减少漏检）
    "max_width": 360,       # 最大边界宽度（放宽减少漏检）
    "min_points": 8,        # 最少有效点（取消强限制）

    # 可视化参数
    "point_step": 1,        # 每隔多少点画一个（1=全部画出）
    "point_radius": 2,      # 点半径
    "point_color_bgr": (0, 0, 255),  # 红色

    # 运行节流（0 表示不节流）
    "target_fps": 30,
}
# =============================================================


def detect_boundary_points_fast(img_bgr: np.ndarray) -> Tuple[np.ndarray, Optional[np.ndarray], Optional[np.ndarray]]:
    width = int(CFG["width"])
    height = int(CFG["height"])
    roi_start = float(CFG["roi_start"])
    row_step = int(CFG["row_step"])
    search_band = int(CFG["search_band"])
    edge_percentile = float(CFG["edge_percentile"])
    min_width = int(CFG["min_width"])
    max_width = int(CFG["max_width"])

    frame = cv2.resize(img_bgr, (width, height), interpolation=cv2.INTER_LINEAR)
    y0 = int(roi_start * height)
    roi = frame[y0:, :]

    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    gray = cv2.GaussianBlur(gray, (5, 5), 0)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    g = clahe.apply(gray)

    sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
    edge_sobel = np.abs(sx)
    edge_sobel = edge_sobel / (np.max(edge_sobel) + 1e-6)

    canny = cv2.Canny(g, 35, 120).astype(np.float32) / 255.0
    edge = 0.78 * edge_sobel + 0.22 * canny

    thr = np.percentile(edge, edge_percentile)
    edge = np.where(edge >= thr, edge, 0.0)

    h, w = edge.shape
    mid = w // 2

    hist = np.sum(edge[int(h * 0.65):, :], axis=0)
    left_x = int(np.argmax(hist[:mid]))
    right_x = int(np.argmax(hist[mid:]) + mid)

    if right_x - left_x < min_width:
        left_x = max(10, mid - 120)
        right_x = min(w - 10, mid + 120)

    ys: List[int] = []
    lxs: List[int] = []
    rxs: List[int] = []

    for y in range(h - 1, int(h * 0.12), -row_step):
        row = edge[y]

        l0 = max(0, left_x - search_band)
        l1 = min(mid - 1, left_x + search_band)
        if l1 > l0:
            cands = np.arange(l0, l1 + 1)
            vals = row[cands]
            left_x = int(cands[np.argmax(vals)])

        r0 = max(mid, right_x - search_band)
        r1 = min(w - 1, right_x + search_band)
        if r1 > r0:
            cands = np.arange(r0, r1 + 1)
            vals = row[cands]
            right_x = int(cands[np.argmax(vals)])

        width_now = right_x - left_x
        if min_width <= width_now <= max_width:
            ys.append(y)
            lxs.append(left_x)
            rxs.append(right_x)

    # 回退：如果点太少，按每行左右最强响应补点（提升召回）
    min_points = int(CFG["min_points"])
    if len(ys) < min_points:
        ys.clear()
        lxs.clear()
        rxs.clear()
        for y in range(h - 1, int(h * 0.12), -max(1, row_step)):
            row = edge[y]
            l = int(np.argmax(row[:mid]))
            r = int(np.argmax(row[mid:]) + mid)
            if min_width <= (r - l) <= max_width:
                ys.append(y)
                lxs.append(l)
                rxs.append(r)

    if len(ys) < min_points:
        return frame, None, None

    left_pts = np.stack([np.array(lxs, dtype=np.int32), np.array(ys, dtype=np.int32) + y0], axis=1)
    right_pts = np.stack([np.array(rxs, dtype=np.int32), np.array(ys, dtype=np.int32) + y0], axis=1)
    return frame, left_pts, right_pts


def draw_points(img: np.ndarray, left_pts: Optional[np.ndarray], right_pts: Optional[np.ndarray]) -> np.ndarray:
    vis = img.copy()
    point_step = max(1, int(CFG["point_step"]))
    point_radius = int(CFG["point_radius"])
    color = tuple(CFG["point_color_bgr"])

    if left_pts is not None:
        for p in left_pts[::point_step]:
            cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, color, -1)
    if right_pts is not None:
        for p in right_pts[::point_step]:
            cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, color, -1)
    return vis


def save_points_txt(path: str, left_pts: Optional[np.ndarray], right_pts: Optional[np.ndarray]) -> None:
    if left_pts is None and right_pts is None:
        with open(path, "w", encoding="utf-8") as f:
            f.write("x y\n")
        return

    if left_pts is not None and right_pts is not None:
        pts = np.vstack([left_pts, right_pts])
    elif left_pts is not None:
        pts = left_pts
    else:
        pts = right_pts

    np.savetxt(path, pts.astype(np.int32), fmt="%d", header="x y", comments="")


def main() -> None:
    input_glob = str(CFG["input_glob"])
    out_dir = str(CFG["out_dir"])
    points_dir = str(CFG["points_dir"])

    paths = sorted(glob.glob(input_glob))
    if not paths:
        raise FileNotFoundError(input_glob)

    os.makedirs(out_dir, exist_ok=True)
    os.makedirs(points_dir, exist_ok=True)

    t0 = time.perf_counter()
    proc_times: List[float] = []
    ok = 0

    for p in paths:
        loop_start = time.perf_counter()
        img = cv2.imread(p)
        if img is None:
            continue

        t1 = time.perf_counter()
        frame, left_pts, right_pts = detect_boundary_points_fast(img)
        vis = draw_points(frame, left_pts, right_pts)
        t2 = time.perf_counter()

        name = os.path.basename(p)
        cv2.imwrite(os.path.join(out_dir, name), vis)
        save_points_txt(os.path.join(points_dir, os.path.splitext(name)[0] + ".txt"), left_pts, right_pts)

        proc_times.append(t2 - t1)
        if left_pts is not None or right_pts is not None:
            ok += 1

        # 目标FPS节流（让运行速度接近需求）
        target_fps = float(CFG.get("target_fps", 0) or 0)
        if target_fps > 0:
            target_dt = 1.0 / target_fps
            spent = time.perf_counter() - loop_start
            if spent < target_dt:
                time.sleep(target_dt - spent)

    total_t = time.perf_counter() - t0
    avg = float(np.mean(proc_times)) if proc_times else 0.0
    print(f"[FAST] total={len(paths)}, detected={ok}, detect_rate={ok/len(paths):.3f}")
    print(f"[FAST] out_dir={out_dir}")
    print(f"[FAST] points_dir={points_dir}")
    print(f"[FAST] total_time={total_t:.3f}s, avg_process={avg*1000:.2f}ms, fps~={1.0/max(avg,1e-9):.2f}")


if __name__ == "__main__":
    main()
