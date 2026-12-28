from __future__ import annotations

"""
功能说明（传统CV道路/背景分界点检测）：
1) 读取图片并缩放到统一分辨率。
2) 截取下半部分 ROI（减少天空/远景干扰）。
3) 灰度增强（Gray + Gaussian + CLAHE）。
4) 灰度边缘融合（Sobel + Canny）并用 DP 路径跟踪分界点。
5) 颜色种子道路掩膜（LAB）作为回退分支（灰度失败时补救）。
6) 输出为离散边界点（默认统一红色），不画线。
7) 保存两类结果：boundary 可视化图片 + 边界点坐标 txt。
8) 可过滤“竖直连续点段”伪检，抑制贴边直立噪声。

如何调参：
- 优先改下面“===== 可修改参数区 =====”里的值。
- 这些值会在加载 config.yaml 后覆盖同名配置（便于集中修改）。
"""

import argparse
import glob
import os
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


# ===================== 可修改参数区=====================
# 说明：None 表示“不覆盖 config.yaml 中对应值”。
USER_TUNING: Dict = {
    "input": {
        # 处理分辨率（越大越精细，越慢）
        "resize_width": None,
        "resize_height": None,
    },
    "roi": {
        # ROI 起始比例，0.55 表示只看下方 45%
        "y_start_ratio": None,
    },
    "boundary": {
        # 运行模式："gray_dp"（推荐，灰度优先）
        "mode": "gray_dp",

        # 灰度边缘
        "canny_low": None,
        "canny_high": None,

        # DP 路径跟踪（灰度主分支）
        "dp_edge_weight": None,     # Sobel权重
        "dp_canny_weight": None,    # Canny权重
        "dp_max_shift": None,       # 相邻行最大横向位移
        "dp_smooth_penalty": None,  # 路径平滑惩罚

        # 几何约束
        "top_ratio": None,
        "min_lane_width_px": None,
        "max_lane_width_px": None,
        "side_margin_px": None,

        # 掩膜回退分支（LAB）
        "road_dist_thr": None,
        "prior_half_width_top": None,
        "prior_half_width_bottom": None,

        # 结果有效性
        "min_valid_rows": None,
        "min_confidence": None,

        # 拟合仅用于数值，不用于画线
        "fit_order": None,
        "use_temporal": None,
        "smooth_history": None,
    },
    "output": {
        # 输出目录
        "debug_dir": None,
        "points_dir": None,

        # 只画点
        "points_only": True,
        "point_radius": None,
        "point_step": None,

        # 点颜色（BGR）
        "boundary_unified": True,
        "boundary_color_bgr": None,

        # 过滤竖直连续点
        "remove_vertical_runs": None,
        "vertical_dx_thresh": None,
        "vertical_min_run": None,

    },
}


def _merge_user_tuning(base: Dict, patch: Dict) -> Dict:
    for k, v in patch.items():
        if v is None:
            continue
        if isinstance(v, dict):
            if k not in base or not isinstance(base[k], dict):
                base[k] = {}
            _merge_user_tuning(base[k], v)
        else:
            base[k] = v
    return base


@dataclass
class BoundaryResult:
    success: bool
    confidence: float
    left_fit: Optional[np.ndarray]
    right_fit: Optional[np.ndarray]
    left_points: Optional[np.ndarray]
    right_points: Optional[np.ndarray]
    boundary_points_img: Optional[np.ndarray]
    debug_image: np.ndarray


class RoadBoundaryTracker:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.left_hist: List[np.ndarray] = []
        self.right_hist: List[np.ndarray] = []

    def _g(self, *keys, default=None):
        cur = self.cfg
        for k in keys:
            if not isinstance(cur, dict) or k not in cur:
                return default
            cur = cur[k]
        return cur

    def _resize(self, img: np.ndarray) -> np.ndarray:
        w = int(self.cfg["input"]["resize_width"])
        h = int(self.cfg["input"]["resize_height"])
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    def _roi(self, img: np.ndarray) -> Tuple[np.ndarray, int]:
        y0 = int(float(self.cfg["roi"]["y_start_ratio"]) * img.shape[0])
        return img[y0:, :], y0

    def _ipm_roi(self, roi_bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray, bool]:
        # 精简版：关闭未启用的IPM逻辑，保持接口不变
        return roi_bgr, np.eye(3, dtype=np.float32), False

    def _trace_boundaries_gray_dp(self, roi_bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """仅基于灰度的分界线点跟踪（DP最优路径，适合曲线边界）。"""
        gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        clahe = cv2.createCLAHE(clipLimit=float(self._g("threshold", "clahe_clip_limit", default=2.0)), tileGridSize=(8, 8))
        g = clahe.apply(gray)

        sx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3)
        sy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3)
        grad = 0.8 * np.abs(sx) + 0.2 * np.abs(sy)
        grad = grad / (np.max(grad) + 1e-6)

        canny_low = int(self._g("boundary", "canny_low", default=35))
        canny_high = int(self._g("boundary", "canny_high", default=120))
        canny = cv2.Canny(g, canny_low, canny_high).astype(np.float32) / 255.0

        ew = float(self._g("boundary", "dp_edge_weight", default=0.75))
        cw = float(self._g("boundary", "dp_canny_weight", default=0.25))
        score_map = ew * grad + cw * canny

        h, w = score_map.shape
        y_top = int(h * float(self._g("boundary", "top_ratio", default=0.12)))
        ys = np.arange(h - 1, y_top - 1, -1, dtype=np.int32)
        if len(ys) < int(self._g("boundary", "min_valid_rows", default=45)):
            return None, None, 0.0

        mid = w // 2
        side_margin = int(self._g("boundary", "side_margin_px", default=12))
        min_width = int(self._g("boundary", "min_lane_width_px", default=70))
        max_width = int(self._g("boundary", "max_lane_width_px", default=320))

        max_shift = int(self._g("boundary", "dp_max_shift", default=10))
        smooth_pen = float(self._g("boundary", "dp_smooth_penalty", default=0.12))

        def solve_path(xl: int, xr: int, init_x: int) -> Tuple[np.ndarray, float]:
            cols = np.arange(xl, xr + 1, dtype=np.int32)
            nrows = len(ys)
            ncols = len(cols)
            data = score_map[ys][:, cols]  # nrows x ncols

            dp = np.full((nrows, ncols), -1e9, dtype=np.float32)
            pre = np.full((nrows, ncols), -1, dtype=np.int32)

            init_idx = int(np.argmin(np.abs(cols - init_x)))
            dp[0] = data[0] - 0.01 * np.abs(np.arange(ncols) - init_idx)

            for r in range(1, nrows):
                prev = dp[r - 1]
                for c in range(ncols):
                    l = max(0, c - max_shift)
                    rr = min(ncols - 1, c + max_shift)
                    cand_idx = np.arange(l, rr + 1, dtype=np.int32)
                    trans = prev[cand_idx] - smooth_pen * np.abs(cand_idx - c)
                    j = int(np.argmax(trans))
                    best_prev = int(cand_idx[j])
                    dp[r, c] = data[r, c] + trans[j]
                    pre[r, c] = best_prev

            end = int(np.argmax(dp[-1]))
            path = np.zeros(nrows, dtype=np.int32)
            path[-1] = end
            for r in range(nrows - 1, 0, -1):
                path[r - 1] = pre[r, path[r]]

            x_path = cols[path]
            conf = float(np.mean(data[np.arange(nrows), path]))
            return x_path.astype(np.float32), conf

        # 底部初始化点（直方图）
        hist = np.sum(score_map[int(h * 0.7) :, :], axis=0)
        left_init = int(np.argmax(hist[:mid]))
        right_init = int(np.argmax(hist[mid:]) + mid)
        left_init = int(np.clip(left_init, side_margin, mid - 1))
        right_init = int(np.clip(right_init, mid, w - 1 - side_margin))

        left_x, conf_l = solve_path(side_margin, mid - 1 - side_margin, left_init)
        right_x, conf_r = solve_path(mid + side_margin, w - 1 - side_margin, right_init)

        width = right_x - left_x
        valid = (width >= min_width) & (width <= max_width)
        if np.sum(valid) < int(self._g("boundary", "min_valid_rows", default=45)):
            return None, None, 0.0

        left_pts = np.stack([left_x[valid], ys[valid].astype(np.float32)], axis=1)
        right_pts = np.stack([right_x[valid], ys[valid].astype(np.float32)], axis=1)

        conf = float(np.clip(0.45 + 0.35 * ((conf_l + conf_r) * 0.5) + 0.2 * (np.mean(valid)), 0.0, 1.0))
        return left_pts, right_pts, conf

    def _road_mask_seed(self, roi_bgr: np.ndarray) -> np.ndarray:
        """基于底部中心种子建立道路颜色模型（LAB），得到道路区域掩膜。"""
        lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        h, w = lab.shape[:2]
        cx = w // 2

        pw = int(max(20, 0.10 * w))
        ph = int(max(12, 0.12 * h))
        x0 = max(0, cx - pw // 2)
        x1 = min(w, cx + pw // 2)
        y1 = h - 2
        y0 = max(0, y1 - ph)

        seed = lab[y0:y1, x0:x1].reshape(-1, 3)
        mu = np.mean(seed, axis=0)
        sigma = np.std(seed, axis=0) + 1e-6

        z = (lab - mu) / sigma
        dist = np.sqrt(np.sum(z * z, axis=2))
        thr = float(self._g("boundary", "road_dist_thr", default=4))
        road = (dist < thr).astype(np.uint8) * 255

        road = cv2.medianBlur(road, 5)
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
        road = cv2.morphologyEx(road, cv2.MORPH_CLOSE, k)
        road = cv2.morphologyEx(road, cv2.MORPH_OPEN, k)

        # 几何先验：限制在道路扇形区域内，抑制贴边误检
        center = float(cx)
        top_half = float(self._g("boundary", "prior_half_width_top", default=90))
        bottom_half = float(self._g("boundary", "prior_half_width_bottom", default=260))
        prior = np.zeros_like(road)
        for yy in range(h):
            t = yy / max(h - 1, 1)
            half = int(top_half * (1.0 - t) + bottom_half * t)
            xl = max(0, int(center - half))
            xr = min(w - 1, int(center + half))
            prior[yy, xl : xr + 1] = 255
        road = cv2.bitwise_and(road, prior)

        # 仅保留与底部中心连通的区域
        num, labels, stats, _ = cv2.connectedComponentsWithStats(road, 8)
        if num <= 1:
            return road
        seed_label = labels[min(h - 2, h - 1), cx]
        keep = 0
        if seed_label != 0:
            keep = int(seed_label)
        else:
            # 回退：选择接触底边且面积最大的连通域
            best = 0
            best_area = 0
            for i in range(1, num):
                x, y, ww, hh, area = stats[i]
                if y + hh >= h - 1 and area > best_area:
                    best = i
                    best_area = area
            keep = best
        return (labels == keep).astype(np.uint8) * 255

    def _smooth_fit(self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray]) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if not bool(self._g("boundary", "use_temporal", default=False)):
            return left_fit, right_fit
        hist_len = int(self._g("boundary", "smooth_history", default=5))
        if left_fit is not None:
            self.left_hist.append(left_fit)
            self.left_hist = self.left_hist[-hist_len:]
        if right_fit is not None:
            self.right_hist.append(right_fit)
            self.right_hist = self.right_hist[-hist_len:]

        if self.left_hist:
            left_fit = np.mean(np.array(self.left_hist), axis=0)
        if self.right_hist:
            right_fit = np.mean(np.array(self.right_hist), axis=0)
        return left_fit, right_fit

    @staticmethod
    def _normalize_side_points(
        left_points: Optional[np.ndarray], right_points: Optional[np.ndarray]
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if left_points is None or right_points is None:
            return left_points, right_points
        if len(left_points) == 0 or len(right_points) == 0:
            return left_points, right_points

        n = min(len(left_points), len(right_points))
        lp = left_points[:n].copy()
        rp = right_points[:n].copy()

        swap = lp[:, 0] > rp[:, 0]
        if np.any(swap):
            tmp = lp[swap, 0].copy()
            lp[swap, 0] = rp[swap, 0]
            rp[swap, 0] = tmp

        return lp, rp

    def _remove_vertical_runs(self, pts: Optional[np.ndarray]) -> Optional[np.ndarray]:
        if pts is None or len(pts) < 3:
            return pts
        if not bool(self._g("output", "remove_vertical_runs", default=False)):
            return pts

        dx_thr = float(self._g("output", "vertical_dx_thresh", default=1.0))
        min_run = int(self._g("output", "vertical_min_run", default=10))

        p = pts.copy()
        x = p[:, 0, 0].astype(np.float32)

        keep = np.ones(len(x), dtype=bool)
        run_start = 0
        for i in range(1, len(x)):
            if abs(x[i] - x[i - 1]) <= dx_thr:
                continue
            run_len = i - run_start
            if run_len >= min_run:
                keep[run_start:i] = False
            run_start = i

        run_len = len(x) - run_start
        if run_len >= min_run:
            keep[run_start:len(x)] = False

        if np.sum(keep) < 5:
            return pts
        return p[keep]

    def _map_points_to_image(
        self,
        pts_roi: Optional[np.ndarray],
        y0: int,
        m_inv: np.ndarray,
        ipm_used: bool,
        frame_shape: Tuple[int, int, int],
    ) -> Optional[np.ndarray]:
        if pts_roi is None:
            return None
        p = pts_roi.reshape(-1, 1, 2).astype(np.float32)
        if ipm_used:
            p = cv2.perspectiveTransform(p, m_inv)
        p = p.copy()
        p[:, 0, 1] = np.clip(p[:, 0, 1] + y0, 0, frame_shape[0] - 1)
        p[:, 0, 0] = np.clip(p[:, 0, 0], 0, frame_shape[1] - 1)
        return p.astype(np.int32)

    def _extract_boundary_points_from_mask(self, road_mask: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """直接从道路掩膜按行取左右边界点，保留真实弯道形状。"""
        h, w = road_mask.shape
        y_top = int(h * float(self._g("boundary", "top_ratio", default=0.12)))
        min_width = int(self._g("boundary", "min_lane_width_px", default=70))
        max_width = int(self._g("boundary", "max_lane_width_px", default=int(0.92 * w)))
        side_margin = int(self._g("boundary", "side_margin_px", default=18))
        center = w // 2

        def _runs(xs: np.ndarray) -> List[Tuple[int, int]]:
            if len(xs) == 0:
                return []
            runs: List[Tuple[int, int]] = []
            s = int(xs[0])
            p = int(xs[0])
            for v in xs[1:]:
                vv = int(v)
                if vv == p + 1:
                    p = vv
                else:
                    runs.append((s, p))
                    s = vv
                    p = vv
            runs.append((s, p))
            return runs

        ys: List[int] = []
        lx: List[int] = []
        rx: List[int] = []
        cx_prev = center

        for y in range(h - 1, y_top, -1):
            xs = np.where(road_mask[y] > 0)[0]
            if len(xs) < min_width:
                continue

            candidates = []
            for l, r in _runs(xs):
                width = r - l
                if width < min_width or width > max_width:
                    continue
                if l <= side_margin or r >= w - 1 - side_margin:
                    continue
                c = 0.5 * (l + r)
                score = abs(c - cx_prev) + 0.015 * abs(width - (max(min_width + 40, 140)))
                candidates.append((score, l, r, c))

            if not candidates:
                continue

            candidates.sort(key=lambda t: t[0])
            _, left, right, ccur = candidates[0]
            ys.append(y)
            lx.append(left)
            rx.append(right)
            cx_prev = int(0.7 * cx_prev + 0.3 * ccur)

        if len(ys) < int(self._g("boundary", "min_valid_rows", default=45)):
            return None, None, 0.0

        # 轻度中值滤波降噪，但不改变弯道趋势
        lx_arr = np.array(lx, dtype=np.int32)
        rx_arr = np.array(rx, dtype=np.int32)
        if len(lx_arr) >= 7:
            k = 5
            pad = k // 2
            lx_pad = np.pad(lx_arr, (pad, pad), mode="edge")
            rx_pad = np.pad(rx_arr, (pad, pad), mode="edge")
            lx_arr = np.array([np.median(lx_pad[i : i + k]) for i in range(len(lx_arr))], dtype=np.int32)
            rx_arr = np.array([np.median(rx_pad[i : i + k]) for i in range(len(rx_arr))], dtype=np.int32)

        y_arr = np.array(ys, dtype=np.int32)
        left_pts = np.stack([lx_arr, y_arr], axis=1).astype(np.float32)
        right_pts = np.stack([rx_arr, y_arr], axis=1).astype(np.float32)

        coverage = len(ys) / max(1, h - y_top)
        confidence = float(np.clip(0.25 + 0.75 * coverage, 0.0, 1.0))
        return left_pts, right_pts, confidence

    def _trace_boundary_points_from_mask_edges(self, road_mask: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """在道路掩膜边界上逐行找点，并将点连成曲线。"""
        h, w = road_mask.shape
        y_top = int(h * float(self._g("boundary", "top_ratio", default=0.12)))
        min_rows = int(self._g("boundary", "min_valid_rows", default=45))

        # 取掩膜边界
        k = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        edge = cv2.morphologyEx(road_mask, cv2.MORPH_GRADIENT, k)

        center = w // 2
        left_prev = int(center - max(35, self._g("boundary", "min_lane_width_px", default=70) // 2))
        right_prev = int(center + max(35, self._g("boundary", "min_lane_width_px", default=70) // 2))
        band = int(self._g("boundary", "search_band_px", default=70))

        ys: List[int] = []
        lx: List[int] = []
        rx: List[int] = []

        for y in range(h - 1, y_top, -1):
            xs = np.where(edge[y] > 0)[0]
            if len(xs) < 2:
                continue

            left_cand = xs[xs < center]
            right_cand = xs[xs > center]
            if len(left_cand) == 0 or len(right_cand) == 0:
                continue

            left_cand = left_cand[np.abs(left_cand - left_prev) <= band]
            right_cand = right_cand[np.abs(right_cand - right_prev) <= band]
            if len(left_cand) == 0 or len(right_cand) == 0:
                continue

            l = int(left_cand[np.argmin(np.abs(left_cand - left_prev))])
            r = int(right_cand[np.argmin(np.abs(right_cand - right_prev))])

            if r - l < int(self._g("boundary", "min_lane_width_px", default=70)):
                continue

            ys.append(y)
            lx.append(l)
            rx.append(r)
            left_prev = int(0.7 * left_prev + 0.3 * l)
            right_prev = int(0.7 * right_prev + 0.3 * r)

        if len(ys) < min_rows:
            return None, None, 0.0

        y_arr = np.array(ys, dtype=np.int32)
        lx_arr = np.array(lx, dtype=np.float32)
        rx_arr = np.array(rx, dtype=np.float32)

        # 轻平滑，保留曲线趋势
        if len(lx_arr) >= 9:
            kernel = np.array([1, 2, 3, 2, 1], dtype=np.float32)
            kernel /= kernel.sum()
            lx_arr = np.convolve(np.pad(lx_arr, (2, 2), mode="edge"), kernel, mode="valid")
            rx_arr = np.convolve(np.pad(rx_arr, (2, 2), mode="edge"), kernel, mode="valid")

        left_pts = np.stack([lx_arr, y_arr], axis=1).astype(np.float32)
        right_pts = np.stack([rx_arr, y_arr], axis=1).astype(np.float32)

        coverage = len(ys) / max(1, h - y_top)
        confidence = float(np.clip(0.30 + 0.70 * coverage, 0.0, 1.0))
        return left_pts, right_pts, confidence

    def _draw(
        self,
        frame: np.ndarray,
        left_points_img: Optional[np.ndarray],
        right_points_img: Optional[np.ndarray],
    ) -> np.ndarray:
        vis = frame.copy()
        if left_points_img is None and right_points_img is None:
            return vis

        left_pts = left_points_img
        right_pts = right_points_img

        points_only = bool(self._g("output", "points_only", default=False))
        point_radius = int(self._g("output", "point_radius", default=2))
        point_step = max(1, int(self._g("output", "point_step", default=1)))
        unified = bool(self._g("output", "boundary_unified", default=True))
        bgr = self._g("output", "boundary_color_bgr", default=[0, 255, 0])
        uni_color = (int(bgr[0]), int(bgr[1]), int(bgr[2]))

        if points_only:
            if unified:
                if left_pts is not None:
                    for p in left_pts[::point_step, 0, :]:
                        cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, uni_color, -1)
                if right_pts is not None:
                    for p in right_pts[::point_step, 0, :]:
                        cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, uni_color, -1)
            else:
                if left_pts is not None:
                    for p in left_pts[::point_step, 0, :]:
                        cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, (0, 0, 255), -1)
                if right_pts is not None:
                    for p in right_pts[::point_step, 0, :]:
                        cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, (0, 255, 255), -1)
        else:
            # 禁用直线/连线逻辑：非 points_only 模式也只画点
            draw_step = max(1, point_step)
            if left_pts is not None:
                for p in left_pts[::draw_step, 0, :]:
                    cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, (0, 0, 255), -1)
            if right_pts is not None:
                for p in right_pts[::draw_step, 0, :]:
                    cv2.circle(vis, (int(p[0]), int(p[1])), point_radius, (0, 255, 255), -1)

        # 去掉中心线/箭头逻辑，避免任何直线视觉

        return vis

    def process(self, img_bgr: np.ndarray) -> BoundaryResult:
        frame = self._resize(img_bgr)
        roi, y0 = self._roi(frame)
        proc_roi, m_inv, ipm_used = self._ipm_roi(roi)
        road = self._road_mask_seed(proc_roi)

        # 主分支：灰度DP曲线分界点（你要求的灰度优先）
        mode = str(self._g("boundary", "mode", default="gray_dp")).lower()
        dp_left_pts, dp_right_pts, dp_conf = self._trace_boundaries_gray_dp(proc_roi)

        # 掩膜分支（作为回退）
        mask_left_pts, mask_right_pts, mask_conf = self._trace_boundary_points_from_mask_edges(road)
        if mask_left_pts is None or mask_right_pts is None:
            mask_left_pts, mask_right_pts, mask_conf = self._extract_boundary_points_from_mask(road)

        # 精简融合：灰度DP优先，失败再用掩膜边界点
        if mode == "gray_dp" and dp_left_pts is not None and dp_right_pts is not None and dp_conf >= float(self._g("boundary", "min_confidence", default=0.35)):
            left_pts, right_pts, conf = dp_left_pts, dp_right_pts, dp_conf
            left_pts, right_pts = self._normalize_side_points(left_pts, right_pts)
            fit_order = int(self._g("boundary", "fit_order", default=3))
            left_fit = np.polyfit(left_pts[:, 1], left_pts[:, 0], fit_order)
            right_fit = np.polyfit(right_pts[:, 1], right_pts[:, 0], fit_order)
        elif mask_left_pts is not None and mask_right_pts is not None and mask_conf >= float(self._g("boundary", "min_confidence", default=0.35)):
            left_pts, right_pts, conf = mask_left_pts, mask_right_pts, mask_conf
            left_pts, right_pts = self._normalize_side_points(left_pts, right_pts)
            fit_order = int(self._g("boundary", "fit_order", default=3))
            left_fit = np.polyfit(left_pts[:, 1], left_pts[:, 0], fit_order)
            right_fit = np.polyfit(right_pts[:, 1], right_pts[:, 0], fit_order)
        else:
            left_fit = None
            right_fit = None
            left_pts = None
            right_pts = None
            conf = 0.0

        left_fit, right_fit = self._smooth_fit(left_fit, right_fit)

        left_points_img = self._map_points_to_image(left_pts, y0, m_inv, ipm_used, frame.shape)
        right_points_img = self._map_points_to_image(right_pts, y0, m_inv, ipm_used, frame.shape)
        left_points_img = self._remove_vertical_runs(left_points_img)
        right_points_img = self._remove_vertical_runs(right_points_img)

        vis = self._draw(frame, left_points_img, right_points_img)
        enough_points = ((left_points_img is not None and len(left_points_img) >= 25) or (right_points_img is not None and len(right_points_img) >= 25))
        success = enough_points and conf >= float(self._g("boundary", "min_confidence", default=0.35))

        if left_points_img is not None and right_points_img is not None:
            boundary_points_img = np.vstack([left_points_img[:, 0, :], right_points_img[:, 0, :]]).astype(np.int32)
        elif left_points_img is not None:
            boundary_points_img = left_points_img[:, 0, :].astype(np.int32)
        elif right_points_img is not None:
            boundary_points_img = right_points_img[:, 0, :].astype(np.int32)
        else:
            boundary_points_img = None

        return BoundaryResult(
            success=success,
            confidence=conf,
            left_fit=left_fit,
            right_fit=right_fit,
            left_points=left_points_img,
            right_points=right_points_img,
            boundary_points_img=boundary_points_img,
            debug_image=vis,
        )


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    return _merge_user_tuning(cfg, USER_TUNING)


def run_dataset(cfg: Dict) -> None:
    tracker = RoadBoundaryTracker(cfg)
    paths = sorted(glob.glob(cfg["input"]["dataset_glob"]))
    if not paths:
        raise FileNotFoundError(f"未找到图像: {cfg['input']['dataset_glob']}")

    out_dir = cfg["output"]["debug_dir"]
    os.makedirs(out_dir, exist_ok=True)
    points_dir = cfg["output"].get("points_dir", "output/boundary_points")
    os.makedirs(points_dir, exist_ok=True)

    success = 0
    confs: List[float] = []
    process_times: List[float] = []
    save_times: List[float] = []
    t_total_start = time.perf_counter()

    for p in paths:
        t0 = time.perf_counter()
        img = cv2.imread(p)
        if img is None:
            continue

        t1 = time.perf_counter()
        res = tracker.process(img)
        t2 = time.perf_counter()
        confs.append(res.confidence)
        if res.success:
            success += 1

        name = os.path.basename(p)
        if bool(cfg["output"].get("draw_text", False)):
            cv2.putText(res.debug_image, f"conf={res.confidence:.2f}", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imwrite(os.path.join(out_dir, name), res.debug_image)

        # 保存边界点坐标 txt（每行: x y）
        txt_name = os.path.splitext(name)[0] + ".txt"
        txt_path = os.path.join(points_dir, txt_name)
        if res.boundary_points_img is not None and len(res.boundary_points_img) > 0:
            np.savetxt(txt_path, res.boundary_points_img, fmt="%d", header="x y", comments="")
        else:
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write("x y\n")

        t3 = time.perf_counter()
        process_times.append(t2 - t1)
        save_times.append(t3 - t2)

    t_total = time.perf_counter() - t_total_start

    total = len(paths)
    print(f"[BOUNDARY] total={total}, success={success}, success_rate={success/total:.3f}, avg_conf={float(np.mean(confs)):.3f}")
    print(f"[BOUNDARY] outputs: {out_dir}")
    print(f"[BOUNDARY] points txt: {points_dir}")

    if process_times:
        avg_proc = float(np.mean(process_times))
        avg_save = float(np.mean(save_times)) if save_times else 0.0
        avg_all = t_total / max(1, len(process_times))
        fps = 1.0 / avg_all if avg_all > 1e-9 else 0.0
        print(f"[TIMER] images={len(process_times)}, total_time={t_total:.3f}s")
        print(f"[TIMER] avg_process_per_image={avg_proc*1000:.2f}ms")
        print(f"[TIMER] avg_save_per_image={avg_save*1000:.2f}ms")
        print(f"[TIMER] avg_end2end_per_image={avg_all*1000:.2f}ms, fps={fps:.2f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="传统CV：道路/背景分界线检测")
    parser.add_argument("--config", type=str, default="src/config.yaml")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    run_dataset(cfg)


if __name__ == "__main__":
    main()
