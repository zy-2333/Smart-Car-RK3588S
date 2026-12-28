from __future__ import annotations

import argparse
import glob
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml


@dataclass
class LaneResult:
    success: bool
    confidence: float
    left_fit: Optional[np.ndarray]
    right_fit: Optional[np.ndarray]
    center_fit: Optional[np.ndarray]
    lateral_error_px: float
    heading_error_rad: float
    curvature: float
    debug_image: np.ndarray


class LaneTracker:
    def __init__(self, cfg: Dict):
        self.cfg = cfg
        self.left_hist: List[np.ndarray] = []
        self.right_hist: List[np.ndarray] = []
        self.lane_half_width_hist: List[float] = []

    def _ensure_size(self, img: np.ndarray) -> np.ndarray:
        w = self.cfg["input"]["resize_width"]
        h = self.cfg["input"]["resize_height"]
        return cv2.resize(img, (w, h), interpolation=cv2.INTER_LINEAR)

    def _roi_crop(self, img: np.ndarray) -> Tuple[np.ndarray, int]:
        y0 = int(self.cfg["roi"]["y_start_ratio"] * img.shape[0])
        return img[y0:, :], y0

    def _ipm(self, img: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.cfg["ipm"]["enable"]:
            ident = np.eye(3, dtype=np.float32)
            return img, ident, ident

        src = np.array(self.cfg["ipm"]["src_points"], dtype=np.float32)
        dst = np.array(self.cfg["ipm"]["dst_points"], dtype=np.float32)
        m = cv2.getPerspectiveTransform(src, dst)
        m_inv = cv2.getPerspectiveTransform(dst, src)
        h, w = img.shape[:2]
        warped = cv2.warpPerspective(img, m, (w, h), flags=cv2.INTER_LINEAR)
        return warped, m, m_inv

    def _binary_mask(self, bgr: np.ndarray) -> np.ndarray:
        hls = cv2.cvtColor(bgr, cv2.COLOR_BGR2HLS)
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

        clahe = cv2.createCLAHE(
            clipLimit=float(self.cfg["threshold"]["clahe_clip_limit"]),
            tileGridSize=(
                int(self.cfg["threshold"]["clahe_tile_grid"]),
                int(self.cfg["threshold"]["clahe_tile_grid"]),
            ),
        )
        gray_eq = clahe.apply(gray)

        l = hls[:, :, 1]
        s = hls[:, :, 2]
        v = hsv[:, :, 2]

        l_mask = cv2.inRange(
            l,
            int(self.cfg["threshold"]["hls_l_min"]),
            int(self.cfg["threshold"]["hls_l_max"]),
        )
        s_mask = cv2.inRange(
            s,
            int(self.cfg["threshold"]["hls_s_min"]),
            int(self.cfg["threshold"]["hls_s_max"]),
        )
        v_mask = cv2.inRange(
            v,
            int(self.cfg["threshold"]["hsv_v_min"]),
            int(self.cfg["threshold"]["hsv_v_max"]),
        )

        k = int(self.cfg["threshold"]["sobel_kernel"])
        if k % 2 == 0:
            k += 1
        sobel_x = cv2.Sobel(gray_eq, cv2.CV_16S, 1, 0, ksize=k)
        sobel_x = cv2.convertScaleAbs(sobel_x)
        grad_mask = cv2.inRange(
            sobel_x,
            int(self.cfg["threshold"]["sobel_x_min"]),
            int(self.cfg["threshold"]["sobel_x_max"]),
        )

        # 自适应阈值，增强弯道/阴影下的可见边界
        adaptive = cv2.adaptiveThreshold(
            gray_eq,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            21,
            -5,
        )

        color_mask = cv2.bitwise_and(l_mask, s_mask)
        high_conf_color = cv2.bitwise_and(l_mask, v_mask)

        merged = cv2.bitwise_or(cv2.bitwise_and(color_mask, grad_mask), high_conf_color)
        merged = cv2.bitwise_or(merged, cv2.bitwise_and(adaptive, grad_mask))

        k_open = int(self.cfg["morphology"]["open_kernel"])
        k_close = int(self.cfg["morphology"]["close_kernel"])
        kernel_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_open, k_open))
        kernel_close = cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, k_close))

        merged = cv2.morphologyEx(merged, cv2.MORPH_OPEN, kernel_open)
        merged = cv2.morphologyEx(merged, cv2.MORPH_CLOSE, kernel_close)
        return merged

    def _lane_half_width(self, w: int) -> int:
        if self.lane_half_width_hist:
            return int(np.median(self.lane_half_width_hist))
        return int(0.18 * w)

    def _update_lane_width_history(self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray], h: int, w: int) -> None:
        if left_fit is None or right_fit is None:
            return
        yb = h - 1
        xl = float(left_fit[0] * yb ** 2 + left_fit[1] * yb + left_fit[2])
        xr = float(right_fit[0] * yb ** 2 + right_fit[1] * yb + right_fit[2])
        half_w = (xr - xl) / 2.0
        if 0.08 * w < half_w < 0.48 * w:
            self.lane_half_width_hist.append(float(half_w))
            self.lane_half_width_hist = self.lane_half_width_hist[-20:]

    def _recover_lane_for_draw(
        self,
        left_fit: Optional[np.ndarray],
        right_fit: Optional[np.ndarray],
        center_fit: Optional[np.ndarray],
        w: int,
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        if center_fit is None:
            return left_fit, right_fit
        if left_fit is not None and right_fit is not None:
            return left_fit, right_fit

        half_w = self._lane_half_width(w)
        if left_fit is None:
            left_fit = center_fit.copy()
            left_fit[2] -= half_w
        if right_fit is None:
            right_fit = center_fit.copy()
            right_fit[2] += half_w
        return left_fit, right_fit

    @staticmethod
    def _fit_poly(nonzeroy: np.ndarray, nonzerox: np.ndarray) -> Optional[np.ndarray]:
        if len(nonzeroy) < 30:
            return None
        return np.polyfit(nonzeroy, nonzerox, 2)

    def _search_sliding_window(self, binary: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        h, w = binary.shape
        histogram = np.sum(binary[h // 2 :, :], axis=0)
        midpoint = w // 2
        leftx_base = np.argmax(histogram[:midpoint])
        rightx_base = np.argmax(histogram[midpoint:]) + midpoint

        nwindows = int(self.cfg["search"]["nwindows"])
        margin = int(self.cfg["search"]["margin"])
        minpix = int(self.cfg["search"]["minpix"])
        window_height = h // nwindows

        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])

        leftx_current = leftx_base
        rightx_current = rightx_base
        left_lane_inds = []
        right_lane_inds = []

        for window in range(nwindows):
            win_y_low = h - (window + 1) * window_height
            win_y_high = h - window * window_height

            win_xleft_low = leftx_current - margin
            win_xleft_high = leftx_current + margin
            win_xright_low = rightx_current - margin
            win_xright_high = rightx_current + margin

            good_left_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                              (nonzerox >= win_xleft_low) & (nonzerox < win_xleft_high)).nonzero()[0]
            good_right_inds = ((nonzeroy >= win_y_low) & (nonzeroy < win_y_high) &
                               (nonzerox >= win_xright_low) & (nonzerox < win_xright_high)).nonzero()[0]

            left_lane_inds.append(good_left_inds)
            right_lane_inds.append(good_right_inds)

            if len(good_left_inds) > minpix:
                leftx_current = int(np.mean(nonzerox[good_left_inds]))
            if len(good_right_inds) > minpix:
                rightx_current = int(np.mean(nonzerox[good_right_inds]))

        left_lane_inds = np.concatenate(left_lane_inds) if len(left_lane_inds) > 0 else np.array([])
        right_lane_inds = np.concatenate(right_lane_inds) if len(right_lane_inds) > 0 else np.array([])

        left_fit = self._fit_poly(nonzeroy[left_lane_inds], nonzerox[left_lane_inds])
        right_fit = self._fit_poly(nonzeroy[right_lane_inds], nonzerox[right_lane_inds])

        lane_pixels = len(left_lane_inds) + len(right_lane_inds)
        conf = min(1.0, lane_pixels / float(self.cfg["search"]["min_lane_pixels"] * 2))
        return left_fit, right_fit, conf

    def _search_around_poly(self, binary: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        if not self.left_hist or not self.right_hist:
            return None, None, 0.0

        left_ref = np.mean(np.array(self.left_hist), axis=0)
        right_ref = np.mean(np.array(self.right_hist), axis=0)

        nonzero = binary.nonzero()
        nonzeroy = np.array(nonzero[0])
        nonzerox = np.array(nonzero[1])
        margin = int(self.cfg["search"]["search_band"])

        left_lane_inds = (
            (nonzerox > (left_ref[0] * (nonzeroy ** 2) + left_ref[1] * nonzeroy + left_ref[2] - margin))
            & (nonzerox < (left_ref[0] * (nonzeroy ** 2) + left_ref[1] * nonzeroy + left_ref[2] + margin))
        )
        right_lane_inds = (
            (nonzerox > (right_ref[0] * (nonzeroy ** 2) + right_ref[1] * nonzeroy + right_ref[2] - margin))
            & (nonzerox < (right_ref[0] * (nonzeroy ** 2) + right_ref[1] * nonzeroy + right_ref[2] + margin))
        )

        left_fit = self._fit_poly(nonzeroy[left_lane_inds], nonzerox[left_lane_inds])
        right_fit = self._fit_poly(nonzeroy[right_lane_inds], nonzerox[right_lane_inds])

        lane_pixels = int(np.sum(left_lane_inds) + np.sum(right_lane_inds))
        conf = min(1.0, lane_pixels / float(self.cfg["search"]["min_lane_pixels"] * 2))
        return left_fit, right_fit, conf

    def _edge_fallback_search(self, bgr: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], float]:
        """
        低纹理/低饱和场景下的兜底方案：
        使用灰度Sobel-x边缘 + 底部直方图种子 + 逐行跟踪，
        避免误选到图像最外侧边缘。
        """
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.GaussianBlur(gray, (5, 5), 0)
        sobel_x = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        abs_sx = np.abs(sobel_x)

        # 用分位数自适应阈值，适应光照波动
        q = float(np.percentile(abs_sx, 90))
        edge = (abs_sx > max(q, 6.0)).astype(np.uint8)

        h, w = edge.shape
        mid = w // 2

        # 1) 底部区域直方图找左右初值
        hist = np.sum(abs_sx[int(h * 0.55) :, :], axis=0)
        left_seed = int(np.argmax(hist[:mid]))
        right_seed = int(np.argmax(hist[mid:]) + mid)

        # 2) 自下向上逐行跟踪，优先选择“靠近上一行位置且梯度强”的点
        band = int(max(25, 0.08 * w))
        step = 2

        def _track_side(seed: int, x_low: int, x_high: int) -> Tuple[List[int], List[int]]:
            prev = seed
            ys_local: List[int] = []
            xs_local: List[int] = []
            for y in range(h - 1, int(h * 0.18), -step):
                row_edge = edge[y]
                row_grad = abs_sx[y]
                x0 = max(x_low, prev - band)
                x1 = min(x_high, prev + band)
                if x1 <= x0:
                    continue

                idx = np.where(row_edge[x0 : x1 + 1] > 0)[0]
                if len(idx) == 0:
                    continue

                cand = idx + x0
                score = row_grad[cand] - 0.25 * np.abs(cand - prev)
                prev = int(cand[np.argmax(score)])
                ys_local.append(y)
                xs_local.append(prev)
            return ys_local, xs_local

        left_ys, left_xs = _track_side(left_seed, 0, mid - 1)
        right_ys, right_xs = _track_side(right_seed, mid, w - 1)

        left_fit: Optional[np.ndarray] = None
        right_fit: Optional[np.ndarray] = None

        if len(left_ys) >= 45 and left_seed >= 5:
            left_fit = np.polyfit(np.array(left_ys, dtype=np.float32), np.array(left_xs, dtype=np.float32), 2)
        if len(right_ys) >= 45 and right_seed <= w - 6:
            right_fit = np.polyfit(np.array(right_ys, dtype=np.float32), np.array(right_xs, dtype=np.float32), 2)

        if left_fit is None and right_fit is None:
            return None, None, 0.0

        # 双线优先，单线次之
        if left_fit is not None and right_fit is not None:
            left_arr = np.array(left_xs, dtype=np.float32)
            right_arr = np.array(right_xs, dtype=np.float32)

            n_pair = min(len(left_arr), len(right_arr))
            if n_pair <= 0:
                return left_fit, right_fit, 0.45

            # 两侧跟踪点数量可能不同，取同长度尾部样本评估宽度一致性
            width_arr = right_arr[-n_pair:] - left_arr[-n_pair:]
            width_ok = np.mean((width_arr > 0.20 * w) & (width_arr < 0.90 * w))

            dl = np.diff(left_arr)
            dr = np.diff(right_arr)
            smooth = 1.0 / (1.0 + 0.02 * (np.std(dl) + np.std(dr)))

            conf = min(0.9, 0.30 + 0.45 * (n_pair / (h / step)) * float(width_ok) + 0.15 * float(smooth))
            return left_fit, right_fit, float(conf)

        n_single = len(left_ys) if left_fit is not None else len(right_ys)
        conf_single = min(0.72, 0.34 + 0.38 * (n_single / (h / step)))
        return left_fit, right_fit, float(conf_single)

    def _update_history(self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray]) -> None:
        max_history = int(self.cfg["search"]["max_history"])
        if left_fit is not None:
            self.left_hist.append(left_fit)
            self.left_hist = self.left_hist[-max_history:]
        if right_fit is not None:
            self.right_hist.append(right_fit)
            self.right_hist = self.right_hist[-max_history:]

    def _compose_center_fit(self, left_fit: Optional[np.ndarray], right_fit: Optional[np.ndarray], w: int) -> Optional[np.ndarray]:
        if left_fit is not None and right_fit is not None:
            return (left_fit + right_fit) / 2.0

        # 单边线可用时，使用经验车道宽像素补偿
        if bool(self.cfg.get("search", {}).get("single_line_as_center", False)):
            if left_fit is not None:
                return left_fit.copy()
            if right_fit is not None:
                return right_fit.copy()

        lane_half_width = int(0.18 * w)
        if left_fit is not None:
            c = left_fit.copy()
            c[2] += lane_half_width
            return c
        if right_fit is not None:
            c = right_fit.copy()
            c[2] -= lane_half_width
            return c
        return None

    def _compute_errors(self, center_fit: Optional[np.ndarray], shape: Tuple[int, int]) -> Tuple[float, float, float]:
        h, w = shape
        if center_fit is None:
            return 0.0, 0.0, 0.0

        y_ref = int(self.cfg["control"]["y_ref_ratio"] * h)
        x_ref = center_fit[0] * y_ref ** 2 + center_fit[1] * y_ref + center_fit[2]
        x_center = w / 2.0

        lateral_error_px = float(x_ref - x_center)

        dx_dy = 2 * center_fit[0] * y_ref + center_fit[1]
        heading_error_rad = float(np.arctan(dx_dy))

        # 曲率（像素域）
        curvature = float((1 + dx_dy ** 2) ** 1.5 / max(2 * abs(center_fit[0]), 1e-6))
        return lateral_error_px, heading_error_rad, curvature

    def _draw_debug(
        self,
        src_bgr: np.ndarray,
        binary: np.ndarray,
        left_fit: Optional[np.ndarray],
        right_fit: Optional[np.ndarray],
        center_fit: Optional[np.ndarray],
        y_offset: int,
        m_inv: np.ndarray,
    ) -> np.ndarray:
        h, w = binary.shape
        route_only = bool(self.cfg.get("output", {}).get("route_only", False))
        route_binary = bool(self.cfg.get("output", {}).get("route_binary", False))

        if route_only and route_binary:
            overlay_mask = np.zeros((h, w), dtype=np.uint8)

            if center_fit is not None:
                ploty = np.linspace(0, h - 1, h).astype(np.int32)
                fitx = (center_fit[0] * ploty ** 2 + center_fit[1] * ploty + center_fit[2]).astype(np.int32)
                pts = np.stack([fitx, ploty], axis=1)
                pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
                cv2.polylines(overlay_mask, [pts.reshape(-1, 1, 2)], False, 255, 3)

            roi_h = src_bgr.shape[0] - y_offset
            roi_w = src_bgr.shape[1]
            back_mask = cv2.warpPerspective(overlay_mask, m_inv, (roi_w, roi_h), flags=cv2.INTER_LINEAR)

            canvas = np.zeros((src_bgr.shape[0], src_bgr.shape[1]), dtype=np.uint8)
            canvas[y_offset:, :] = back_mask
            return canvas

        overlay = np.zeros((h, w, 3), dtype=np.uint8)

        def _draw_fit(poly: Optional[np.ndarray], color: Tuple[int, int, int], thickness: int) -> None:
            if poly is None:
                return
            ploty = np.linspace(0, h - 1, h).astype(np.int32)
            fitx = (poly[0] * ploty ** 2 + poly[1] * ploty + poly[2]).astype(np.int32)
            pts = np.stack([fitx, ploty], axis=1)
            pts[:, 0] = np.clip(pts[:, 0], 0, w - 1)
            cv2.polylines(overlay, [pts.reshape(-1, 1, 2)], False, color, thickness)

        if not route_only:
            # 左车道：红色（BGR）
            _draw_fit(left_fit, (0, 0, 255), 2)
            # 右车道：黄色（BGR）
            _draw_fit(right_fit, (0, 255, 255), 2)

        # 规划路线：红色（BGR）
        _draw_fit(center_fit, (0, 0, 255), 3)

        # 逆透视回ROI
        roi_h = src_bgr.shape[0] - y_offset
        roi_w = src_bgr.shape[1]
        back = cv2.warpPerspective(overlay, m_inv, (roi_w, roi_h), flags=cv2.INTER_LINEAR)

        canvas = np.zeros_like(src_bgr) if route_only else src_bgr.copy()
        roi = canvas[y_offset:, :]
        cv2.addWeighted(roi, 1.0, back, 0.7, 0.0, roi)

        # 在规划路线绘制方向箭头（红色）
        if center_fit is not None:
            y_tail = int(h * 0.88)
            y_head = int(h * 0.72)
            x_tail = int(center_fit[0] * y_tail ** 2 + center_fit[1] * y_tail + center_fit[2])
            x_head = int(center_fit[0] * y_head ** 2 + center_fit[1] * y_head + center_fit[2])
            x_tail = int(np.clip(x_tail, 0, roi_w - 1))
            x_head = int(np.clip(x_head, 0, roi_w - 1))

            if np.allclose(m_inv, np.eye(3), atol=1e-6):
                p1 = (x_tail, y_tail + y_offset)
                p2 = (x_head, y_head + y_offset)
            else:
                pts = np.array([[[x_tail, y_tail]], [[x_head, y_head]]], dtype=np.float32)
                pts_back = cv2.perspectiveTransform(pts, m_inv)
                p1 = (int(np.clip(pts_back[0, 0, 0], 0, roi_w - 1)), int(np.clip(pts_back[0, 0, 1] + y_offset, 0, src_bgr.shape[0] - 1)))
                p2 = (int(np.clip(pts_back[1, 0, 0], 0, roi_w - 1)), int(np.clip(pts_back[1, 0, 1] + y_offset, 0, src_bgr.shape[0] - 1)))
            cv2.arrowedLine(canvas, p1, p2, (0, 0, 255), 3, tipLength=0.25)

        return canvas

    def process(self, frame_bgr: np.ndarray) -> LaneResult:
        frame = self._ensure_size(frame_bgr)
        roi, y_offset = self._roi_crop(frame)
        bird, _, m_inv = self._ipm(roi)
        draw_binary = bird
        draw_m_inv = m_inv

        binary = self._binary_mask(bird)

        # 优先历史引导搜索
        left_fit, right_fit, conf1 = self._search_around_poly(binary)

        # 低置信则回退滑窗全局搜索
        if conf1 < 0.35:
            sw_left, sw_right, conf2 = self._search_sliding_window(binary)
            if conf2 >= conf1:
                left_fit, right_fit = sw_left, sw_right
                confidence = conf2
            else:
                confidence = conf1
        else:
            confidence = conf1

        # 仍低置信时，启用边缘兜底（保证能稳定出线）
        if confidence < 0.2 or (left_fit is None and right_fit is None):
            fb_left, fb_right, conf_fb = self._edge_fallback_search(roi)
            if conf_fb > confidence:
                left_fit, right_fit = fb_left, fb_right
                confidence = conf_fb
                draw_binary = roi
                draw_m_inv = np.eye(3, dtype=np.float32)

        self._update_history(left_fit, right_fit)

        center_fit = self._compose_center_fit(left_fit, right_fit, draw_binary.shape[1])
        self._update_lane_width_history(left_fit, right_fit, draw_binary.shape[0], draw_binary.shape[1])
        vis_left_fit, vis_right_fit = self._recover_lane_for_draw(left_fit, right_fit, center_fit, draw_binary.shape[1])
        lateral_error_px, heading_error_rad, curvature = self._compute_errors(center_fit, draw_binary.shape[:2])

        debug = self._draw_debug(
            frame,
            draw_binary if draw_binary.ndim == 2 else cv2.cvtColor(draw_binary, cv2.COLOR_BGR2GRAY),
            vis_left_fit,
            vis_right_fit,
            center_fit,
            y_offset,
            draw_m_inv,
        )

        success = center_fit is not None and confidence > 0.2
        return LaneResult(
            success=success,
            confidence=float(confidence),
            left_fit=left_fit,
            right_fit=right_fit,
            center_fit=center_fit,
            lateral_error_px=lateral_error_px,
            heading_error_rad=heading_error_rad,
            curvature=curvature,
            debug_image=debug,
        )


def load_config(path: str) -> Dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_dataset(cfg: Dict) -> None:
    tracker = LaneTracker(cfg)
    paths = sorted(glob.glob(cfg["input"]["dataset_glob"]))
    if not paths:
        raise FileNotFoundError(f"未找到数据集图片: {cfg['input']['dataset_glob']}")

    debug_dir = cfg["output"]["debug_dir"]
    if cfg["output"]["save_debug"]:
        os.makedirs(debug_dir, exist_ok=True)

    success_count = 0
    conf_list: List[float] = []
    route_only = bool(cfg.get("output", {}).get("route_only", False))
    draw_text = bool(cfg.get("output", {}).get("draw_text", True))

    for p in paths:
        img = cv2.imread(p)
        if img is None:
            continue

        out = tracker.process(img)
        conf_list.append(out.confidence)
        if out.success:
            success_count += 1

        name = os.path.basename(p)
        if not route_only and draw_text:
            cv2.putText(out.debug_image, f"conf={out.confidence:.2f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(out.debug_image, f"ey(px)={out.lateral_error_px:.1f}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(out.debug_image, f"epsi(rad)={out.heading_error_rad:.3f}", (15, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

        if cfg["output"]["save_debug"]:
            cv2.imwrite(os.path.join(debug_dir, name), out.debug_image)

    total = len(paths)
    avg_conf = float(np.mean(conf_list)) if conf_list else 0.0
    print(f"[RESULT] total={total}, success={success_count}, success_rate={success_count/total:.3f}, avg_conf={avg_conf:.3f}")
    print(f"[RESULT] debug images saved to: {debug_dir}")


def run_video(cfg: Dict, video_path: str) -> None:
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频: {video_path}")

    tracker = LaneTracker(cfg)
    route_only = bool(cfg.get("output", {}).get("route_only", False))
    draw_text = bool(cfg.get("output", {}).get("draw_text", True))
    while True:
        ok, frame = cap.read()
        if not ok:
            break

        out = tracker.process(frame)
        if not route_only and draw_text:
            cv2.putText(out.debug_image, f"conf={out.confidence:.2f}", (15, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            cv2.putText(out.debug_image, f"ey(px)={out.lateral_error_px:.1f}", (15, 60), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            cv2.putText(out.debug_image, f"epsi(rad)={out.heading_error_rad:.3f}", (15, 88), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        cv2.imshow("lane_debug", out.debug_image)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="传统CV道路识别与寻线")
    parser.add_argument("--config", type=str, default="src/config.yaml", help="配置文件路径")
    parser.add_argument("--mode", type=str, default="dataset", choices=["dataset", "video"], help="运行模式")
    parser.add_argument("--video", type=str, default="", help="视频路径（mode=video 时使用）")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)

    if args.mode == "dataset":
        run_dataset(cfg)
    else:
        if not args.video:
            raise ValueError("mode=video 时必须提供 --video")
        run_video(cfg, args.video)


if __name__ == "__main__":
    main()
