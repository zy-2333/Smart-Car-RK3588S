"""
文件功能说明：
1) 使用 YOLOv8 ONNX 分割模型对网络视频流做实时推理（HTTP/UDP/RTSP）。
2) 在画面上叠加分割遮罩、轮廓、置信度，并显示 FPS 与耗时。
3) 支持自动重连，适合演示场景。
4) 所有可切换参数集中在文件开头，无需命令行参数。

使用方式：
- 直接运行：
  python udp_realtime_onnx_road_seg.py

退出方式：
- 窗口模式下按 q 或 ESC
- 无窗口模式下按 Ctrl+C
"""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort


# ========================= 可配置参数区 =========================
# ONNX 模型路径
MODEL_PATH = Path("./runs/segment/runs/segment/road_yolov8m_seg/weights/best.onnx")

# 视频流地址（支持 HTTP/UDP/RTSP）
STREAM_URL = "http://192.168.170.31:8080/ar_feed"

# OpenCV 打开流后端（Windows 建议 FFMPEG）
CAP_BACKEND = cv2.CAP_FFMPEG

# 推理输入尺寸（若模型为动态输入，这里控制实时推理尺寸）
IMG_SIZE = 512

# 检测与分割阈值
CONF_THRES = 0.25
IOU_THRES = 0.50
MASK_THRES = 0.50

# ONNXRuntime 执行后端优先级
# 可选示例：
# 1) ["CUDAExecutionProvider", "CPUExecutionProvider"]
# 2) ["CPUExecutionProvider"]
ORT_PROVIDERS = ["CUDAExecutionProvider", "CPUExecutionProvider"]

# 显示参数
ENABLE_GUI_DISPLAY = True
WINDOW_NAME = "Road Segmentation - ONNX Runtime Realtime"
WINDOW_RESIZABLE = True
MASK_ALPHA = 0.45
MASK_COLOR = (60, 200, 60)      # BGR
CONTOUR_COLOR = (30, 255, 30)   # BGR
TEXT_COLOR = (255, 255, 255)
TEXT_SHADOW_COLOR = (0, 0, 0)
TEXT_SCALE = 0.68
TEXT_THICKNESS = 2
MAX_DET_TEXT_LINES = 4

# FPS 平滑（指数滑动平均）
FPS_EMA_ALPHA = 0.12

# 重连与日志
RECONNECT_DELAY_SEC = 1.0
READ_FAIL_RETRY = 20
PRINT_RECONNECT_LOG = True
CONSOLE_LOG_EVERY_N_FRAMES = 30

# 类别名（本项目为单类别 road）
CLASS_NAMES = {0: "road"}
# ===============================================================


def draw_text_lines(img: np.ndarray, lines: list[str], x: int = 10, y: int = 28) -> None:
    """绘制多行文字并加阴影，提高可读性。"""
    line_h = 26
    for i, line in enumerate(lines):
        yy = y + i * line_h
        cv2.putText(
            img,
            line,
            (x + 1, yy + 1),
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_SCALE,
            TEXT_SHADOW_COLOR,
            3,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            line,
            (x, yy),
            cv2.FONT_HERSHEY_SIMPLEX,
            TEXT_SCALE,
            TEXT_COLOR,
            TEXT_THICKNESS,
            cv2.LINE_AA,
        )


def open_stream_capture(url: str, backend: int):
    """打开视频流；若指定后端失败，自动回退默认后端。"""
    cap = cv2.VideoCapture(url, backend)
    if cap.isOpened():
        return cap
    cap.release()
    return cv2.VideoCapture(url)


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def letterbox(
    im: np.ndarray,
    new_shape: tuple[int, int],
    color=(114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """YOLO 常用 letterbox 预处理，返回图像、缩放比例、边缘填充。"""
    shape = im.shape[:2]  # (h, w)
    if isinstance(new_shape, int):
        new_shape = (new_shape, new_shape)

    r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
    new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]

    dw /= 2
    dh /= 2

    if shape[::-1] != new_unpad:
        im = cv2.resize(im, new_unpad, interpolation=cv2.INTER_LINEAR)

    top = int(round(dh - 0.1))
    bottom = int(round(dh + 0.1))
    left = int(round(dw - 0.1))
    right = int(round(dw + 0.1))

    im = cv2.copyMakeBorder(im, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return im, r, (dw, dh)


def preprocess(frame_bgr: np.ndarray, input_hw: tuple[int, int]):
    """BGR 图像预处理到 ONNX 输入张量。"""
    lb, r, (dw, dh) = letterbox(frame_bgr, input_hw)
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
    x = rgb.astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None]
    return x, lb.shape[:2], r, (dw, dh)


def xywh2xyxy(x: np.ndarray) -> np.ndarray:
    y = np.empty_like(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def clip_boxes(boxes: np.ndarray, h: int, w: int) -> np.ndarray:
    boxes[:, [0, 2]] = np.clip(boxes[:, [0, 2]], 0, w - 1)
    boxes[:, [1, 3]] = np.clip(boxes[:, [1, 3]], 0, h - 1)
    return boxes


def nms_cv2(xyxy: np.ndarray, scores: np.ndarray, conf_thres: float, iou_thres: float) -> np.ndarray:
    """基于 OpenCV 的 NMS。返回保留索引。"""
    if xyxy.size == 0:
        return np.empty((0,), dtype=np.int32)

    wh = np.column_stack((xyxy[:, 0], xyxy[:, 1], xyxy[:, 2] - xyxy[:, 0], xyxy[:, 3] - xyxy[:, 1]))
    wh = wh.tolist()
    sc = scores.tolist()

    idx = cv2.dnn.NMSBoxes(wh, sc, conf_thres, iou_thres)
    if idx is None or len(idx) == 0:
        return np.empty((0,), dtype=np.int32)

    idx = np.array(idx).reshape(-1).astype(np.int32)
    return idx


def decode_outputs(
    out0: np.ndarray,
    out1: np.ndarray,
    conf_thres: float,
    iou_thres: float,
):
    """解析 YOLOv8-seg ONNX 输出。"""
    pred = out0
    proto = out1

    if pred.ndim == 3:
        pred = pred[0]
    if pred.ndim != 2:
        raise RuntimeError(f"output0 维度异常: {pred.shape}")

    # 常见导出是 [no, anchors]，转成 [anchors, no]
    if pred.shape[0] < pred.shape[1]:
        pred = pred.T

    if proto.ndim == 4:
        proto = proto[0]
    if proto.ndim != 3:
        raise RuntimeError(f"output1 维度异常: {proto.shape}")

    nm = int(proto.shape[0])
    no = int(pred.shape[1])
    nc = no - 4 - nm
    if nc <= 0:
        raise RuntimeError(f"无法解析类别数 nc，no={no}, nm={nm}")

    boxes_xywh = pred[:, :4]
    cls_scores = pred[:, 4 : 4 + nc]
    mask_coeff = pred[:, 4 + nc : 4 + nc + nm]

    cls_ids = np.argmax(cls_scores, axis=1)
    scores = cls_scores[np.arange(cls_scores.shape[0]), cls_ids]

    keep = scores >= conf_thres
    if not np.any(keep):
        return (
            np.empty((0, 4), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0,), dtype=np.float32),
            np.empty((0, nm), dtype=np.float32),
            proto,
        )

    boxes_xywh = boxes_xywh[keep]
    cls_ids = cls_ids[keep]
    scores = scores[keep]
    mask_coeff = mask_coeff[keep]

    boxes_xyxy = xywh2xyxy(boxes_xywh)
    keep_idx = nms_cv2(boxes_xyxy, scores, conf_thres, iou_thres)

    return boxes_xyxy[keep_idx], cls_ids[keep_idx], scores[keep_idx], mask_coeff[keep_idx], proto


def build_masks(
    mask_coeff: np.ndarray,
    proto: np.ndarray,
    boxes_input_xyxy: np.ndarray,
    input_hw: tuple[int, int],
    orig_hw: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
    mask_thres: float,
) -> list[np.ndarray]:
    """根据 proto 和 mask coeff 还原实例掩码，输出原图尺寸二值掩码。"""
    if mask_coeff.size == 0:
        return []

    c, mh, mw = proto.shape
    n = mask_coeff.shape[0]

    masks = sigmoid(mask_coeff @ proto.reshape(c, -1)).reshape(n, mh, mw)

    in_h, in_w = input_hw
    orig_h, orig_w = orig_hw
    dw, dh = pad

    top = int(round(dh - 0.1))
    left = int(round(dw - 0.1))
    bottom = in_h - int(round(dh + 0.1))
    right = in_w - int(round(dw + 0.1))

    final_masks: list[np.ndarray] = []

    for i in range(n):
        m = cv2.resize(masks[i], (in_w, in_h), interpolation=cv2.INTER_LINEAR)

        # 在 letterbox 输入空间按框裁剪，抑制框外噪声
        x1, y1, x2, y2 = boxes_input_xyxy[i]
        x1i, y1i = max(0, int(x1)), max(0, int(y1))
        x2i, y2i = min(in_w - 1, int(x2)), min(in_h - 1, int(y2))
        crop_mask = np.zeros_like(m, dtype=np.float32)
        if x2i > x1i and y2i > y1i:
            crop_mask[y1i:y2i, x1i:x2i] = 1.0
        m = m * crop_mask

        # 去除 letterbox padding 并映射回原图
        m_unpad = m[top:bottom, left:right] if bottom > top and right > left else m
        m_orig = cv2.resize(m_unpad, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)
        m_bin = (m_orig >= mask_thres).astype(np.uint8)
        final_masks.append(m_bin)

    return final_masks


def scale_boxes_to_original(
    boxes_input_xyxy: np.ndarray,
    orig_hw: tuple[int, int],
    ratio: float,
    pad: tuple[float, float],
) -> np.ndarray:
    """将 letterbox 输入坐标系的框映射回原图坐标系。"""
    if boxes_input_xyxy.size == 0:
        return boxes_input_xyxy

    dw, dh = pad
    boxes = boxes_input_xyxy.copy()
    boxes[:, [0, 2]] -= dw
    boxes[:, [1, 3]] -= dh
    boxes /= ratio
    return clip_boxes(boxes, orig_hw[0], orig_hw[1])


def contour_from_mask(mask_bin: np.ndarray) -> np.ndarray | None:
    """从二值掩码提取面积最大的外轮廓。"""
    contours, _ = cv2.findContours(mask_bin, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None
    contour = max(contours, key=cv2.contourArea)
    if contour is None or len(contour) < 3:
        return None
    return contour


def pick_input_hw(input_shape, fallback_size: int) -> tuple[int, int]:
    """解析 ONNX 输入形状（支持动态维度）。"""
    h_raw = input_shape[2] if len(input_shape) >= 4 else fallback_size
    w_raw = input_shape[3] if len(input_shape) >= 4 else fallback_size

    h = int(h_raw) if isinstance(h_raw, int) else int(fallback_size)
    w = int(w_raw) if isinstance(w_raw, int) else int(fallback_size)
    return h, w


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"模型不存在: {MODEL_PATH}")

    # ONNXRuntime session
    session = ort.InferenceSession(str(MODEL_PATH), providers=ORT_PROVIDERS)
    input_meta = session.get_inputs()[0]
    output_meta = session.get_outputs()
    input_name = input_meta.name
    output_names = [o.name for o in output_meta]
    input_hw = pick_input_hw(input_meta.shape, IMG_SIZE)

    # GUI 可用性检测
    gui_ready = False
    if ENABLE_GUI_DISPLAY:
        try:
            if WINDOW_RESIZABLE:
                cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            gui_ready = True
        except cv2.error as e:
            print("[警告] 当前 OpenCV 不支持窗口显示，自动降级为终端日志模式。")
            print(f"[警告] GUI错误详情: {e}")
            gui_ready = False

    cap = open_stream_capture(STREAM_URL, CAP_BACKEND)
    if not cap.isOpened():
        raise RuntimeError(f"无法打开视频流: {STREAM_URL}")

    fps_ema: float | None = None
    read_fail_count = 0
    frame_index = 0

    print("=" * 70)
    print("Network Stream ONNX Runtime 实时分割推理")
    print(f"模型: {MODEL_PATH}")
    print(f"流地址: {STREAM_URL}")
    print(f"输入张量: {input_name}, shape={input_meta.shape}")
    print(f"输出张量: {[(o.name, o.shape) for o in output_meta]}")
    print(f"执行后端: {session.get_providers()}")
    if gui_ready:
        print("按 q 或 ESC 退出")
    else:
        print("当前为无窗口模式，可按 Ctrl+C 结束")
    print("=" * 70)

    while True:
        t0 = time.perf_counter()

        ok, frame = cap.read()
        if not ok or frame is None:
            read_fail_count += 1
            if read_fail_count >= READ_FAIL_RETRY:
                if PRINT_RECONNECT_LOG:
                    print(f"[警告] 连续读帧失败 {read_fail_count} 次，准备重连视频流...")
                cap.release()
                time.sleep(RECONNECT_DELAY_SEC)
                cap = open_stream_capture(STREAM_URL, CAP_BACKEND)
                read_fail_count = 0
                if not cap.isOpened() and PRINT_RECONNECT_LOG:
                    print("[警告] 重连失败，继续重试...")

            if gui_ready:
                key = cv2.waitKey(1) & 0xFF
                if key == 27 or key == ord("q"):
                    break
            continue

        read_fail_count = 0

        orig_h, orig_w = frame.shape[:2]

        # 预处理 + ONNX 推理
        infer_t0 = time.perf_counter()
        x, _, ratio, pad = preprocess(frame, input_hw)
        out0, out1 = session.run(output_names, {input_name: x})

        boxes_in, cls_ids, scores, mask_coeff, proto = decode_outputs(out0, out1, CONF_THRES, IOU_THRES)
        boxes_orig = scale_boxes_to_original(boxes_in, (orig_h, orig_w), ratio, pad)
        masks_orig = build_masks(
            mask_coeff,
            proto,
            boxes_in,
            input_hw,
            (orig_h, orig_w),
            ratio,
            pad,
            MASK_THRES,
        )
        infer_t1 = time.perf_counter()

        vis = frame.copy()
        mask_layer = np.zeros_like(frame, dtype=np.uint8)

        det_lines: list[str] = []
        conf_values: list[float] = []

        n_inst = min(len(masks_orig), len(boxes_orig), len(cls_ids), len(scores))
        for i in range(n_inst):
            m = masks_orig[i]
            score = float(scores[i])
            class_id = int(cls_ids[i])
            class_name = CLASS_NAMES.get(class_id, str(class_id))
            conf_values.append(score)

            # 遮罩叠加
            mask_layer[m > 0] = MASK_COLOR

            # 轮廓绘制
            contour = contour_from_mask(m)
            if contour is not None:
                cv2.polylines(vis, [contour], isClosed=True, color=CONTOUR_COLOR, thickness=2)

                mm = cv2.moments(contour)
                if mm["m00"] != 0:
                    cx = int(mm["m10"] / mm["m00"])
                    cy = int(mm["m01"] / mm["m00"])
                    cv2.putText(
                        vis,
                        f"{class_name} {score:.2f}",
                        (cx, cy),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.55,
                        (0, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            if len(det_lines) < MAX_DET_TEXT_LINES:
                det_lines.append(f"#{i}: {class_name} conf={score:.3f}")

        vis = cv2.addWeighted(vis, 1.0, mask_layer, MASK_ALPHA, 0)

        # 速度统计
        t1 = time.perf_counter()
        frame_dt = max(t1 - t0, 1e-6)
        fps_now = 1.0 / frame_dt
        if fps_ema is None:
            fps_ema = fps_now
        else:
            fps_ema = FPS_EMA_ALPHA * fps_now + (1.0 - FPS_EMA_ALPHA) * fps_ema

        e2e_ms = frame_dt * 1000.0
        infer_wall_ms = (infer_t1 - infer_t0) * 1000.0

        if conf_values:
            conf_avg = float(np.mean(conf_values))
            conf_max = float(np.max(conf_values))
            conf_text = f"Conf(avg/max): {conf_avg:.3f}/{conf_max:.3f}"
        else:
            conf_text = "Conf(avg/max): N/A"

        info_lines = [
            f"FPS: {fps_ema:.2f}",
            f"E2E: {e2e_ms:.2f} ms",
            f"Infer(wall): {infer_wall_ms:.2f} ms",
            f"Instances: {n_inst}",
            conf_text,
            f"Providers: {session.get_providers()}",
        ]
        info_lines.extend(det_lines)

        frame_index += 1

        if gui_ready:
            draw_text_lines(vis, info_lines)
            cv2.imshow(WINDOW_NAME, vis)
            key = cv2.waitKey(1) & 0xFF
            if key == 27 or key == ord("q"):
                break
        elif frame_index % max(1, CONSOLE_LOG_EVERY_N_FRAMES) == 0:
            print(
                f"[Frame {frame_index}] FPS={fps_ema:.2f}, E2E={e2e_ms:.2f}ms, "
                f"Infer={infer_wall_ms:.2f}ms, Instances={n_inst}"
            )

    cap.release()
    if gui_ready:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
