from __future__ import annotations

import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import torch
from ultralytics import YOLO


# ========================= Config =========================
MODEL_PATH = Path("./runs/segment/runs/segment/road_yolov8m_seg/weights/best.pt")
CAMERA_INDEX = 0
IMG_SIZE = 384
CONF_THRES = 0.25
IOU_THRES = 0.5

# Use GPU0 when CUDA is available, otherwise fallback to CPU
DEVICE = "0" if torch.cuda.is_available() else "cpu"
USE_HALF = DEVICE != "cpu"

WINDOW_NAME = "Road Segmentation (Realtime)"
MASK_ALPHA = 0.45
FPS_WINDOW = 30
CLASS_NAMES = {0: "road"}
# ==========================================================


def draw_text_lines(img: np.ndarray, lines: list[str], x: int = 10, y: int = 28) -> None:
    """Draw multiple text lines with a dark background for readability."""
    line_h = 26
    for i, line in enumerate(lines):
        yy = y + i * line_h
        cv2.putText(img, line, (x + 1, yy + 1), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, line, (x, yy), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)


def to_int_polygon(points_xy: np.ndarray) -> np.ndarray | None:
    """Convert polygon points to int32 Nx1x2 format for OpenCV fillPoly."""
    if points_xy is None or len(points_xy) < 3:
        return None
    pts = np.asarray(points_xy, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2:
        return None
    return pts.astype(np.int32).reshape((-1, 1, 2))


def main() -> None:
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = YOLO(str(MODEL_PATH))

    # CAP_DSHOW helps camera startup on many Windows devices.
    cap = cv2.VideoCapture(CAMERA_INDEX, cv2.CAP_DSHOW)
    if not cap.isOpened():
        # Fallback if backend CAP_DSHOW is not available.
        cap = cv2.VideoCapture(CAMERA_INDEX)

    if not cap.isOpened():
        raise RuntimeError(f"Cannot open camera index: {CAMERA_INDEX}")

    fps_hist: deque[float] = deque(maxlen=FPS_WINDOW)

    print("=" * 70)
    print(f"Model      : {MODEL_PATH}")
    print(f"Device     : {DEVICE} (half={USE_HALF})")
    print(f"Camera     : {CAMERA_INDEX}")
    print("Press 'q' or ESC to exit.")
    print("=" * 70)

    while True:
        t0 = time.perf_counter()
        ok, frame = cap.read()
        if not ok or frame is None:
            print("[Warning] Failed to read one frame from camera.")
            continue

        # Run single-frame segmentation
        results = model.predict(
            source=frame,
            imgsz=IMG_SIZE,
            conf=CONF_THRES,
            iou=IOU_THRES,
            device=DEVICE,
            half=USE_HALF,
            verbose=False,
        )
        r = results[0]

        vis = frame.copy()
        mask_layer = np.zeros_like(frame, dtype=np.uint8)

        conf_values: list[float] = []
        det_lines: list[str] = []

        if r.masks is not None and r.boxes is not None:
            polys = r.masks.xy
            cls_arr = r.boxes.cls.tolist() if r.boxes.cls is not None else []
            conf_arr = r.boxes.conf.tolist() if r.boxes.conf is not None else []

            n_inst = min(len(polys), len(cls_arr))
            for i in range(n_inst):
                poly = to_int_polygon(polys[i])
                if poly is None:
                    continue

                class_id = int(cls_arr[i])
                class_name = CLASS_NAMES.get(class_id, str(class_id))
                score = float(conf_arr[i]) if i < len(conf_arr) else float("nan")
                if not np.isnan(score):
                    conf_values.append(score)

                # Fill polygon mask and draw outline
                cv2.fillPoly(mask_layer, [poly], color=(60, 200, 60))
                cv2.polylines(vis, [poly], isClosed=True, color=(30, 255, 30), thickness=2)

                # Display confidence near polygon centroid
                m = cv2.moments(poly)
                if m["m00"] != 0:
                    cx = int(m["m10"] / m["m00"])
                    cy = int(m["m01"] / m["m00"])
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

                if len(det_lines) < 4:
                    det_lines.append(f"#{i}: {class_name} conf={score:.3f}")

        # Blend mask layer
        vis = cv2.addWeighted(vis, 1.0, mask_layer, MASK_ALPHA, 0)

        # Compute smoothed FPS
        t1 = time.perf_counter()
        dt = max(t1 - t0, 1e-6)
        fps = 1.0 / dt
        fps_hist.append(fps)
        fps_avg = sum(fps_hist) / len(fps_hist)

        # Confidence summary
        if conf_values:
            conf_avg = float(np.mean(conf_values))
            conf_max = float(np.max(conf_values))
            conf_text = f"Conf(avg/max): {conf_avg:.3f} / {conf_max:.3f}"
        else:
            conf_text = "Conf(avg/max): N/A"

        info_lines = [
            f"FPS: {fps_avg:.2f}",
            f"Instances: {len(conf_values)}",
            conf_text,
            f"Device: {DEVICE}",
        ]
        info_lines.extend(det_lines)

        draw_text_lines(vis, info_lines)
        cv2.imshow(WINDOW_NAME, vis)

        key = cv2.waitKey(1) & 0xFF
        if key == 27 or key == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
