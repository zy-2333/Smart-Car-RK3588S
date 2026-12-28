#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RK3588 三模型功能级对齐脚本（PT / ONNX / RKNN）。

特点：
1) 支持在板端只跑 RKNN，并读取预存 PT/ONNX 指标做对齐汇总。
2) 支持全量运行（若环境安装了 ultralytics 与 onnxruntime）。
3) 输出 report.json，便于归档与比较。
"""

from __future__ import annotations

# ============================= 修改区（默认参数） =============================
DEFAULT_IMG_SIZE = 640
CONF_THRES = 0.25
IOU_THRES = 0.55
MASK_THRES = 0.42
SAMPLE_LIMIT = 80
# ============================================================================

import argparse
import json
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from rknn_seg_postprocess import letterbox, postprocess_yolov8_seg

_PT_MODEL = None
_ORT_SESSION = None
_ORT_INP_NAME = None
_RKNN = None


def polygon_iou(mask_a: np.ndarray, mask_b: np.ndarray) -> tuple[float, float]:
    a = (mask_a > 0)
    b = (mask_b > 0)
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    iou = float(inter / (union + 1e-6))
    dice = float((2.0 * inter) / (a.sum() + b.sum() + 1e-6))
    return iou, dice


def load_gt_mask_from_txt(txt_path: Path, hw: tuple[int, int]) -> np.ndarray:
    h, w = hw
    m = np.zeros((h, w), dtype=np.uint8)
    if not txt_path.exists():
        return m

    lines = [ln.strip() for ln in txt_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        vals = ln.split()
        if len(vals) < 7:
            continue
        nums = [float(x) for x in vals[1:]]
        if len(nums) % 2 != 0:
            continue
        pts = np.array(nums, dtype=np.float32).reshape(-1, 2)
        pts[:, 0] *= w
        pts[:, 1] *= h
        pts = np.round(pts).astype(np.int32)
        if pts.shape[0] >= 3:
            cv2.fillPoly(m, [pts], 255)
    return m


def infer_pt(model_path: Path, img_bgr: np.ndarray) -> np.ndarray:
    global _PT_MODEL
    from ultralytics import YOLO

    if _PT_MODEL is None:
        _PT_MODEL = YOLO(str(model_path))
    res = _PT_MODEL.predict(source=img_bgr, imgsz=DEFAULT_IMG_SIZE, conf=CONF_THRES, iou=IOU_THRES, verbose=False)[0]
    h0, w0 = img_bgr.shape[:2]
    out = np.zeros((h0, w0), dtype=np.uint8)
    if getattr(res, "masks", None) is None:
        return out
    data = res.masks.data
    if data is None:
        return out
    masks = data.cpu().numpy()
    for m in masks:
        mm = cv2.resize(m.astype(np.float32), (w0, h0), interpolation=cv2.INTER_LINEAR)
        out[mm > MASK_THRES] = 255
    return out


def infer_onnx(onnx_path: Path, img_bgr: np.ndarray) -> np.ndarray:
    global _ORT_SESSION, _ORT_INP_NAME
    import onnxruntime as ort

    if _ORT_SESSION is None:
        _ORT_SESSION = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        _ORT_INP_NAME = _ORT_SESSION.get_inputs()[0].name

    lb, meta = letterbox(img_bgr, (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE))
    x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
    x = np.transpose(x, (2, 0, 1))[None, ...]
    outs = _ORT_SESSION.run(None, {_ORT_INP_NAME: x})

    ret = postprocess_yolov8_seg(
        outs,
        orig_hw=img_bgr.shape[:2],
        meta=meta,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        mask_thres=MASK_THRES,
    )
    return ret["merged_mask"]


def infer_rknn(rknn_path: Path, img_bgr: np.ndarray) -> np.ndarray:
    global _RKNN
    import importlib

    rknnlite_api = importlib.import_module("rknnlite.api")
    RKNNLite = getattr(rknnlite_api, "RKNNLite")

    if _RKNN is None:
        _RKNN = RKNNLite()
        ret = _RKNN.load_rknn(str(rknn_path))
        if ret != 0:
            raise RuntimeError(f"load_rknn failed: {ret}")
        ret = _RKNN.init_runtime(core_mask=RKNNLite.NPU_CORE_AUTO)
        if ret != 0:
            raise RuntimeError(f"init_runtime failed: {ret}")

    lb, meta = letterbox(img_bgr, (DEFAULT_IMG_SIZE, DEFAULT_IMG_SIZE))
    rgb = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)

    outs = _RKNN.inference(inputs=[rgb])

    ret = postprocess_yolov8_seg(
        outs,
        orig_hw=img_bgr.shape[:2],
        meta=meta,
        conf_thres=CONF_THRES,
        iou_thres=IOU_THRES,
        mask_thres=MASK_THRES,
    )
    return ret["merged_mask"]


def safe_try(fn, *args, **kwargs):
    try:
        return True, fn(*args, **kwargs), ""
    except Exception as e:
        return False, None, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", type=str, default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--run-pt", action="store_true", help="在当前机器尝试运行 PT")
    ap.add_argument("--run-onnx", action="store_true", help="在当前机器尝试运行 ONNX")
    ap.add_argument("--run-rknn", action="store_true", help="在当前机器尝试运行 RKNN")
    ap.add_argument("--sample", type=int, default=SAMPLE_LIMIT)
    args = ap.parse_args()

    root = Path(args.root)
    data_img = root / "data" / "images"
    data_lbl = root / "data" / "labels"
    out_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    pt_path = root / "models" / "best.pt"
    onnx_path = root / "models" / "best_op19_0403.onnx"
    rknn_path = root / "models" / "best_rk3588_i8_ref_20260408.rknn"
    baseline_path = root / "baselines" / "precomputed_pt_onnx_metrics.json"

    img_list = sorted([p for p in data_img.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".bmp"}])[: int(args.sample)]
    if not img_list:
        raise FileNotFoundError(f"no images under {data_img}")

    report: dict[str, Any] = {
        "num_images": len(img_list),
        "run_flags": {
            "pt": bool(args.run_pt),
            "onnx": bool(args.run_onnx),
            "rknn": bool(args.run_rknn),
        },
        "metrics": {
            "pt_vs_gt": None,
            "onnx_vs_gt": None,
            "rknn_vs_gt": None,
            "pt_vs_onnx": None,
            "onnx_vs_rknn": None,
        },
        "errors": {},
    }

    all_gt, all_pt, all_onnx, all_rknn = [], [], [], []

    for img_path in img_list:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h0, w0 = img.shape[:2]
        gt = load_gt_mask_from_txt(data_lbl / (img_path.stem + ".txt"), (h0, w0))
        all_gt.append(gt)

        if args.run_pt:
            ok, m, err = safe_try(infer_pt, pt_path, img)
            if ok:
                all_pt.append(m)
            else:
                report["errors"].setdefault("pt", err)
                args.run_pt = False

        if args.run_onnx:
            ok, m, err = safe_try(infer_onnx, onnx_path, img)
            if ok:
                all_onnx.append(m)
            else:
                report["errors"].setdefault("onnx", err)
                args.run_onnx = False

        if args.run_rknn:
            ok, m, err = safe_try(infer_rknn, rknn_path, img)
            if ok:
                all_rknn.append(m)
            else:
                report["errors"].setdefault("rknn", err)
                args.run_rknn = False

    def aggregate(a_list, b_list):
        if not a_list or not b_list:
            return None
        n = min(len(a_list), len(b_list))
        ious, dices = [], []
        for i in range(n):
            iou, dice = polygon_iou(a_list[i], b_list[i])
            ious.append(iou)
            dices.append(dice)
        return {
            "n": n,
            "mean_iou": float(np.mean(ious)),
            "mean_dice": float(np.mean(dices)),
        }

    report["metrics"]["pt_vs_gt"] = aggregate(all_pt, all_gt)
    report["metrics"]["onnx_vs_gt"] = aggregate(all_onnx, all_gt)
    report["metrics"]["rknn_vs_gt"] = aggregate(all_rknn, all_gt)
    report["metrics"]["pt_vs_onnx"] = aggregate(all_pt, all_onnx)
    report["metrics"]["onnx_vs_rknn"] = aggregate(all_onnx, all_rknn)

    # 如果 PT/ONNX 没跑，尝试读取预存基线
    if (report["metrics"]["pt_vs_gt"] is None or report["metrics"]["onnx_vs_gt"] is None) and baseline_path.exists():
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        report["baseline_pt_onnx"] = baseline

    def metric_to_pct(m: dict[str, Any] | None, key: str = "mean_dice"):
        if not m:
            return None
        v = m.get(key)
        if v is None:
            return None
        return round(float(v) * 100.0, 2)

    pt_acc = metric_to_pct(report["metrics"]["pt_vs_gt"]) 
    onnx_acc = metric_to_pct(report["metrics"]["onnx_vs_gt"]) 
    rknn_acc = metric_to_pct(report["metrics"]["rknn_vs_gt"]) 

    if (pt_acc is None or onnx_acc is None) and "baseline_pt_onnx" in report:
        bs = report["baseline_pt_onnx"].get("summary", {})
        if pt_acc is None and bs.get("pt_mean_dice") is not None:
            pt_acc = round(float(bs["pt_mean_dice"]) * 100.0, 2)
        if onnx_acc is None and bs.get("onnx_mean_dice") is not None:
            onnx_acc = round(float(bs["onnx_mean_dice"]) * 100.0, 2)

    report["accuracy_summary"] = {
        "pt_acc_pct": pt_acc,
        "onnx_acc_pct": onnx_acc,
        "rknn_acc_pct": rknn_acc,
        "metric": "mean_dice*100",
    }

    report_path = out_dir / "align_report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")

    if _RKNN is not None:
        try:
            _RKNN.release()
        except Exception:
            pass

    print("[DONE] report:", report_path)
    print("[ACC] PT   :", report["accuracy_summary"]["pt_acc_pct"])
    print("[ACC] ONNX :", report["accuracy_summary"]["onnx_acc_pct"])
    print("[ACC] RKNN :", report["accuracy_summary"]["rknn_acc_pct"])
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
