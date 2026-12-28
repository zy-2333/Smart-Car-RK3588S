#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
按 yolov8_seg_参考/ python/convert.py 思路进行 ONNX -> RKNN 转换。

默认行为与参考一致：优先量化（i8）。
"""

from __future__ import annotations

# ============================= 修改区（默认参数） =============================
DEFAULT_ONNX = "../rk3588_test/models/best_op19_0403.onnx"
DEFAULT_TARGET = "rk3588"
DEFAULT_DTYPE = "i8"  # i8 | u8 | fp
DEFAULT_DATASET_TXT = "../artifacts/rknn_seg_int8/0403/best/quant_dataset/dataset.txt"
DEFAULT_OUTPUT = "../rk3588_test/models/best_rk3588_i8_ref_20260408.rknn"
# ============================================================================

import argparse
from pathlib import Path

from rknn.api import RKNN


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", type=str, default=DEFAULT_ONNX)
    ap.add_argument("--target", type=str, default=DEFAULT_TARGET)
    ap.add_argument("--dtype", type=str, default=DEFAULT_DTYPE, choices=["i8", "u8", "fp"])
    ap.add_argument("--dataset_txt", type=str, default=DEFAULT_DATASET_TXT)
    ap.add_argument("--output", type=str, default=DEFAULT_OUTPUT)
    ap.add_argument("--verbose", action="store_true")
    return ap.parse_args()


def main():
    args = parse_args()
    root = Path(__file__).resolve().parent

    onnx_path = (root / args.onnx).resolve() if not Path(args.onnx).is_absolute() else Path(args.onnx)
    out_path = (root / args.output).resolve() if not Path(args.output).is_absolute() else Path(args.output)
    ds_path = (root / args.dataset_txt).resolve() if not Path(args.dataset_txt).is_absolute() else Path(args.dataset_txt)

    if not onnx_path.exists():
        raise FileNotFoundError(f"onnx not found: {onnx_path}")

    do_quant = args.dtype in {"i8", "u8"}
    if do_quant and not ds_path.exists():
        raise FileNotFoundError(f"dataset txt not found: {ds_path}")

    rknn = RKNN(verbose=args.verbose)

    print("--> config")
    ret = rknn.config(
        target_platform=args.target,
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        optimization_level=3,
    )
    if ret != 0:
        raise RuntimeError(f"config failed: {ret}")

    print("--> load onnx")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"load_onnx failed: {ret}")

    print("--> build")
    if do_quant:
        try:
            ret = rknn.build(do_quantization=True, dataset=str(ds_path), quantized_dtype="asymmetric_quantized-8")
        except TypeError:
            ret = rknn.build(do_quantization=True, dataset=str(ds_path))
    else:
        ret = rknn.build(do_quantization=False)
    if ret != 0:
        raise RuntimeError(f"build failed: {ret}")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    print("--> export")
    ret = rknn.export_rknn(str(out_path))
    if ret != 0:
        raise RuntimeError(f"export failed: {ret}")

    rknn.release()
    print("=" * 64)
    print(f"onnx   : {onnx_path}")
    print(f"dtype  : {args.dtype}")
    print(f"target : {args.target}")
    print(f"rknn   : {out_path}")
    print("=" * 64)


if __name__ == "__main__":
    main()
