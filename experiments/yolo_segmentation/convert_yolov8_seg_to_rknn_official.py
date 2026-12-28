"""
按照 RKNN Model Zoo 官方 yolov8_seg convert.py 的思路进行 ONNX -> RKNN 转换。

支持：
1) fp（不量化）
2) i8/u8（INT8量化，需要 dataset.txt）

示例：
# FP 模型
python convert_yolov8_seg_to_rknn_official.py \
  --onnx ./runs/segment/runs/segment/road_yolov8m_seg/weights/best.onnx \
  --target rk3588 \
  --dtype fp \
  --output ./runs/segment/runs/segment/road_yolov8m_seg/weights/best_rk3588_fp.rknn

# INT8 量化模型（推荐用于性能）
python convert_yolov8_seg_to_rknn_official.py \
  --onnx ./runs/segment/runs/segment/road_yolov8m_seg/weights/best.onnx \
  --target rk3588 \
  --dtype i8 \
  --dataset_txt ./datasets/rknn_calib/dataset.txt \
  --output ./runs/segment/runs/segment/road_yolov8m_seg/weights/best_rk3588_i8.rknn
"""

from __future__ import annotations

import argparse
from pathlib import Path

from rknn.api import RKNN


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--onnx", type=str, required=True, help="输入 ONNX 路径")
    parser.add_argument("--target", type=str, default="rk3588", help="目标平台，如 rk3588")
    parser.add_argument("--dtype", type=str, default="i8", choices=["i8", "u8", "fp"], help="量化类型")
    parser.add_argument("--dataset_txt", type=str, default="", help="INT8量化所需 dataset.txt")
    parser.add_argument("--output", type=str, required=True, help="输出 RKNN 路径")
    parser.add_argument("--verbose", action="store_true", help="开启详细日志")
    return parser.parse_args()


def main():
    args = parse_args()

    onnx_path = Path(args.onnx)
    out_path = Path(args.output)

    if not onnx_path.exists():
        raise FileNotFoundError(f"ONNX not found: {onnx_path}")

    # 1) 官方例程中通常使用 [0,0,0]/[255,255,255]，即输入归一化到 0~1。
    # 2) 对 yolov8_seg，target 设为 rk3588，量化优先用 i8。
    rknn = RKNN(verbose=args.verbose)

    print("--> RKNN config")
    ret = rknn.config(
        target_platform=args.target,
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        optimization_level=3,
    )
    if ret != 0:
        raise RuntimeError(f"rknn.config failed: {ret}")

    print("--> Load ONNX")
    ret = rknn.load_onnx(model=str(onnx_path))
    if ret != 0:
        raise RuntimeError(f"rknn.load_onnx failed: {ret}")

    do_quant = args.dtype in {"i8", "u8"}
    quant_dtype = "asymmetric_quantized-8"

    if do_quant:
        if not args.dataset_txt:
            raise ValueError("INT8/U8 conversion requires --dataset_txt")
        ds = Path(args.dataset_txt)
        if not ds.exists():
            raise FileNotFoundError(f"dataset_txt not found: {ds}")

        print("--> Build RKNN (quantized)")
        try:
            ret = rknn.build(
                do_quantization=True,
                dataset=str(ds),
                quantized_dtype=quant_dtype,
            )
        except TypeError:
            print("[warn] this rknn-toolkit2 version does not support 'quantized_dtype', fallback build...")
            ret = rknn.build(
                do_quantization=True,
                dataset=str(ds),
            )
    else:
        print("--> Build RKNN (fp)")
        ret = rknn.build(do_quantization=False)

    if ret != 0:
        raise RuntimeError(f"rknn.build failed: {ret}")

    out_path.parent.mkdir(parents=True, exist_ok=True)

    print("--> Export RKNN")
    ret = rknn.export_rknn(str(out_path))
    if ret != 0:
        raise RuntimeError(f"rknn.export_rknn failed: {ret}")

    print("=" * 60)
    print(f"target   : {args.target}")
    print(f"dtype    : {args.dtype}")
    print(f"onnx     : {onnx_path}")
    print(f"rknn out : {out_path}")
    print("=" * 60)

    rknn.release()


if __name__ == "__main__":
    main()
