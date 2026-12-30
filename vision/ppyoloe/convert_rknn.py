#!/usr/bin/env python3
"""ONNX → RKNN 转换脚本 (for RK3588, i8量化)"""

from pathlib import Path
import sys
from rknn.api import RKNN

# ===== 配置 =====
ONNX_MODEL = str(Path(__file__).resolve().parents[0] / "ppyoloe_custom.onnx")
RKNN_OUTPUT = str(Path(__file__).resolve().parents[0] / "ppyoloe_custom.rknn")
DATASET_PATH = str(Path(__file__).resolve().parents[0] / "calib_dataset.txt")
TARGET = "rk3588"
QUANT = True  # i8量化
# ================

if __name__ == '__main__':
    # Create RKNN object
    rknn = RKNN(verbose=True)

    # Pre-process config (匹配训练和部署端预处理)
    print('--> Config model')
    rknn.config(mean_values=[[0, 0, 0]], std_values=[[255, 255, 255]],
                target_platform=TARGET)
    print('done')

    # Load ONNX model (固定batch=1，RKNN不支持动态batch)
    print('--> Loading ONNX model')
    ret = rknn.load_onnx(model=ONNX_MODEL,
                         inputs=['image'],
                         input_size_list=[[1, 3, 640, 640]])
    if ret != 0:
        print('Load model failed!')
        exit(ret)
    print('done')

    # Build RKNN model
    print('--> Building RKNN model (i8 quant)')
    ret = rknn.build(do_quantization=QUANT, dataset=DATASET_PATH)
    if ret != 0:
        print('Build model failed!')
        exit(ret)
    print('done')

    # Export
    print('--> Exporting RKNN model')
    ret = rknn.export_rknn(RKNN_OUTPUT)
    if ret != 0:
        print('Export failed!')
        exit(ret)
    print(f'done: {RKNN_OUTPUT}')

    rknn.release()
