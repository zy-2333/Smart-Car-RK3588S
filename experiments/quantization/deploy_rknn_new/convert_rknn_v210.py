"""
用 rknn-toolkit2 v2.1.0 重新转换 ONNX -> RKNN
确保和板子上的 rknn-lite2 v2.1.0 兼容
"""
import os
import sys
from rknn.api import RKNN

ONNX_MODELS = [
    'models/best_n.onnx',
    'models/best_s.onnx',
]

TARGET_PLATFORM = 'rk3588'
CALIBRATION_DATASET = 'cal_data/cal_dataset.txt'
MEAN_VALUES = [[0, 0, 0]]
STD_VALUES = [[255, 255, 255]]


def convert(onnx_path, quantize=True):
    suffix = '_int8_asym' if quantize else '_fp16'
    rknn_path = onnx_path.replace('.onnx', f'{suffix}_v210.rknn')

    print(f'\n{"="*50}')
    print(f'转换: {onnx_path} -> {rknn_path}')
    print(f'量化: {"INT8 (asymmetric_quantized-8)" if quantize else "FP16"}')
    print(f'{"="*50}')

    rknn = RKNN(verbose=True)

    # 配置（使用官方推荐的非对称量化）
    print('--> 配置模型参数')
    rknn.config(
        mean_values=MEAN_VALUES,
        std_values=STD_VALUES,
        target_platform=TARGET_PLATFORM,
        quantized_dtype='asymmetric_quantized-8',
        quantized_algorithm='normal',
    )

    # 加载 ONNX
    print(f'--> 加载 ONNX: {onnx_path}')
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        return False

    # 构建
    if quantize:
        print(f'--> 构建 RKNN (INT8 量化)')
        ret = rknn.build(do_quantization=True, dataset=CALIBRATION_DATASET)
    else:
        print(f'--> 构建 RKNN (FP16)')
        ret = rknn.build(do_quantization=False)

    if ret != 0:
        print(f'构建失败! 错误码: {ret}')
        return False

    # 导出
    print(f'--> 导出: {rknn_path}')
    ret = rknn.export_rknn(rknn_path)
    if ret != 0:
        print(f'导出失败! 错误码: {ret}')
        return False

    rknn.release()
    print(f'转换成功: {rknn_path}')
    return True


if __name__ == '__main__':
    for onnx in ONNX_MODELS:
        if not os.path.exists(onnx):
            print(f'跳过: {onnx} 不存在')
            continue
        # INT8
        convert(onnx, quantize=True)
        # FP16
        convert(onnx, quantize=False)
    print('\n全部转换完成!')
