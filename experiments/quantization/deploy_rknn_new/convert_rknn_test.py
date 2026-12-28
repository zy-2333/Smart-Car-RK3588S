"""
ONNX -> RKNN 转换脚本（测试不同量化配置）
"""
import os
from rknn.api import RKNN

# ========================================
# 配置
# ========================================
ONNX_MODELS = [
    'models/best_n.onnx',
    'models/best_s.onnx',
]

TARGET_PLATFORM = 'rk3588'
CALIBRATION_DATASET = 'cal_data/cal_dataset.txt'

# 预处理参数
MEAN_VALUES = [[0, 0, 0]]
STD_VALUES = [[255, 255, 255]]


def convert(onnx_path, config_name, mean_values=None, std_values=None, quantize=True, quantized_dtype=None):
    """将 ONNX 转换为 RKNN"""
    suffix = '_int8' if quantize else '_fp16'
    rknn_path = onnx_path.replace('.onnx', f'{suffix}_{config_name}.rknn')

    print(f'\n{"="*50}')
    print(f'转换: {onnx_path} -> {rknn_path}')
    print(f'配置: {config_name}')
    print(f'量化: {"INT8" if quantize else "FP16"}')
    if mean_values:
        print(f'mean: {mean_values}, std: {std_values}')
    if quantized_dtype:
        print(f'quantized_dtype: {quantized_dtype}')
    print(f'{"="*50}')

    rknn = RKNN(verbose=True)

    # 配置
    config_params = {'target_platform': TARGET_PLATFORM}
    if mean_values:
        config_params['mean_values'] = mean_values
        config_params['std_values'] = std_values
    if quantized_dtype:
        config_params['quantized_dtype'] = quantized_dtype

    rknn.config(**config_params)

    # 加载 ONNX
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        return False

    # 构建
    if quantize:
        ret = rknn.build(do_quantization=True, dataset=CALIBRATION_DATASET)
    else:
        ret = rknn.build(do_quantization=False)

    if ret != 0:
        print(f'构建失败! 错误码: {ret}')
        return False

    # 导出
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

        # 配置 1: 原始方式（mean/std + w8a8）
        convert(onnx, 'orig',
                mean_values=MEAN_VALUES, std_values=STD_VALUES,
                quantize=True, quantized_dtype='w8a8')

        # 配置 2: 无 mean/std（默认量化）
        convert(onnx, 'no_norm',
                quantize=True)

        # 配置 3: w8a16（权重 8bit，激活 16bit）
        convert(onnx, 'w8a16',
                mean_values=MEAN_VALUES, std_values=STD_VALUES,
                quantize=True, quantized_dtype='w8a16')

    print('\n全部转换完成!')
