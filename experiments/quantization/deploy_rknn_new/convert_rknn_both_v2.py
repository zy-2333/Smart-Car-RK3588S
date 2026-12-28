"""
ONNX -> RKNN 转换脚本（量化 + 不量化版本）v2
修复：不设置 mean/std，避免 INT8 模型输入 dtype 被改为 int8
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

# 注意：不设置 mean_values/std_values！
# 这样 INT8 模型的输入保持 float32/uint8 格式
# 推理时需要手动做归一化 (/255)


def convert(onnx_path, quantize=True):
    """将 ONNX 转换为 RKNN"""
    suffix = '_int8' if quantize else '_fp16'
    rknn_path = onnx_path.replace('.onnx', f'{suffix}.rknn')

    print(f'\n{"="*50}')
    print(f'转换: {onnx_path} -> {rknn_path}')
    print(f'量化: {"INT8" if quantize else "FP16"}')
    print(f'{"="*50}')

    rknn = RKNN(verbose=True)

    # 配置 - 不设 mean/std
    print('--> 配置模型参数')
    rknn.config(
        target_platform=TARGET_PLATFORM,
    )

    # 加载 ONNX
    print(f'--> 加载 ONNX: {onnx_path}')
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        return False

    # 构建
    if quantize:
        print(f'--> 构建 RKNN (INT8 量化, 校准数据: {CALIBRATION_DATASET})')
        ret = rknn.build(do_quantization=True, dataset=CALIBRATION_DATASET)
    else:
        print(f'--> 构建 RKNN (FP16 不量化)')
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
        # 转换量化版本
        convert(onnx, quantize=True)
        # 转换不量化版本
        convert(onnx, quantize=False)
    print('\n全部转换完成!')
