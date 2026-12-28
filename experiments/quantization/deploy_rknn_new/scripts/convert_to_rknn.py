"""
ONNX -> RKNN INT8 量化脚本
在 Linux x86_64 上运行，需要先安装 rknn-toolkit2:
  pip install rknn-toolkit2

用法:
  python convert_to_rknn.py
"""
import os
from rknn.api import RKNN

# ========================================
# 修改区
# ========================================
# 输入 ONNX 模型列表
ONNX_MODELS = [
    '../models/best_n.onnx',
    '../models/best_s.onnx',
]

# 目标平台
TARGET_PLATFORM = 'rk3588'

# 校准数据集文件（每行一个图片路径）
CALIBRATION_DATASET = '../cal_data/cal_dataset.txt'

# 量化数据类型: v2.3.2 新格式，'w8a8' 表示 INT8 量化
QUANT_DTYPE = 'w8a8'

# 预处理参数（与训练时一致：RGB, /255）
MEAN_VALUES = [[0, 0, 0]]
STD_VALUES = [[255, 255, 255]]


def convert(onnx_path):
    """将 ONNX 转换为 INT8 RKNN"""
    rknn_path = onnx_path.replace('.onnx', '_int8.rknn')

    print(f'\n{"="*50}')
    print(f'转换: {onnx_path} -> {rknn_path}')
    print(f'{"="*50}')

    rknn = RKNN(verbose=True)

    # 配置
    print('--> 配置模型参数')
    rknn.config(
        mean_values=MEAN_VALUES,
        std_values=STD_VALUES,
        target_platform=TARGET_PLATFORM,
        quantized_dtype=QUANT_DTYPE,
    )

    # 加载 ONNX
    print(f'--> 加载 ONNX: {onnx_path}')
    ret = rknn.load_onnx(model=onnx_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        return False

    # 构建（INT8 量化）
    print(f'--> 构建 RKNN (INT8 量化, 校准数据: {CALIBRATION_DATASET})')
    ret = rknn.build(do_quantization=True, dataset=CALIBRATION_DATASET)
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
        convert(onnx)
    print('\n全部转换完成!')
