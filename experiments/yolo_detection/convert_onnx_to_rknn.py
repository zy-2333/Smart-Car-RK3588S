import os
from rknn.api import RKNN

# ========================================
# 文件功能说明
# 1. 将 ONNX 模型转换为 RKNN 模型。
# 2. 支持选择目标芯片平台，并可选是否进行 INT8 量化。
# 3. 转换流程包含：配置 -> 加载 ONNX -> 构建 RKNN -> 导出 RKNN。
# ========================================

# ========================================
# 参数修改区
# ========================================
# 输入 ONNX 模型路径
ONNX_MODEL_PATH = './best.onnx'
# 输出 RKNN 模型路径
RKNN_MODEL_PATH = './best.rknn'

# 目标平台，可选如：'rk3566'、'rk3568'、'rk3588'
TARGET_PLATFORM = 'rk3588'
# 是否开启量化（True 需要校准数据集）
DO_QUANTIZATION = False
# 量化时使用的校准数据集路径
CALIBRATION_DATASET_PATH = './cal_dataset.txt'

# 预处理参数（通常按模型训练时预处理保持一致）
# 均值
MEAN_VALUES = [[0, 0, 0]]
# 标准差
STD_VALUES = [[255, 255, 255]]


def convert_onnx_to_rknn(
    onnx_model_path,
    rknn_model_path,
    platform=TARGET_PLATFORM,
    do_quantization=DO_QUANTIZATION,
    calibration_dataset_path=CALIBRATION_DATASET_PATH,
    mean_values=MEAN_VALUES,
    std_values=STD_VALUES,
):
    """
    将 ONNX 模型转换为 RKNN 模型
    
    :param onnx_model_path: 输入的 ONNX 模型路径
    :param rknn_model_path: 输出的 RKNN 模型路径
    :param platform: 目标平台 (如 'rk3566', 'rk3568', 'rk3588')
    :param do_quantization: 是否进行量化
    :return: 转换是否成功
    """
    
    # 检查输入模型是否存在
    if not os.path.exists(onnx_model_path):
        print(f'错误: ONNX 模型 {onnx_model_path} 不存在')
        return False

    # 初始化 RKNN 对象
    rknn = RKNN()
    
    print(f'--> 配置模型参数')
    # 根据 YOLOv8 模型的特点进行配置
    # 注意：这些参数可能需要根据您的具体模型训练参数进行调整
    rknn.config(
        mean_values=mean_values,      # 均值
        std_values=std_values,        # 标准差
        target_platform=platform      # 目标平台
    )

    print(f'--> 加载 ONNX 模型: {onnx_model_path}')
    ret = rknn.load_onnx(model=onnx_model_path)
    if ret != 0:
        print(f'加载模型失败! 错误代码: {ret}')
        return False

    print(f'--> 构建 RKNN 模型 (量化: {do_quantization})')
    if do_quantization:
        # 如果进行量化，需要提供校准数据集
        print('注意: 量化需要校准数据集，确保提供 cal_dataset.txt 文件')
        ret = rknn.build(do_quantization=True, dataset=calibration_dataset_path)
    else:
        ret = rknn.build(do_quantization=False)
    
    if ret != 0:
        print(f'构建模型失败! 错误代码: {ret}')
        return False

    print(f'--> 导出 RKNN 模型: {rknn_model_path}')
    ret = rknn.export_rknn(rknn_model_path)
    if ret != 0:
        print(f'导出 RKNN 模型失败! 错误代码: {ret}')
        return False

    print(f'转换完成! RKNN 模型已保存至: {rknn_model_path}')
    return True


if __name__ == '__main__':
    # 使用“修改区”中的路径配置
    onnx_model_path = ONNX_MODEL_PATH
    rknn_model_path = RKNN_MODEL_PATH
    
    # 检查 ONNX 模型是否存在
    if not os.path.exists(onnx_model_path):
        print(f'错误: 找不到 {onnx_model_path} 文件')
        print('请确保在当前目录下有 best.onnx 文件')
        exit(1)
    
    # 执行转换
    success = convert_onnx_to_rknn(
        onnx_model_path=onnx_model_path,
        rknn_model_path=rknn_model_path,
        platform=TARGET_PLATFORM,
        do_quantization=DO_QUANTIZATION,
        calibration_dataset_path=CALIBRATION_DATASET_PATH,
        mean_values=MEAN_VALUES,
        std_values=STD_VALUES,
    )
    
    if success:
        print('\n转换成功完成!')
        print(f'输出模型: {rknn_model_path}')
    else:
        print('\n转换失败!')
        print('请检查:')
        print('1. 是否已正确安装 RKNN Toolkit')
        print('2. 当前系统是否支持 RKNN 转换 (通常需要 Linux 环境)')
        print('3. ONNX 模型是否符合 RKNN 的要求')
        print('4. 如需量化，请确保提供了校准数据集 (cal_dataset.txt)')