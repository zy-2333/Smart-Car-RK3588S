#!/usr/bin/env python3
"""
ONNX模型转RKNN格式 (RK3588S)
"""
import os
import sys
import numpy as np
from rknn.api import RKNN

# 模型配置
MODEL_CONFIG = {
    'det': {
        'input_size': [640, 640],
        'mean_values': [[123.675, 116.28, 103.53]],
        'std_values': [[58.395, 57.12, 57.375]],
    },
    'cls': {
        'input_size': [48, 192],
        'mean_values': [[127.5, 127.5, 127.5]],
        'std_values': [[127.5, 127.5, 127.5]],
    },
    'rec': {
        'input_size': [48, 320],
        'mean_values': [[127.5, 127.5, 127.5]],
        'std_values': [[127.5, 127.5, 127.5]],
    },
}

def create_dataset_txt(output_dir, model_name, num_samples=100):
    """创建量化校准数据集"""
    config = MODEL_CONFIG[model_name]
    h, w = config['input_size']

    dataset_dir = os.path.join(output_dir, f'{model_name}_calib')
    os.makedirs(dataset_dir, exist_ok=True)

    dataset_file = os.path.join(output_dir, f'{model_name}_dataset.txt')

    # 生成随机校准数据 (NCHW格式)
    with open(dataset_file, 'w') as f:
        for i in range(num_samples):
            # 生成随机图片数据 (1, 3, H, W)
            img = np.random.randint(0, 255, (1, 3, h, w), dtype=np.uint8)
            img_path = os.path.join(dataset_dir, f'calib_{i:04d}.npy')
            np.save(img_path, img)
            f.write(os.path.abspath(img_path) + '\n')

    return os.path.abspath(dataset_file)


def convert_onnx_to_rknn(onnx_dir, output_dir):
    """将ONNX模型转换为RKNN格式"""
    os.makedirs(output_dir, exist_ok=True)

    for model_name, config in MODEL_CONFIG.items():
        print(f"\n{'='*50}")
        print(f"转换 {model_name} 模型到RKNN...")
        print(f"{'='*50}")

        onnx_file = os.path.join(onnx_dir, f'{model_name}.onnx')
        rknn_file = os.path.join(output_dir, f'{model_name}.rknn')

        if not os.path.exists(onnx_file):
            print(f"错误: 找不到ONNX文件 {onnx_file}")
            continue

        # 创建RKNN对象
        rknn = RKNN(verbose=True)

        # 配置模型
        print("配置模型参数...")
        rknn.config(
            mean_values=config['mean_values'],
            std_values=config['std_values'],
            target_platform='rk3588',
            quantized_dtype='asymmetric_quantized-8',
            optimization_level=3,
        )

        # 加载ONNX模型 (指定固定输入尺寸)
        print(f"加载ONNX模型: {onnx_file}")
        h, w = config['input_size']
        inputs = ['x']
        input_size_list = [[1, 3, h, w]]
        ret = rknn.load_onnx(model=onnx_file, inputs=inputs, input_size_list=input_size_list)
        if ret != 0:
            print(f'加载模型失败! ret={ret}')
            rknn.release()
            continue

        # 创建量化数据集
        print("创建量化校准数据集...")
        dataset_file = create_dataset_txt(output_dir, model_name, num_samples=50)

        # 构建RKNN模型 (带量化)
        print("构建RKNN模型 (量化中)...")
        ret = rknn.build(
            do_quantization=True,
            dataset=dataset_file,
        )
        if ret != 0:
            print(f'构建模型失败! ret={ret}')
            rknn.release()
            continue

        # 导出RKNN模型
        print(f"导出RKNN模型: {rknn_file}")
        ret = rknn.export_rknn(rknn_file)
        if ret != 0:
            print(f'导出RKNN模型失败! ret={ret}')
        else:
            print(f'✓ {model_name} 转换成功: {rknn_file}')

        # 释放资源
        rknn.release()

    # 复制字典文件
    import shutil
    dict_src = '../orangepi_deploy/ppocr_keys_v1.txt'
    dict_dst = os.path.join(output_dir, 'ppocr_keys_v1.txt')
    if os.path.exists(dict_src) and not os.path.exists(dict_dst):
        shutil.copy2(dict_src, dict_dst)
        print(f"✓ 字典文件已复制: {dict_dst}")

    print(f"\n{'='*50}")
    print("所有模型转换完成!")
    print(f"{'='*50}")


if __name__ == '__main__':
    onnx_dir = './onnx_models'
    output_dir = './rknn_models'

    if not os.path.exists(onnx_dir):
        print(f"错误: ONNX模型目录不存在 {onnx_dir}")
        print("请先运行 paddle2onnx_convert.py 转换ONNX模型")
        sys.exit(1)

    convert_onnx_to_rknn(onnx_dir, output_dir)
