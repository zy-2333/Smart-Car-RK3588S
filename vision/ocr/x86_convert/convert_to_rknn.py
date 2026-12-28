#!/usr/bin/env python3
"""
PaddleOCR模型转RKNN格式 (FP16，不量化)
- det输入: [1, 3, 480, 480]
- cls输入: [1, 3, 48, 192]
- rec输入: [1, 3, 48, 320]
"""
import os
import paddle2onnx
from rknn.api import RKNN

# 模型配置
MODELS = {
    'det': {
        'paddle_dir': './paddle_models/ch_PP-OCRv4_det_infer',
        'input_shape': [1, 3, 480, 480],
        'input_name': 'x',
    },
    'cls': {
        'paddle_dir': './paddle_models/ch_ppocr_mobile_v2.0_cls_infer',
        'input_shape': [1, 3, 48, 192],
        'input_name': 'x',
    },
    'rec': {
        'paddle_dir': './paddle_models/ch_PP-OCRv4_rec_infer',
        'input_shape': [1, 3, 48, 320],
        'input_name': 'x',
    },
}

def paddle_to_onnx(model_name, config, output_dir):
    """Paddle转ONNX（固定输入尺寸）"""
    paddle_dir = config['paddle_dir']
    onnx_file = os.path.join(output_dir, f'{model_name}.onnx')
    input_shape = config['input_shape']

    # 构建input_shape_dict
    input_shape_dict = {config['input_name']: input_shape}

    print(f"  Paddle -> ONNX: {onnx_file}")
    print(f"  输入形状: {input_shape_dict}")

    cmd = (
        f"paddle2onnx "
        f"--model_dir {paddle_dir} "
        f"--model_filename inference.pdmodel "
        f"--params_filename inference.pdiparams "
        f"--save_file {onnx_file} "
        f"--opset_version 11 "
        f"--input_shape_dict \"{input_shape_dict}\" "
        f"--enable_onnx_checker True"
    )

    ret = os.system(cmd)
    if ret != 0:
        print(f"  ✗ 转换失败!")
        return None
    print(f"  ✓ 转换成功")
    return onnx_file


def onnx_to_rknn(model_name, config, onnx_file, output_dir):
    """ONNX转RKNN（FP16，不量化）"""
    rknn_file = os.path.join(output_dir, f'{model_name}.rknn')
    input_shape = config['input_shape']

    print(f"  ONNX -> RKNN: {rknn_file}")

    rknn = RKNN(verbose=True)

    # 配置
    rknn.config(
        target_platform='rk3588',
        mean_values=[[123.675, 116.28, 103.53]],
        std_values=[[58.395, 57.12, 57.375]],
    )

    # 加载ONNX
    inputs = [config['input_name']]
    input_size_list = [input_shape]
    ret = rknn.load_onnx(model=onnx_file, inputs=inputs, input_size_list=input_size_list)
    if ret != 0:
        print(f"  ✗ 加载ONNX失败!")
        rknn.release()
        return None

    # 构建RKNN（不量化，FP16）
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        print(f"  ✗ 构建RKNN失败!")
        rknn.release()
        return None

    # 导出
    ret = rknn.export_rknn(rknn_file)
    if ret != 0:
        print(f"  ✗ 导出RKNN失败!")
        rknn.release()
        return None

    print(f"  ✓ 转换成功")
    rknn.release()
    return rknn_file


def main():
    onnx_dir = './onnx_models'
    rknn_dir = './rknn_models'
    os.makedirs(onnx_dir, exist_ok=True)
    os.makedirs(rknn_dir, exist_ok=True)

    print("=" * 60)
    print("PaddleOCR -> RKNN 转换 (FP16)")
    print("=" * 60)

    for model_name, config in MODELS.items():
        print(f"\n[{model_name}]")
        print("-" * 40)

        # Paddle -> ONNX
        onnx_file = paddle_to_onnx(model_name, config, onnx_dir)
        if not onnx_file:
            continue

        # ONNX -> RKNN
        rknn_file = onnx_to_rknn(model_name, config, onnx_file, rknn_dir)
        if rknn_file:
            print(f"  ✓ 完成: {rknn_file}")

    # 复制字典文件
    import shutil
    dict_src = '../orangepi_deploy/ppocr_keys_v1.txt'
    dict_dst = os.path.join(rknn_dir, 'ppocr_keys_v1.txt')
    if os.path.exists(dict_src):
        shutil.copy2(dict_src, dict_dst)
        print(f"\n✓ 字典文件已复制: {dict_dst}")

    print("\n" + "=" * 60)
    print("转换完成!")
    print("=" * 60)
    print(f"\n生成文件:")
    for f in os.listdir(rknn_dir):
        print(f"  - {rknn_dir}/{f}")


if __name__ == '__main__':
    main()
