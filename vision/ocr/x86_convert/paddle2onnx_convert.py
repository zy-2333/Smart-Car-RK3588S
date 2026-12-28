#!/usr/bin/env python3
"""
PaddleOCR模型转ONNX格式
"""
import os
import sys

def convert_paddle_to_onnx(model_dir, output_dir):
    """将PaddlePaddle模型转换为ONNX格式"""
    import paddle2onnx

    os.makedirs(output_dir, exist_ok=True)

    models = {
        'det': os.path.join(model_dir, 'ch_PP-OCRv4_det_infer'),
        'cls': os.path.join(model_dir, 'ch_ppocr_mobile_v2.0_cls_infer'),
        'rec': os.path.join(model_dir, 'ch_PP-OCRv4_rec_infer'),
    }

    for name, model_path in models.items():
        print(f"\n{'='*50}")
        print(f"转换 {name} 模型...")
        print(f"{'='*50}")

        model_file = os.path.join(model_path, 'inference.pdmodel')
        params_file = os.path.join(model_path, 'inference.pdiparams')
        output_file = os.path.join(output_dir, f'{name}.onnx')

        if not os.path.exists(model_file):
            print(f"错误: 找不到模型文件 {model_file}")
            continue

        # 使用paddle2onnx转换
        cmd = (
            f"paddle2onnx "
            f"--model_dir {model_path} "
            f"--model_filename inference.pdmodel "
            f"--params_filename inference.pdiparams "
            f"--save_file {output_file} "
            f"--opset_version 11 "
            f"--enable_onnx_checker True"
        )

        print(f"执行命令: {cmd}")
        ret = os.system(cmd)

        if ret == 0:
            print(f"✓ {name} 转换成功: {output_file}")
        else:
            print(f"✗ {name} 转换失败!")

if __name__ == '__main__':
    model_dir = './paddle_models'
    output_dir = './onnx_models'

    if not os.path.exists(model_dir):
        print(f"错误: 模型目录不存在 {model_dir}")
        print("请先运行 download_models.sh 下载模型")
        sys.exit(1)

    convert_paddle_to_onnx(model_dir, output_dir)
