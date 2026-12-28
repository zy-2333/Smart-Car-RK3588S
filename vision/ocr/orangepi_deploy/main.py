#!/usr/bin/env python3
"""
PaddleOCR RKNN 部署示例
"""
import sys
import os
import cv2
import time
import argparse
from ocr_rknn import PaddleOCR_RKNN


def test_image(ocr_engine, image_path, result_dir=None):
    """测试单张图片"""
    print(f"\n处理图片: {image_path}")

    # 读取图片
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误: 无法读取图片 {image_path}")
        return

    # OCR识别
    start_time = time.time()
    results = ocr_engine.ocr(image)
    elapsed = (time.time() - start_time) * 1000

    # 输出结果
    print(f"识别结果 (耗时: {elapsed:.1f}ms):")
    print("-" * 60)

    result_lines = []
    for i, result in enumerate(results):
        text = result['text']
        print(f"[{i+1}] {text}")
        result_lines.append(f"[{i+1}] {text}")

    print("-" * 60)

    # 保存结果到文件
    if result_dir:
        os.makedirs(result_dir, exist_ok=True)
        img_name = os.path.splitext(os.path.basename(image_path))[0]
        result_file = os.path.join(result_dir, f"{img_name}.txt")
        with open(result_file, 'w', encoding='utf-8') as f:
            f.write(f"识别结果 (耗时: {elapsed:.1f}ms):\n")
            f.write("-" * 60 + "\n")
            for line in result_lines:
                f.write(line + "\n")
            f.write("-" * 60 + "\n")
        print(f"结果已保存: {result_file}")

    return results


def main():
    parser = argparse.ArgumentParser(description='PaddleOCR RKNN推理')
    parser.add_argument('--model', type=str, default='./rknn_models',
                        help='RKNN模型目录')
    parser.add_argument('--image', type=str, default=None,
                        help='测试图片路径')
    parser.add_argument('--result_dir', type=str, default='./results',
                        help='结果保存目录')

    args = parser.parse_args()

    # 初始化OCR引擎
    print("=" * 60)
    print("PaddleOCR RKNN 初始化")
    print("=" * 60)

    ocr_engine = PaddleOCR_RKNN(args.model)

    try:
        if args.image:
            # 测试单张图片
            test_image(ocr_engine, args.image, args.result_dir)
        else:
            print("请指定 --image 参数")
            print("示例:")
            print("  python main.py --image test.jpg")
    finally:
        ocr_engine.release()


if __name__ == '__main__':
    main()
