#!/usr/bin/env python3
"""
测试PaddleOCR识别本地图片，结果保存到文件
"""
import os
from paddleocr import PaddleOCR

# 初始化OCR引擎
print("初始化PaddleOCR...")
ocr = PaddleOCR(use_angle_cls=False, lang='ch', show_log=False)

# 测试图片目录
image_dir = './images'
result_dir = './results'
os.makedirs(result_dir, exist_ok=True)

image_files = sorted([
    f for f in os.listdir(image_dir)
    if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp'))
])

print(f"\n找到 {len(image_files)} 张图片待测试")
print("=" * 70)

for img_file in image_files:
    img_path = os.path.join(image_dir, img_file)
    print(f"\n处理: {img_file}")

    # OCR识别
    result = ocr.ocr(img_path, cls=False)

    # 保存结果
    result_file = os.path.join(result_dir, f"{os.path.splitext(img_file)[0]}.txt")
    with open(result_file, 'w', encoding='utf-8') as f:
        if result and result[0]:
            for i, line in enumerate(result[0]):
                text = line[1][0]
                confidence = line[1][1]
                f.write(f"[{i+1}] ({confidence:.2%}) {text}\n")
            print(f"  -> 识别 {len(result[0])} 行，保存到 {result_file}")
        else:
            f.write("未识别到文字\n")
            print(f"  -> 未识别到文字")

print("\n" + "=" * 70)
print(f"完成! 结果保存在: {os.path.abspath(result_dir)}")
