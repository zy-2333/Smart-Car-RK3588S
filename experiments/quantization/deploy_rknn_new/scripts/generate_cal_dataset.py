"""
从训练集中随机采样图片，生成 RKNN INT8 量化校准数据集。

校准数据集的质量直接影响量化精度。建议：
- 数量：50-100 张（太少精度差，太多没意义）
- 来源：从训练集随机采样，覆盖所有类别
- 多样性：确保不同场景、不同目标大小都有覆盖

用法:
  python generate_cal_dataset.py
"""
import os
import random

# ========================================
# 修改区
# ========================================
# 训练集图片目录
TRAIN_IMAGE_DIR = '../../datasets/merged/images/train'

# 输出校准数据集文件
OUTPUT_FILE = '../cal_data/cal_dataset.txt'

# 采样数量
NUM_SAMPLES = 200

# 随机种子
RANDOM_SEED = 42


def main():
    random.seed(RANDOM_SEED)

    # 收集所有图片
    extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    images = []
    for f in os.listdir(TRAIN_IMAGE_DIR):
        if f.lower().endswith(extensions):
            images.append(os.path.join(TRAIN_IMAGE_DIR, f))

    print(f'训练集图片数: {len(images)}')

    # 随机采样
    n = min(NUM_SAMPLES, len(images))
    selected = random.sample(images, n)

    # 转为绝对路径
    selected = [os.path.abspath(p) for p in selected]

    # 写入
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    with open(OUTPUT_FILE, 'w') as f:
        for p in selected:
            f.write(p + '\n')

    print(f'已生成校准数据集: {OUTPUT_FILE} ({n} 张)')


if __name__ == '__main__':
    main()
