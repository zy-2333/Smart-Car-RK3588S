import os
import json
import cv2
import random
import shutil
from pathlib import Path

# ========================================
# 将 part1 数据集（jpg+json）转换为 YOLO 格式
# JSON 格式: {"labels": [{"name": "class", "x1":.., "y1":.., "x2":.., "y2":..}]}
# ========================================

# ========================================
# 修改区
# ========================================
# 输入目录（包含 jpg + json 文件）
INPUT_DIR = './datasets/part1'

# 输出目录（YOLO 格式数据集）
OUTPUT_DIR = './datasets/part1_yolo'

# 类别列表（顺序决定 class_id）
CLASS_NAMES = ['coin', 'traffic_light', 'go_and_stop', 'speed', 'ban', 'door', 'stone']

# JSON 中的拼写错误映射（修正后的名称 -> 标准名称）
CLASS_NAME_MAP = {
    'traffif_light': 'traffic_light',
}

# train/val/test 划分比例
TRAIN_RATIO = 0.8
VAL_RATIO = 0.15
TEST_RATIO = 0.05

# 随机种子
RANDOM_SEED = 42

# ========================================
# 转换逻辑
# ========================================

def convert_bbox_to_yolo(x1, y1, x2, y2, img_w, img_h):
    """将像素坐标转为 YOLO 归一化坐标"""
    x_center = (x1 + x2) / 2.0 / img_w
    y_center = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    # 裁剪到 [0, 1]
    x_center = max(0, min(1, x_center))
    y_center = max(0, min(1, y_center))
    w = max(0, min(1, w))
    h = max(0, min(1, h))
    return x_center, y_center, w, h


def process_one(json_path, class_dict):
    """处理一个 json 文件，返回 (image_filename, yolo_lines) 或 None"""
    with open(json_path, 'r', encoding='utf-8') as f:
        data = json.load(f)

    # 找对应的图片
    stem = Path(json_path).stem
    img_path = None
    for ext in ['.jpg', '.jpeg', '.png', '.JPG', '.JPEG', '.PNG']:
        candidate = os.path.join(os.path.dirname(json_path), stem + ext)
        if os.path.exists(candidate):
            img_path = candidate
            break
    if img_path is None:
        print(f"警告: 找不到 {stem} 的图片，跳过")
        return None

    # 读取图片尺寸
    img = cv2.imread(img_path)
    if img is None:
        print(f"警告: 无法读取图片 {img_path}，跳过")
        return None
    img_h, img_w = img.shape[:2]

    # 转换标注
    yolo_lines = []
    skipped = []
    for label in data.get('labels', []):
        raw_name = label['name']
        # 修正拼写错误
        class_name = CLASS_NAME_MAP.get(raw_name, raw_name)
        if class_name not in class_dict:
            skipped.append(raw_name)
            continue
        class_id = class_dict[class_name]
        x1, y1, x2, y2 = label['x1'], label['y1'], label['x2'], label['y2']
        xc, yc, w, h = convert_bbox_to_yolo(x1, y1, x2, y2, img_w, img_h)
        if w > 0 and h > 0:
            yolo_lines.append(f"{class_id} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

    if skipped:
        print(f"  {stem}: 跳过未知类别 {set(skipped)}")

    return stem, yolo_lines


def main():
    random.seed(RANDOM_SEED)

    class_dict = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    # 创建输出目录结构
    for split in ['train', 'val', 'test']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    # 收集所有 json 文件
    json_files = sorted(Path(INPUT_DIR).glob('*.json'))
    print(f"找到 {len(json_files)} 个标注文件")

    # 处理所有样本
    samples = []  # (stem, yolo_lines, img_path)
    for jf in json_files:
        result = process_one(str(jf), class_dict)
        if result is None:
            continue
        stem, yolo_lines = result
        # 找图片路径
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png']:
            candidate = os.path.join(INPUT_DIR, stem + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
        if img_path:
            samples.append((stem, yolo_lines, img_path))

    print(f"成功处理 {len(samples)} 个样本")

    # 随机打乱并划分
    # train 用全部数据，val 和 test 是 train 的子集（有重叠）
    random.shuffle(samples)
    n = len(samples)
    n_val = max(1, int(n * VAL_RATIO))
    n_test = max(1, int(n * TEST_RATIO))
    val_set = samples[:n_val]
    test_set = samples[n_val:n_val + n_test]

    splits = {
        'train': samples,       # 全部数据
        'val': val_set,         # 子集
        'test': test_set,       # 子集
    }

    # 复制文件并写入标签
    for split, items in splits.items():
        for stem, yolo_lines, img_path in items:
            # 复制图片
            dst_img = os.path.join(OUTPUT_DIR, 'images', split, os.path.basename(img_path))
            shutil.copy2(img_path, dst_img)
            # 写标签
            dst_label = os.path.join(OUTPUT_DIR, 'labels', split, stem + '.txt')
            with open(dst_label, 'w') as f:
                f.write('\n'.join(yolo_lines))
        print(f"{split}: {len(items)} 个样本")

    # 写 classes.txt
    classes_path = os.path.join(OUTPUT_DIR, 'labels', 'classes.txt')
    with open(classes_path, 'w', encoding='utf-8') as f:
        for name in CLASS_NAMES:
            f.write(name + '\n')
    print(f"已写入 {classes_path}")

    # 写 dataset YAML
    yaml_content = f"""# Part1 YOLO dataset configuration
path: {os.path.abspath(OUTPUT_DIR)}
train: images/train
val: images/val
test: images/test

names:
"""
    for idx, name in enumerate(CLASS_NAMES):
        yaml_content += f"  {idx}: {name}\n"

    yaml_path = os.path.join(OUTPUT_DIR, 'part1.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"已写入 {yaml_path}")

    print("\n转换完成！")


if __name__ == '__main__':
    main()
