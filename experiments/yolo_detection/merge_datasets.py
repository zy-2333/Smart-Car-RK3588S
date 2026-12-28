import os
import shutil
import random
import cv2
from pathlib import Path

# ========================================
# 合并 part1_yolo 和 part2_yolo_700 为统一数据集
# 最终类别: human, car, coin, traffic_light, go_and_stop, speed, ban, door, stone
# ========================================

# ========================================
# 修改区
# ========================================
PART1_DIR = './datasets/part1_yolo'
PART2_DIR = './datasets/part2_yolo_700'
OUTPUT_DIR = './datasets/merged'

# 最终类别顺序（合并后的统一 class_id）
FINAL_CLASSES = ['human', 'car', 'coin', 'traffic_light', 'go_and_stop', 'speed', 'ban', 'door', 'stone']

# part1 原始类别 -> 最终 class_id 的映射
# part1 原始: 0:coin, 1:traffic_light, 2:go_and_stop, 3:speed, 4:ban, 5:door, 6:stone
PART1_ID_MAP = {0: 2, 1: 3, 2: 4, 3: 5, 4: 6, 5: 7, 6: 8}

# part2 原始类别 -> 最终 class_id 的映射
# part2 原始: 0:human, 1:car, 2:coin
PART2_ID_MAP = {0: 0, 1: 1, 2: 2}

VAL_RATIO = 0.15
RANDOM_SEED = 42

# 目标图片尺寸（宽, 高）。YOLO 标签是归一化坐标，缩放不影响标签。
# 设为 None 则不缩放，直接复制原图。
TARGET_SIZE = (1280, 960)


def remap_labels(label_path, id_map):
    """读取 YOLO 标签文件，重新映射 class_id"""
    lines = []
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            old_id = int(parts[0])
            new_id = id_map.get(old_id)
            if new_id is not None:
                parts[0] = str(new_id)
                lines.append(' '.join(parts))
    return lines


def collect_and_merge(src_dir, id_map, prefix=''):
    """收集一个数据集的所有样本，返回 [(stem, img_path, yolo_lines)]"""
    samples = []
    for split in ['train', 'val', 'test']:
        img_dir = os.path.join(src_dir, 'images', split)
        lbl_dir = os.path.join(src_dir, 'labels', split)
        if not os.path.exists(img_dir):
            continue
        for img_file in Path(img_dir).glob('*.jpg'):
            stem = img_file.stem
            label_file = os.path.join(lbl_dir, stem + '.txt')
            if not os.path.exists(label_file):
                continue
            lines = remap_labels(label_file, id_map)
            if not lines:
                continue
            # 加前缀避免两个数据集文件名冲突
            new_stem = prefix + stem if prefix else stem
            samples.append((new_stem, str(img_file), lines))
    return samples


def main():
    random.seed(RANDOM_SEED)

    # 收集两个数据集
    print("=== 收集 part1 ===")
    part1_samples = collect_and_merge(PART1_DIR, PART1_ID_MAP)
    print(f"  part1: {len(part1_samples)} 个样本")

    print("=== 收集 part2 ===")
    part2_samples = collect_and_merge(PART2_DIR, PART2_ID_MAP, prefix='p2_')
    print(f"  part2: {len(part2_samples)} 个样本")

    # 合并
    all_samples = part1_samples + part2_samples
    random.shuffle(all_samples)
    print(f"\n合并后总计: {len(all_samples)} 个样本")

    # 划分 train/val（train 用全部）
    n = len(all_samples)
    n_val = max(1, int(n * VAL_RATIO))
    val_set = set(range(n_val))

    # 创建输出目录
    for split in ['train', 'val']:
        os.makedirs(os.path.join(OUTPUT_DIR, 'images', split), exist_ok=True)
        os.makedirs(os.path.join(OUTPUT_DIR, 'labels', split), exist_ok=True)

    # 写入文件
    train_count = 0
    val_count = 0
    for i, (stem, img_path, yolo_lines) in enumerate(all_samples):
        # train 用全部数据
        dst_img = os.path.join(OUTPUT_DIR, 'images', 'train', stem + '.jpg')
        dst_lbl = os.path.join(OUTPUT_DIR, 'labels', 'train', stem + '.txt')
        if TARGET_SIZE:
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, TARGET_SIZE, interpolation=cv2.INTER_LINEAR)
                cv2.imwrite(dst_img, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                shutil.copy2(img_path, dst_img)
        else:
            shutil.copy2(img_path, dst_img)
        with open(dst_lbl, 'w') as f:
            f.write('\n'.join(yolo_lines))
        train_count += 1

        # val 是子集
        if i in val_set:
            dst_img_v = os.path.join(OUTPUT_DIR, 'images', 'val', stem + '.jpg')
            dst_lbl_v = os.path.join(OUTPUT_DIR, 'labels', 'val', stem + '.txt')
            if TARGET_SIZE:
                # 已经缩放过了，直接复制
                shutil.copy2(dst_img, dst_img_v)
            else:
                shutil.copy2(img_path, dst_img_v)
            with open(dst_lbl_v, 'w') as f:
                f.write('\n'.join(yolo_lines))
            val_count += 1

    print(f"train: {train_count}")
    print(f"val: {val_count}")

    # 写 classes.txt
    classes_path = os.path.join(OUTPUT_DIR, 'labels', 'classes.txt')
    with open(classes_path, 'w', encoding='utf-8') as f:
        for name in FINAL_CLASSES:
            f.write(name + '\n')
    print(f"已写入 {classes_path}")

    # 写 dataset YAML
    yaml_content = f"""# Merged dataset (part1 + part2)
path: {os.path.abspath(OUTPUT_DIR)}
train: images/train
val: images/val

names:
"""
    for idx, name in enumerate(FINAL_CLASSES):
        yaml_content += f"  {idx}: {name}\n"

    yaml_path = os.path.join(OUTPUT_DIR, 'merged.yaml')
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"已写入 {yaml_path}")

    print("\n合并完成！")


if __name__ == '__main__':
    main()
