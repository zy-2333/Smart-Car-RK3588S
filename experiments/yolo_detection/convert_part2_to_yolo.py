import os
import json
import cv2
import random
import shutil
import numpy as np
from pathlib import Path
from collections import Counter

# ========================================
# 将 part2 数据集转换为 YOLO 格式，并生成精简版本
# ========================================

# ========================================
# 修改区
# ========================================
INPUT_DIR = './datasets/part2'
OUTPUT_DIR = './datasets/part2_yolo'
OUTPUT_DIR_700 = './datasets/part2_yolo_700'

# part2 的类别（和 part1 合并后会重映射，这里先用原始名称）
CLASS_NAMES = ['human', 'car', 'coin']

TRAIN_RATIO = 0.85
VAL_RATIO = 0.15
RANDOM_SEED = 42

# 精简目标数量
TARGET_COUNT = 700

# ========================================
# 转换逻辑
# ========================================

def convert_bbox_to_yolo(x1, y1, x2, y2, img_w, img_h):
    x_center = (x1 + x2) / 2.0 / img_w
    y_center = (y1 + y2) / 2.0 / img_h
    w = (x2 - x1) / img_w
    h = (y2 - y1) / img_h
    return (max(0, min(1, x_center)),
            max(0, min(1, y_center)),
            max(0, min(1, w)),
            max(0, min(1, h)))


def collect_samples(input_dir, class_dict):
    """收集所有有效样本（有 json 且有标注的）"""
    json_files = sorted(Path(input_dir).glob('*.json'))
    samples = []
    skipped_empty = 0
    skipped_no_img = 0

    for jf in json_files:
        with open(jf, 'r', encoding='utf-8') as f:
            data = json.load(f)

        labels = data.get('labels', [])
        if not labels:
            skipped_empty += 1
            continue

        stem = jf.stem
        img_path = None
        for ext in ['.jpg', '.jpeg', '.png']:
            candidate = os.path.join(input_dir, stem + ext)
            if os.path.exists(candidate):
                img_path = candidate
                break
        if img_path is None:
            skipped_no_img += 1
            continue

        # 转换标注
        img = cv2.imread(img_path)
        if img is None:
            continue
        img_h, img_w = img.shape[:2]

        yolo_lines = []
        for label in labels:
            cls_name = label['name']
            if cls_name not in class_dict:
                continue
            cid = class_dict[cls_name]
            xc, yc, w, h = convert_bbox_to_yolo(
                label['x1'], label['y1'], label['x2'], label['y2'], img_w, img_h)
            if w > 0 and h > 0:
                yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {w:.6f} {h:.6f}")

        if not yolo_lines:
            skipped_empty += 1
            continue

        samples.append({
            'stem': stem,
            'img_path': img_path,
            'yolo_lines': yolo_lines,
            'num_objects': len(yolo_lines),
            'classes': [label['name'] for label in labels],
            'bboxes': [(label['x1'], label['y1'], label['x2'], label['y2']) for label in labels],
        })

    print(f"有效样本: {len(samples)}")
    print(f"跳过空标注: {skipped_empty}")
    print(f"跳过无图片: {skipped_no_img}")
    return samples


def write_split(samples, output_dir, split_name):
    """将样本写入指定 split"""
    img_dir = os.path.join(output_dir, 'images', split_name)
    lbl_dir = os.path.join(output_dir, 'labels', split_name)
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    for s in samples:
        shutil.copy2(s['img_path'], os.path.join(img_dir, os.path.basename(s['img_path'])))
        with open(os.path.join(lbl_dir, s['stem'] + '.txt'), 'w') as f:
            f.write('\n'.join(s['yolo_lines']))


def write_dataset_files(output_dir, class_names):
    """写 classes.txt 和 YAML"""
    classes_path = os.path.join(output_dir, 'labels', 'classes.txt')
    os.makedirs(os.path.dirname(classes_path), exist_ok=True)
    with open(classes_path, 'w', encoding='utf-8') as f:
        for name in class_names:
            f.write(name + '\n')

    yaml_path = os.path.join(output_dir, 'part2.yaml')
    yaml_content = f"""# Part2 YOLO dataset configuration
path: {os.path.abspath(output_dir)}
train: images/train
val: images/val

names:
"""
    for idx, name in enumerate(class_names):
        yaml_content += f"  {idx}: {name}\n"
    with open(yaml_path, 'w', encoding='utf-8') as f:
        f.write(yaml_content)
    print(f"已写入 {yaml_path}")


def split_and_save(samples, output_dir, class_names, val_ratio):
    """划分并保存：train 用全部数据，val 是子集"""
    random.shuffle(samples)
    n = len(samples)
    n_val = max(1, int(n * val_ratio))
    val_set = samples[:n_val]

    splits = {
        'train': samples,       # 全部数据
        'val': val_set,         # 子集
    }

    for split_name, split_samples in splits.items():
        write_split(split_samples, output_dir, split_name)
        print(f"  {split_name}: {len(split_samples)}")

    write_dataset_files(output_dir, class_names)


# ========================================
# 精简策略：基于帧间相似度的去重
# ========================================

def compute_image_hash(img_path, hash_size=16):
    """计算图片的感知哈希（pHash），用于快速比较相似度"""
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    img = cv2.resize(img, (hash_size + 1, hash_size))
    # 水平差分哈希
    diff = img[:, 1:] > img[:, :-1]
    return diff.flatten()


def hamming_distance(h1, h2):
    """两个哈希之间的汉明距离"""
    return np.sum(h1 != h2)


def select_diverse_samples(samples, target_count):
    """
    精简策略：
    1. 按文件名排序（= 按时间顺序，因为是视频抽帧）
    2. 计算每张图的差分哈希
    3. 遍历时，如果当前帧与已选帧的最小哈希距离 < 阈值，则跳过（太相似）
    4. 阈值从 0 开始逐步放宽，直到选够 target_count 张
    """
    # 按文件名排序（时间顺序）
    samples_sorted = sorted(samples, key=lambda s: s['stem'])

    # 计算哈希
    hashes = []
    for s in samples_sorted:
        h = compute_image_hash(s['img_path'])
        hashes.append(h)

    # 尝试不同的阈值
    for threshold in range(0, 100, 2):
        selected = []
        selected_hashes = []

        for i, s in enumerate(samples_sorted):
            if hashes[i] is None:
                continue
            # 检查与已选帧的最小距离
            if selected_hashes:
                min_dist = min(hamming_distance(hashes[i], sh) for sh in selected_hashes)
                if min_dist < threshold:
                    continue
            selected.append(s)
            selected_hashes.append(hashes[i])

        if len(selected) <= target_count:
            print(f"阈值={threshold}, 选出 {len(selected)} 张")
            return selected

    # 如果阈值遍完还没降到目标，直接均匀采样
    print(f"无法通过相似度降到 {target_count}，使用均匀采样")
    step = len(samples_sorted) // target_count
    return samples_sorted[::step][:target_count]


def analyze_and_report(samples):
    """分析并报告数据特征"""
    print("\n=== 数据分析 ===")

    # 类别分布
    class_counter = Counter()
    for s in samples:
        for c in s['classes']:
            class_counter[c] += 1
    print(f"类别分布: {dict(class_counter)}")

    # 每张图目标数分布
    obj_counter = Counter(s['num_objects'] for s in samples)
    print(f"目标数分布: {dict(sorted(obj_counter.items()))}")

    # 相邻帧相似度分析
    sorted_samples = sorted(samples, key=lambda s: s['stem'])
    similar_pairs = 0
    total_pairs = 0
    prev_hash = None
    for s in sorted_samples[:500]:  # 采样前500张分析
        h = compute_image_hash(s['img_path'])
        if h is not None and prev_hash is not None:
            dist = hamming_distance(prev_hash, h)
            if dist < 10:
                similar_pairs += 1
            total_pairs += 1
        prev_hash = h

    if total_pairs > 0:
        print(f"相邻帧相似度（前500张）: {similar_pairs}/{total_pairs} = {similar_pairs/total_pairs:.1%} 相似（距离<10）")


# ========================================
# 主程序
# ========================================

def main():
    random.seed(RANDOM_SEED)
    class_dict = {name: idx for idx, name in enumerate(CLASS_NAMES)}

    # 1. 收集有效样本
    print("=== 收集样本 ===")
    samples = collect_samples(INPUT_DIR, class_dict)

    # 2. 分析数据
    analyze_and_report(samples)

    # 3. 生成原版 YOLO 数据集（全量）
    print("\n=== 生成 YOLO 全量版 ===")
    split_and_save(samples, OUTPUT_DIR, CLASS_NAMES, VAL_RATIO)

    # 4. 精简并生成 700 版本
    print(f"\n=== 精简到 {TARGET_COUNT} ===")
    selected = select_diverse_samples(samples, TARGET_COUNT)
    print(f"精简后样本数: {len(selected)}")
    split_and_save(selected, OUTPUT_DIR_700, CLASS_NAMES, VAL_RATIO)

    print("\n全部完成！")


if __name__ == '__main__':
    main()
