#!/usr/bin/env python3
"""
将自定义JSON标注格式转换为COCO格式，并按85%/15%分层划分训练/验证集。

输入格式: {"labels": [{"name": "coin", "x1": 4408, "y1": 2400, "x2": 4675, "y2": 2691}, ...]}
输出格式: COCO JSON (train.json, val.json)

分层策略 (多标签数据):
  使用"最稀有类别"法——每张图片用其包含的、全局出现次数最少的类别作为分层标签。
  这样用sklearn的train_test_split(stratify=...)可以确保各类别均匀分布。
  因为多标签图片不可直接按单标签分层，此方法最大程度保护稀有类别的分布。
"""

import os
import json
import random
import shutil
import numpy as np
from collections import Counter
from pathlib import Path
from PIL import Image

# ========== 配置 ==========
DATA_DIR = str(Path(__file__).resolve().parents[1] / "data")
OUTPUT_DIR = str(Path(__file__).resolve().parents[1] / "data_coco")
VAL_RATIO = 0.15
RANDOM_SEED = 42

CLASS_NAMES = ["ban", "coin", "door", "go_and_stop", "speed", "stone", "traffif_light"]
# =========================

random.seed(RANDOM_SEED)


def parse_json(json_path):
    """解析单个JSON文件，返回标注列表"""
    with open(json_path, 'r') as f:
        data = json.load(f)
    return data.get('labels', [])


def collect_all_data():
    """收集所有图片和标注信息"""
    images_info = []
    for fname in sorted(os.listdir(DATA_DIR)):
        if not fname.endswith('.json'):
            continue
        json_path = os.path.join(DATA_DIR, fname)
        img_name = fname.replace('.json', '.jpg')
        img_path = os.path.join(DATA_DIR, img_name)
        if not os.path.exists(img_path):
            print(f"  [WARN] Image not found: {img_name}, skip")
            continue

        labels = parse_json(json_path)
        if not labels:
            continue

        images_info.append({
            'file_name': img_name,
            'json_name': fname,
            'labels': labels,
            'classes_in_img': set(l['name'] for l in labels)
        })

    print(f"  找到 {len(images_info)} 张标注图片")
    return images_info


def stratified_split(images_info):
    """
    多标签分层划分: 每张图片用"最稀有类别"作为分层键。

    原理: 对每张图片，找出它包含的、全局出现次数最少的类别，
    以此类别作为该图片的分层标签。然后用 sklearn train_test_split
    的 stratify 参数确保各类别图片按 85/15 均匀分布。

    这样做可以最大程度保护稀有类别（如 go_and_stop 仅63张，speed 66张）
    在训练集和验证集中都有合理比例。
    """
    from sklearn.model_selection import train_test_split

    # 统计每个类别的全局出现次数
    class_counts = Counter()
    for info in images_info:
        for cls in info['classes_in_img']:
            class_counts[cls] += 1

    # 为每张图片分配"最稀有类别"作为分层标签
    stratify_labels = []
    for info in images_info:
        classes = info['classes_in_img']
        # 找出全局出现次数最少的类别
        rarest = min(classes, key=lambda c: class_counts.get(c, 0))
        stratify_labels.append(rarest)

    # 用 sklearn 分层划分
    indices = np.arange(len(images_info))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=VAL_RATIO,
        random_state=RANDOM_SEED,
        stratify=stratify_labels
    )

    train_list = [images_info[i] for i in sorted(train_idx)]
    val_list = [images_info[i] for i in sorted(val_idx)]

    return train_list, val_list


def build_coco_json(image_list, class_name_to_id):
    """构建COCO格式的标注JSON"""
    images = []
    annotations = []
    ann_id = 1

    for img_id, info in enumerate(image_list, start=1):
        img_name = info['file_name']
        img_path = os.path.join(DATA_DIR, img_name)

        # 读取实际图片尺寸
        try:
            with Image.open(img_path) as img:
                width, height = img.size
        except Exception:
            # fallback: 假设图片尺寸
            width, height = 4096, 3000

        images.append({
            'id': img_id,
            'file_name': img_name,
            'width': width,
            'height': height
        })

        for label in info['labels']:
            cls_name = label['name']
            if cls_name not in class_name_to_id:
                print(f"  [WARN] Unknown class: {cls_name} in {img_name}, skip")
                continue

            x1, y1, x2, y2 = label['x1'], label['y1'], label['x2'], label['y2']
            bbox_w = x2 - x1
            bbox_h = y2 - y1

            # COCO bbox格式: [x, y, width, height]
            annotations.append({
                'id': ann_id,
                'image_id': img_id,
                'category_id': class_name_to_id[cls_name],
                'bbox': [x1, y1, bbox_w, bbox_h],
                'area': bbox_w * bbox_h,
                'iscrowd': 0,
                'segmentation': []
            })
            ann_id += 1

    categories = [
        {'id': cid, 'name': cname, 'supercategory': 'none'}
        for cname, cid in class_name_to_id.items()
    ]

    coco = {
        'images': images,
        'annotations': annotations,
        'categories': categories
    }
    return coco


def print_split_stats(train_list, val_list):
    """打印划分统计信息"""
    print("\n  ====== 划分统计 ======")
    print(f"  训练集: {len(train_list)} 张")
    print(f"  验证集: {len(val_list)} 张")
    total = len(train_list) + len(val_list)
    print(f"  总计:   {total} 张")

    print("\n  ------ 各类别分布 ------")
    print(f"  {'类别':<16} {'总出现':>6} {'训练':>6} {'验证':>6} {'验证占比':>8}")
    for cls in CLASS_NAMES:
        in_train = sum(1 for img in train_list if cls in img['classes_in_img'])
        in_val = sum(1 for img in val_list if cls in img['classes_in_img'])
        total_cls = in_train + in_val
        ratio = f"{in_val/total_cls*100:.1f}%" if total_cls > 0 else "N/A"
        print(f"  {cls:<16} {total_cls:>6} {in_train:>6} {in_val:>6} {ratio:>8}")

    # 统计标注框总数
    train_bboxes = sum(len(img['labels']) for img in train_list)
    val_bboxes = sum(len(img['labels']) for img in val_list)
    print(f"\n  标注框总数: 训练={train_bboxes}, 验证={val_bboxes}")


def main():
    print("=" * 60)
    print("  PPyoloe 数据格式转换 + 分层划分")
    print("=" * 60)

    # 1. 收集数据
    print("\n[1/4] 收集标注数据...")
    images_info = collect_all_data()

    # 2. 分层划分
    print("\n[2/4] 分层划分训练/验证集 (比例 {:.0f}/{:.0f})...".format(
        (1 - VAL_RATIO) * 100, VAL_RATIO * 100))
    train_list, val_list = stratified_split(images_info)

    # 3. 打印统计
    class_name_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}
    print_split_stats(train_list, val_list)

    # 4. 生成COCO JSON
    print("\n[3/4] 生成COCO格式标注文件...")
    train_coco = build_coco_json(train_list, class_name_to_id)
    val_coco = build_coco_json(val_list, class_name_to_id)

    # 5. 创建目录结构和保存
    print("\n[4/4] 创建目录结构...")

    # 清空旧目录
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    train_img_dir = os.path.join(OUTPUT_DIR, 'train')
    val_img_dir = os.path.join(OUTPUT_DIR, 'val')
    ann_dir = os.path.join(OUTPUT_DIR, 'annotations')
    os.makedirs(train_img_dir)
    os.makedirs(val_img_dir)
    os.makedirs(ann_dir)

    # 软链接图片（节省磁盘空间）
    print("  创建软链接 (train/)...")
    for info in train_list:
        src = os.path.join(DATA_DIR, info['file_name'])
        dst = os.path.join(train_img_dir, info['file_name'])
        os.symlink(os.path.abspath(src), dst)

    print("  创建软链接 (val/)...")
    for info in val_list:
        src = os.path.join(DATA_DIR, info['file_name'])
        dst = os.path.join(val_img_dir, info['file_name'])
        os.symlink(os.path.abspath(src), dst)

    # 保存JSON
    train_json_path = os.path.join(ann_dir, 'train.json')
    val_json_path = os.path.join(ann_dir, 'val.json')

    with open(train_json_path, 'w') as f:
        json.dump(train_coco, f, indent=2, ensure_ascii=False)
    print(f"  保存: {train_json_path}")

    with open(val_json_path, 'w') as f:
        json.dump(val_coco, f, indent=2, ensure_ascii=False)
    print(f"  保存: {val_json_path}")

    # 保存类别标签文件
    label_path = os.path.join(OUTPUT_DIR, 'label_list.txt')
    with open(label_path, 'w') as f:
        for cls in CLASS_NAMES:
            f.write(cls + '\n')
    print(f"  保存: {label_path}")

    print("\n" + "=" * 60)
    print("  转换完成!")
    print(f"  输出目录: {OUTPUT_DIR}")
    print("=" * 60)


if __name__ == '__main__':
    main()
