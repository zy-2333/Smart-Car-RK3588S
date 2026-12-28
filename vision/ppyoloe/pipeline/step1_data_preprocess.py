#!/usr/bin/env python3
"""
================================================================================
  Step 1: 数据集预处理
================================================================================
  功能:
    1. 删除无对应JSON标注的图片
    2. 将所有图片 resize 为统一尺寸 (letterbox方式: 保持宽高比+黑边填充)
    3. 自定义 JSON 格式 → COCO 格式转换
    4. 按分层抽样划分 训练集/验证集 (各类别均匀分布)

  输入: RAW_DATA_DIR 下的 .jpg + .json 文件
        JSON格式: {"labels": [{"name": "class", "x1": int, "y1": int, "x2": int, "y2": int},...]}
  输出: COCO_DIR 下的 train/ val/ annotations/ label_list.txt

  依赖: pip install pillow numpy scikit-learn
================================================================================
"""

import os, json, random, shutil
import numpy as np
from collections import Counter
from PIL import Image
from sklearn.model_selection import train_test_split

# ==============================================================================
#  >>> 参数修改区 <<<
# ==============================================================================

RAW_DATA_DIR   = "../data"            # 原始数据目录 (含 .jpg + .json)
OUTPUT_DIR     = "../data_coco"       # COCO格式输出目录
TARGET_SIZE    = 640                  # 图片目标尺寸 (letterbox, 正方形边长)
VAL_RATIO      = 0.15                 # 验证集比例
RANDOM_SEED    = 42                   # 随机种子 (保证可复现)
CLASS_NAMES    = [                    # 类别列表 (顺序=类别id, 0开始)
    "ban", "coin", "door", "go_and_stop",
    "speed", "stone", "traffif_light"
]
DELETE_NO_LABEL = True                # 是否删除无标注的图片

# ==============================================================================
#  以下是脚本逻辑，一般无需修改
# ==============================================================================

random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)


def delete_unannotated_images():
    """删除无对应JSON的JPG图片"""
    jpgs = set(f for f in os.listdir(RAW_DATA_DIR) if f.lower().endswith(('.jpg', '.jpeg', '.png')))
    jsons = set(f.replace('.json', '.jpg') for f in os.listdir(RAW_DATA_DIR) if f.endswith('.json'))
    orphans = jpgs - jsons
    if orphans:
        print(f"[INFO] 删除 {len(orphans)} 张无标注图片...")
        for f in orphans:
            os.remove(os.path.join(RAW_DATA_DIR, f))
    else:
        print("[INFO] 所有图片均有对应标注，无需删除")


def letterbox_resize(img_path, target_size):
    """
    Letterbox resize: 保持宽高比缩放，短边用黑边补齐
    返回: (resized_image, scale_ratio, pad_x, pad_y)
    """
    img = Image.open(img_path)
    orig_w, orig_h = img.size
    scale = target_size / max(orig_w, orig_h)
    new_w = int(orig_w * scale)
    new_h = int(orig_h * scale)

    resized = img.resize((new_w, new_h), Image.LANCZOS)
    canvas = Image.new('RGB', (target_size, target_size), (0, 0, 0))
    pad_x = (target_size - new_w) // 2
    pad_y = (target_size - new_h) // 2
    canvas.paste(resized, (pad_x, pad_y))

    return canvas, scale, pad_x, pad_y


def resize_all_images():
    """对所有图片做letterbox resize，同步更新JSON标注坐标"""
    jpgs = [f for f in os.listdir(RAW_DATA_DIR) if f.lower().endswith(('.jpg', '.jpeg'))]
    print(f"[INFO] Resize {len(jpgs)} 张图片到 {TARGET_SIZE}×{TARGET_SIZE}...")

    for i, fname in enumerate(jpgs):
        img_path = os.path.join(RAW_DATA_DIR, fname)
        json_path = img_path.rsplit('.', 1)[0] + '.json'

        # Resize image
        new_img, scale, pad_x, pad_y = letterbox_resize(img_path, TARGET_SIZE)
        new_img.save(img_path, quality=95)

        # Update annotation coordinates
        if os.path.exists(json_path):
            with open(json_path) as f:
                ann = json.load(f)
            for label in ann.get('labels', []):
                label['x1'] = int(label['x1'] * scale) + pad_x
                label['y1'] = int(label['y1'] * scale) + pad_y
                label['x2'] = int(label['x2'] * scale) + pad_x
                label['y2'] = int(label['y2'] * scale) + pad_y
            with open(json_path, 'w') as f:
                json.dump(ann, f)

        if (i + 1) % 100 == 0:
            print(f"  [{i+1}/{len(jpgs)}] 完成...")
    print(f"  Resize 完成: {len(jpgs)} 张")


def collect_data():
    """收集所有图片和标注信息"""
    images_info = []
    for fname in sorted(os.listdir(RAW_DATA_DIR)):
        if not fname.endswith('.json'):
            continue
        json_path = os.path.join(RAW_DATA_DIR, fname)
        img_name = fname.replace('.json', '.jpg')
        img_path = os.path.join(RAW_DATA_DIR, img_name)
        if not os.path.exists(img_path):
            continue

        labels = json.load(open(json_path)).get('labels', [])
        if not labels:
            continue

        images_info.append({
            'file_name': img_name,
            'labels': labels,
            'classes_in_img': set(l['name'] for l in labels)
        })

    print(f"[INFO] 共收集 {len(images_info)} 张有效标注图片")
    return images_info


def stratified_split(images_info):
    """
    多标签分层划分: 每张图片以其包含的"最稀有类别"为分层键，
    用 sklearn 的 stratify 确保各类别在训练/验证集中均匀分布
    """
    class_counts = Counter()
    for info in images_info:
        for cls in info['classes_in_img']:
            class_counts[cls] += 1

    # 对每张图片，找出全局出现次数最少的类别作为分层标签
    stratify_labels = []
    for info in images_info:
        rarest = min(info['classes_in_img'],
                     key=lambda c: class_counts.get(c, float('inf')))
        stratify_labels.append(rarest)

    indices = np.arange(len(images_info))
    train_idx, val_idx = train_test_split(
        indices, test_size=VAL_RATIO, random_state=RANDOM_SEED,
        stratify=stratify_labels
    )

    train_list = [images_info[i] for i in sorted(train_idx)]
    val_list   = [images_info[i] for i in sorted(val_idx)]
    return train_list, val_list


def print_split_stats(train_list, val_list):
    """打印划分统计"""
    print(f"\n{'='*55}")
    print(f"  训练集: {len(train_list)} 张 | 验证集: {len(val_list)} 张 | 总计: {len(train_list)+len(val_list)} 张")
    print(f"  {'类别':<16} {'总出现':>6} {'训练':>6} {'验证':>6} {'验证占比':>8}")
    print(f"  {'-'*42}")
    for cls in CLASS_NAMES:
        t = sum(1 for img in train_list if cls in img['classes_in_img'])
        v = sum(1 for img in val_list if cls in img['classes_in_img'])
        total = t + v
        ratio = f"{v/total*100:.1f}%" if total > 0 else "N/A"
        print(f"  {cls:<16} {total:>6} {t:>6} {v:>6} {ratio:>8}")
    print(f"{'='*55}\n")


def build_coco_json(image_list, class_to_id):
    """构建COCO格式JSON"""
    images, annotations = [], []
    ann_id = 1

    for img_id, info in enumerate(image_list, start=1):
        img_path = os.path.join(RAW_DATA_DIR, info['file_name'])
        try:
            with Image.open(img_path) as im:
                w, h = im.size
        except Exception:
            w, h = TARGET_SIZE, TARGET_SIZE

        images.append({
            'id': img_id, 'file_name': info['file_name'],
            'width': w, 'height': h
        })

        for label in info['labels']:
            cls = label['name']
            if cls not in class_to_id:
                continue
            x1, y1, x2, y2 = label['x1'], label['y1'], label['x2'], label['y2']
            annotations.append({
                'id': ann_id, 'image_id': img_id,
                'category_id': class_to_id[cls],
                'bbox': [x1, y1, x2 - x1, y2 - y1],
                'area': (x2 - x1) * (y2 - y1),
                'iscrowd': 0, 'segmentation': []
            })
            ann_id += 1

    categories = [{'id': cid, 'name': cname, 'supercategory': 'none'}
                  for cname, cid in class_to_id.items()]

    return {'images': images, 'annotations': annotations, 'categories': categories}


def main():
    print("=" * 60)
    print("  Step 1: 数据集预处理")
    print("=" * 60)

    # 1. 删除无标注图片
    if DELETE_NO_LABEL:
        delete_unannotated_images()

    # 2. Resize 图片
    resize_all_images()

    # 3. 收集数据
    images_info = collect_data()

    # 4. 分层划分
    print("[INFO] 分层划分训练/验证集...")
    train_list, val_list = stratified_split(images_info)
    print_split_stats(train_list, val_list)

    # 5. 构建COCO JSON
    class_to_id = {name: i for i, name in enumerate(CLASS_NAMES)}
    train_coco = build_coco_json(train_list, class_to_id)
    val_coco   = build_coco_json(val_list, class_to_id)

    # 6. 输出到磁盘
    if os.path.exists(OUTPUT_DIR):
        shutil.rmtree(OUTPUT_DIR)

    for sub in ['train', 'val', 'annotations']:
        os.makedirs(os.path.join(OUTPUT_DIR, sub))

    print("[INFO] 创建软链接...")
    for info in train_list:
        src = os.path.abspath(os.path.join(RAW_DATA_DIR, info['file_name']))
        dst = os.path.join(OUTPUT_DIR, 'train', info['file_name'])
        if not os.path.exists(dst):
            os.symlink(src, dst)

    for info in val_list:
        src = os.path.abspath(os.path.join(RAW_DATA_DIR, info['file_name']))
        dst = os.path.join(OUTPUT_DIR, 'val', info['file_name'])
        if not os.path.exists(dst):
            os.symlink(src, dst)

    with open(os.path.join(OUTPUT_DIR, 'annotations', 'train.json'), 'w') as f:
        json.dump(train_coco, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUTPUT_DIR, 'annotations', 'val.json'), 'w') as f:
        json.dump(val_coco, f, indent=2, ensure_ascii=False)
    with open(os.path.join(OUTPUT_DIR, 'label_list.txt'), 'w') as f:
        f.write('\n'.join(CLASS_NAMES) + '\n')

    print(f"\n{'='*60}")
    print(f"  ✅ 完成! 输出目录: {OUTPUT_DIR}")
    print(f"     训练集: {len(train_list)} 张, 验证集: {len(val_list)} 张")
    print(f"     类别数: {len(CLASS_NAMES)}")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
