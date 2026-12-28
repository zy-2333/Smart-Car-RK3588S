import os
import cv2
import numpy as np
from pathlib import Path

# ========================================
# 可视化 YOLO 标注，用于人工检查
# 在图片上绘制边界框和类别名称，输出到 _check 目录
# ========================================

IMAGE_DIR = './datasets/part2_yolo_700/images/train'
LABEL_DIR = './datasets/part2_yolo_700/labels/train'
CLASSES_FILE = './datasets/part2_yolo_700/labels/classes.txt'
OUTPUT_DIR = './datasets/part2_yolo_700_check'

# 颜色表（BGR）
COLORS = [
    (0, 255, 0),    # green
    (0, 0, 255),    # red
    (255, 0, 0),    # blue
    (0, 255, 255),  # yellow
    (255, 255, 0),  # cyan
    (255, 0, 255),  # magenta
    (0, 165, 255),  # orange
]


def load_classes(path):
    with open(path, 'r', encoding='utf-8') as f:
        return [line.strip() for line in f if line.strip()]


def draw_yolo_label(img, label_path, class_names):
    h, w = img.shape[:2]
    if not os.path.exists(label_path):
        return img
    with open(label_path, 'r') as f:
        for line in f:
            parts = line.strip().split()
            if len(parts) < 5:
                continue
            cid = int(parts[0])
            xc, yc, bw, bh = map(float, parts[1:5])
            x1 = int((xc - bw / 2) * w)
            y1 = int((yc - bh / 2) * h)
            x2 = int((xc + bw / 2) * w)
            y2 = int((yc + bh / 2) * h)
            color = COLORS[cid % len(COLORS)]
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
            name = class_names[cid] if cid < len(class_names) else str(cid)
            cv2.putText(img, name, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


def main():
    class_names = load_classes(CLASSES_FILE)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    images = sorted(Path(IMAGE_DIR).glob('*.jpg'))
    print(f"共 {len(images)} 张图片")

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        label_path = os.path.join(LABEL_DIR, img_path.stem + '.txt')
        img = draw_yolo_label(img, label_path, class_names)
        cv2.imwrite(os.path.join(OUTPUT_DIR, img_path.name), img)

    print(f"已输出到 {OUTPUT_DIR}")


if __name__ == '__main__':
    main()
