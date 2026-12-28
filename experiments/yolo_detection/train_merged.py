import sys
sys.path.insert(0, 'ultralytics')
from ultralytics import YOLO
import os

# ========================================
# 在合并数据集上训练 yolov8n 和 yolov8s
# ========================================

DATASET_CONFIG = './datasets/merged/merged.yaml'
EPOCHS = 100
IMAGE_SIZE = 640
BATCH_SIZE = 16
WORKERS = 2
DEVICE = '0'

MODELS = [
    ('yolov8n.pt', 'merged_yolov8n'),
    ('yolov8s.pt', 'merged_yolov8s'),
]

if __name__ == '__main__':
    for model_path, exp_name in MODELS:
        print(f"\n{'='*50}")
        print(f"训练 {model_path} -> {exp_name}")
        print(f"{'='*50}\n")

        model = YOLO(model_path)
        model.train(
            data=DATASET_CONFIG,
            epochs=EPOCHS,
            imgsz=IMAGE_SIZE,
            batch=BATCH_SIZE,
            workers=WORKERS,
            device=DEVICE,
            name=exp_name,
        )
        print(f"\n{exp_name} 训练完成！")

    print("\n全部训练完成！")
