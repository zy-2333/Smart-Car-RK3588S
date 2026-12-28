import sys
sys.path.insert(0, 'ultralytics')
from ultralytics import YOLO

# ========================================
# 文件功能说明
# 1. 加载预训练 YOLO 模型并执行训练。
# 2. 通过数据集配置文件与训练超参数控制训练过程。
# 3. 输出训练结果并保存到指定实验名称目录。
# ========================================

# ========================================
# 修改区（请按需修改）
# ========================================
# 预训练模型路径
MODEL_PATH = 'yolov8s.pt'
# 数据集配置文件路径
DATASET_CONFIG = './datasets/zy_data.yaml'
# 训练轮数
EPOCHS = 100
# 输入图像尺寸
IMAGE_SIZE = 640
# 批大小
BATCH_SIZE = 16
# 数据加载工作进程数
WORKERS = 6
# 训练设备（如 '0'、'cpu'）
DEVICE = '0'
# 实验名称
EXPERIMENT_NAME = 'zy_data_train'

if __name__ == '__main__':
    # 加载模型
    model = YOLO(MODEL_PATH)

    # 训练模型
    train_results = model.train(
        # data='road_sign.yaml',  # 数据集配置文件路径
        data=DATASET_CONFIG,
        epochs=EPOCHS,
        imgsz=IMAGE_SIZE,
        batch=BATCH_SIZE,
        workers=WORKERS,
        device=DEVICE,
        name=EXPERIMENT_NAME
    )

    print("训练完成！")