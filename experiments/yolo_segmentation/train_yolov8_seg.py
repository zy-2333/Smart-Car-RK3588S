# YOLOv8分割模型训练脚本
# 用于训练yolov8s_seg模型，最终导出为.pt格式，为RK3588部署做准备

import os

# ========================= 可配置参数区 =========================
# 数据集路径
DATASET_PATH = "./datasets/100withtag_yolo_seg/dataset.yaml"

# 预训练模型路径
MODEL_TYPE = "./model/yolov8m-seg.pt"

# 训练参数
EPOCHS = 100              # 训练轮次
IMG_SIZE = 640            # 输入图像尺寸
BATCH_SIZE = 16           # 批次大小 (根据你的GPU显存调整)
DEVICE = "0"              # 训练设备，"0"表示GPU 0，"cpu"表示CPU，"[0,1]"表示多GPU

# 训练输出设置
PROJECT_NAME = "./runs/segment"        # 项目目录
MODEL_NAME = "road_yolov8m_seg"        # 实验名称

# 模型保存路径
OUTPUT_DIR = os.path.join(PROJECT_NAME, MODEL_NAME)  # 模型输出目录

# 其他训练参数
SAVE_PERIOD = 50          # 每多少epoch保存一次模型
SEED = 1234               # 随机种子
WORKERS = 2               # 数据加载线程数
PATIENCE = 100            # 早停参数，连续多少次没有提升就停止训练

# 学习率和其他超参数
LEARNING_RATE = 0.001     # 学习率
WEIGHT_DECAY = 0.0005     # 权重衰减
MOMENTUM = 0.937          # 动量参数
IOU_THRESHOLD = 0.7       # IOU阈值
CONF_THRESHOLD = 0.25     # 置信度阈值
EXPORT_ONNX = True        # 训练后导出ONNX
EXPORT_RKNN = False       # 默认关闭，建议按RK官方工具链从ONNX转RKNN
# =================================================================


import yaml
from ultralytics import YOLO


def check_dataset_yaml(dataset_path):
    """
    检查数据集配置文件是否存在以及格式是否正确
    """
    if not os.path.exists(dataset_path):
        raise FileNotFoundError(f"数据集配置文件不存在: {dataset_path}")
    
    with open(dataset_path, 'r', encoding='utf-8') as f:
        try:
            dataset_config = yaml.safe_load(f)
        except yaml.YAMLError as e:
            raise ValueError(f"数据集配置文件格式错误: {e}")
    
    required_keys = ['train', 'val', 'nc', 'names']
    for key in required_keys:
        if key not in dataset_config:
            raise ValueError(f"数据集配置文件缺少必要字段: {key}")
    
    print(f"数据集配置检查通过: {dataset_config}")
    return dataset_config


def train_model():
    """
    训练YOLOv8分割模型
    """
    print("="*60)
    print("开始YOLOv8分割模型训练")
    print(f"数据集路径: {DATASET_PATH}")
    print(f"模型类型: {MODEL_TYPE}")
    print(f"训练轮数: {EPOCHS}")
    print(f"输入图像尺寸: {IMG_SIZE}")
    print(f"批次大小: {BATCH_SIZE}")
    print("="*60)
    
    # 检查数据集配置文件
    check_dataset_yaml(DATASET_PATH)
    
    # 加载预训练模型
    print(f"正在加载预训练模型: {MODEL_TYPE}")
    model = YOLO(MODEL_TYPE)
    
    # 开始训练
    print("开始训练...")
    model.train(
        data=DATASET_PATH,        # 数据集配置文件路径
        epochs=EPOCHS,            # 训练轮数
        imgsz=IMG_SIZE,           # 输入图像尺寸
        batch=BATCH_SIZE,         # 批次大小
        device=DEVICE,            # 训练设备
        project=PROJECT_NAME,     # 项目名称
        name=MODEL_NAME,          # 实验名称
        save_period=SAVE_PERIOD,  # 保存周期
        seed=SEED,                # 随机种子
        workers=WORKERS,          # 数据加载线程数
        patience=PATIENCE,        # 早停参数
        
        # 训练参数
        lr0=LEARNING_RATE,        # 初始学习率
        weight_decay=WEIGHT_DECAY,# 权重衰减
        momentum=MOMENTUM,        # 动量
        box=7.5,                  # 框损失增益
        cls=0.5,                  # 分类损失增益
        dfl=1.5,                  # DFL损失增益
        iou=0.7,                  # IOU损失增益
        max_det=300,              # 最大检测数量
        amp=True,                 # 自动混合精度训练
        
        # 验证参数
        val=True,                 # 是否验证
        save=True,                # 是否保存最佳模型
        save_json=False,          # 是否保存JSON结果
        plots=True,               # 是否保存可视化图
        exist_ok=True,            # 是否覆盖已存在的实验
    )
    
    print("训练完成!")
    
    # 评估模型
    print("开始评估模型...")
    val_results = model.val()
    print(f"验证结果: {val_results}")
    
    # 导出最佳模型为ONNX格式（为后续RK3588部署做准备）
    if EXPORT_ONNX:
        print("正在导出模型为ONNX格式...")
        onnx_model_path = model.export(format='onnx', dynamic=True)
        print(f"ONNX模型已保存至: {onnx_model_path}")
    
    # 如果要部署到RK3588，还可以导出为RKNN格式
    if EXPORT_RKNN:
        print("正在导出模型为RKNN格式（用于RK3588部署）...")
        try:
            rknn_model_path = model.export(format='rknn', int8=True, imgsz=IMG_SIZE)
            print(f"RKNN模型已保存至: {rknn_model_path}")
        except Exception as e:
            print(f"导出RKNN模型失败: {e}")
            print("请确保已安装RKNN Toolkit")
    
    # 返回最佳模型路径
    best_model_path = os.path.join(OUTPUT_DIR, "weights", "best.pt")
    if os.path.exists(best_model_path):
        print(f"最佳模型已保存至: {best_model_path}")
        return best_model_path
    else:
        print("未找到最佳模型文件")
        return None


def validate_dataset_structure(dataset_root):
    """
    验证数据集结构是否符合YOLOv8分割的要求
    """
    required_dirs = [
        os.path.join(dataset_root, "images", "train"),
        os.path.join(dataset_root, "images", "val"),
        os.path.join(dataset_root, "labels", "train"),
        os.path.join(dataset_root, "labels", "val")
    ]
    
    for dir_path in required_dirs:
        if not os.path.exists(dir_path):
            print(f"警告: 目录不存在: {dir_path}")
            return False
    
    print("数据集结构检查通过")
    return True


def main():
    """
    主函数
    """
    print("YOLOv8分割模型训练程序")
    print("="*60)
    
    # 验证数据集结构
    dataset_dir = os.path.dirname(DATASET_PATH)
    if not validate_dataset_structure(dataset_dir):
        print("数据集结构不符合要求，请参考以下格式:")
        print("""
        dataset/
        ├── images/
        │   ├── train/
        │   └── val/
        ├── labels/
        │   ├── train/
        │   └── val/
        └── dataset.yaml
        """)
        return
    
    # 检查模型文件是否存在，如果不存在则下载
    if not os.path.exists(MODEL_TYPE):
        raise FileNotFoundError(f"模型文件不存在: {MODEL_TYPE}")
    
    # 开始训练
    try:
        best_model = train_model()
        if best_model:
            print(f"训练成功! 最佳模型保存在: {best_model}")
        else:
            print("训练完成，但未找到最佳模型")
    except Exception as e:
        print(f"训练过程中出现错误: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()