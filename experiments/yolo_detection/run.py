import os
import cv2
import time

# ========================================
# 文件功能说明
# 1. 加载 YOLO 模型并批量推理输入目录中的图片。
# 2. 将检测结果导出为 YOLO 标签 txt（归一化 xywh）。
# 3. 支持指定模型或自动选择最新训练结果。
# ========================================

# ========================================
# 修改区（请按需修改）
# ========================================
# 模型路径：设为 None 时自动从 RUNS_DETECT_DIR 中选择最新实验 best.pt
CUSTOM_MODEL_PATH = './runs/detect/zy_data_train/weights/best.pt'
# 训练结果目录（用于自动选择最新模型）
RUNS_DETECT_DIR = 'runs/detect'
# 自动选择时的权重相对路径
BEST_WEIGHTS_RELATIVE_PATH = os.path.join('weights', 'best.pt')

# 输入图片目录
INPUT_DIR = './20260421/images'
# 输出标签目录
OUTPUT_DIR = './20260421/labels'
# 推理置信度阈值
CONFIDENCE_THRESHOLD = 0.05

# 支持的输入图片格式
IMAGE_EXTENSIONS = ('.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff')
# 进度打印间隔（每处理多少张提示一次）
PROGRESS_INTERVAL = 50

def load_model(model_path):
    """
    加载 YOLOv8 模型
    """
    from ultralytics import YOLO
    
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    
    model = YOLO(model_path)
    return model

def process_images_with_yolo(model, input_dir, output_dir, conf_threshold=0.3):
    """
    使用 YOLO 模型处理图像目录中的所有图像，并保存检测结果为标签文件
    """
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取所有图像文件
    image_files = [f for f in os.listdir(input_dir) if f.lower().endswith(IMAGE_EXTENSIONS)]
    
    total_files = len(image_files)
    processed_count = 0
    
    print(f"🔍 开始处理 {total_files} 个图像文件...")
    
    for i, filename in enumerate(image_files):
        file_path = os.path.join(input_dir, filename)
        
        try:
            # 读取图像（不再提前验证，直接尝试读取）
            image = cv2.imread(file_path)
            if image is None:
                print(f"⚠️ 无法读取图像: {file_path}")
                continue
            
            # 运行 YOLOv8 检测
            results = model.predict(image, conf=conf_threshold, save=False)
            
            # 解析检测结果并生成标签
            labels = []
            for r in results:
                boxes = r.boxes
                if boxes is not None:
                    for box in boxes:
                        # 获取类别索引
                        cls = int(box.cls[0].item())
                        
                        # 获取边界框坐标
                        xyxy = box.xyxy[0].cpu().numpy()
                        
                        # 转换为相对坐标 (归一化)
                        h, w = image.shape[:2]
                        x_center = (xyxy[0] + xyxy[2]) / 2.0 / w
                        y_center = (xyxy[1] + xyxy[3]) / 2.0 / h
                        width = (xyxy[2] - xyxy[0]) / w
                        height = (xyxy[3] - xyxy[1]) / h
                        
                        # 添加到标签列表
                        labels.append(f"{cls} {x_center:.6f} {y_center:.6f} {width:.6f} {height:.6f}")
            
            # 生成标签文件
            label_filename = os.path.splitext(filename)[0] + '.txt'
            label_path = os.path.join(output_dir, label_filename)
            
            with open(label_path, 'w') as f:
                f.write('\n'.join(labels))
            
            processed_count += 1
            if processed_count % PROGRESS_INTERVAL == 0 or processed_count == 1:
                print(f"✅ 已处理: {processed_count}/{total_files} 文件 ({file_path})")
                
        except KeyboardInterrupt:
            print("\n❌ 用户中断处理")
            break
        except Exception as e:
            print(f"❌ 处理图像时出错 {file_path}: {str(e)}")
            continue
    
    print(f"✅ 完成处理！共处理 {processed_count} 个图像文件")

if __name__ == "__main__":
    # 如果指定了自定义模型路径，使用该路径
    if CUSTOM_MODEL_PATH:
        model_path = CUSTOM_MODEL_PATH
    else:
        # 自动查找最新的训练结果
        runs_dir = RUNS_DETECT_DIR
        if os.path.exists(runs_dir):
            # 获取所有训练结果目录，按创建时间排序
            exp_dirs = [d for d in os.listdir(runs_dir) if os.path.isdir(os.path.join(runs_dir, d))]
            if exp_dirs:
                latest_run = max(exp_dirs, key=lambda d: os.path.getctime(os.path.join(runs_dir, d)))
                model_path = os.path.join(runs_dir, latest_run, BEST_WEIGHTS_RELATIVE_PATH)
            else:
                raise ValueError("未找到训练结果目录")
        else:
            raise ValueError("未找到训练结果目录")
    
    print(f"📦 使用指定模型: {model_path}")
    
    # ============= 加载模型 =============
    model = load_model(model_path)
    print(f"✓ 成功加载模型: {model_path}")
    
    # 打印配置信息
    print("\n📊 配置信息:")
    print(f"   输入图片目录: {INPUT_DIR}")
    print(f"   输出结果目录: {OUTPUT_DIR}")
    print(f"   置信度阈值: {CONFIDENCE_THRESHOLD}")
    
    # ============= 处理图像 =============
    process_images_with_yolo(
        model,
        input_dir=INPUT_DIR,
        output_dir=OUTPUT_DIR,
        conf_threshold=CONFIDENCE_THRESHOLD
    )