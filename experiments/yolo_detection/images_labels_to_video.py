import os
import cv2
import glob
import numpy as np
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

# ========================================
# 文件功能说明
# 1. 读取图像目录和对应 YOLO 标签目录，逐帧绘制检测框与类别名称。
# 2. 将标注后的图像序列编码为视频文件。
# 3. 支持自定义帧率、输出分辨率、字体、颜色及视频编码参数。
# ========================================

# ========================================
# 修改区（请按需修改）
# ========================================
# 输入图像文件夹路径
IMAGE_FOLDER = './20260421/images'

# 输入标签文件夹路径（YOLO格式，.txt文件）
LABEL_FOLDER = './20260421/labels'

# 输出视频路径
OUTPUT_VIDEO = './20260421/1.mp4'

# 类名文件路径 (classes.txt)
CLASSES_FILE = './20260421/labels/classes.txt'

# 置信度文件夹路径（可选，格式为 .conf 文件，每行一个置信度值）
# 如果为 None，则使用 CONFIDENCE_VALUE
CONFIDENCE_FOLDER = None

# 固定置信度值（当 CONFIDENCE_FOLDER 为 None 时使用）
CONFIDENCE_VALUE = 0.95

# 是否在视频中显示置信度
SHOW_CONFIDENCE = True

# 视频帧率 (fps)
FPS = 30

# 视频宽度和高度（如果为 None 则使用第一张图片的尺寸）
VIDEO_WIDTH = None
VIDEO_HEIGHT = None

# 图像文件匹配模式（支持小写和大写后缀）
IMAGE_GLOB_PATTERNS = ('*.jpg', '*.jpeg', '*.png', '*.bmp', '*.gif')

# 检测框线宽
BOX_THICKNESS = 2
# 检测框颜色（BGR）
BOX_COLOR = (255, 0, 0)
# 文字颜色（RGB，PIL）
TEXT_COLOR = (255, 255, 255)
# 文字背景颜色（RGB，PIL）
TEXT_BG_COLOR = (255, 0, 0)

# 标签文字布局参数
FONT_SIZE = 16
TEXT_MARGIN_X = 2
TEXT_MARGIN_Y = 2
LABEL_BG_PAD_X = 4
LABEL_BG_PAD_Y = 4
LABEL_OFFSET_Y = 8

# 字体路径候选列表（按顺序尝试）
FONT_PATHS = [
    'C:\\Windows\\Fonts\\SimHei.ttf',
    'C:\\Windows\\Fonts\\Arial.ttf',
    '/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',
]

# 未命中类别名称映射时使用的默认名称模板
DEFAULT_CLASS_NAME_TEMPLATE = 'coin'

# 视频编码器（fourcc）
VIDEO_CODEC = 'mp4v'


# ============= 辅助函数 =============

def load_classes(classes_file):
    """
    从classes.txt文件加载类名
    
    参数:
        classes_file: classes.txt文件路径
    
    返回:
        类名字典 {class_id: class_name}
    """
    class_names = {}
    
    if not os.path.exists(classes_file):
        print(f"⚠ 警告: classes.txt不存在: {classes_file}")
        return class_names
    
    try:
        with open(classes_file, 'r', encoding='utf-8') as f:
            for idx, line in enumerate(f):
                class_name = line.strip()
                if class_name:
                    class_names[idx] = class_name
        print(f"✓ 成功加载 {len(class_names)} 个类: {classes_file}")
    except Exception as e:
        print(f"✗ 加载classes.txt失败: {e}")
    
    return class_names


def load_yolo_labels(label_file, image_shape):
    """
    加载YOLO格式的标签文件
    
    参数:
        label_file: 标签文件路径
        image_shape: 图像形状 (height, width, channels)
    
    返回:
        检测框的列表，每个框包含: (x1, y1, x2, y2, class_id, confidence)
    """
    boxes = []
    
    if not os.path.exists(label_file):
        return boxes
    
    height, width = image_shape[:2]
    
    with open(label_file, 'r') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            
            parts = line.split()
            if len(parts) < 5:
                continue
            
            class_id = int(parts[0])
            x_center = float(parts[1])
            y_center = float(parts[2])
            box_width = float(parts[3])
            box_height = float(parts[4])
            
            # 转换标准化坐标为像素坐标
            x1 = int((x_center - box_width / 2) * width)
            y1 = int((y_center - box_height / 2) * height)
            x2 = int((x_center + box_width / 2) * width)
            y2 = int((y_center + box_height / 2) * height)
            
            # 限制在图像范围内
            x1 = max(0, min(x1, width - 1))
            y1 = max(0, min(y1, height - 1))
            x2 = max(0, min(x2, width - 1))
            y2 = max(0, min(y2, height - 1))
            
            boxes.append({
                'x1': x1,
                'y1': y1,
                'x2': x2,
                'y2': y2,
                'class_id': class_id,
                #'confidence': 1.0
            })
    
    return boxes


def draw_boxes_on_frame(frame, boxes, class_names_dict, thickness=BOX_THICKNESS):
    """
    在图像上绘制检测框
    
    参数:
        frame: 输入图像
        boxes: 检测框列表
        class_names_dict: 类名字典
        thickness: 线条宽度
    
    返回:
        标注后的图像
    """
    annotated_frame = frame.copy()
    
    # 定义颜色（BGR格式）
    box_color = BOX_COLOR
    
    # 绘制边框
    for box in boxes:
        x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
        
        # 绘制边框（蓝色）
        cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), box_color, thickness)
    
    # 使用PIL绘制文字（支持中文和更多字体）
    annotated_frame_pil = Image.fromarray(cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB))
    draw = ImageDraw.Draw(annotated_frame_pil)
    
    # 尝试加载中文字体，如果失败则使用默认字体
    try:
        font = None
        for font_path in FONT_PATHS:
            if os.path.exists(font_path):
                font = ImageFont.truetype(font_path, FONT_SIZE)
                break
        
        if font is None:
            font = ImageFont.load_default()
    except Exception:
        font = ImageFont.load_default()
    
    # 绘制文字
    for box in boxes:
        x1, y1, x2, y2 = box['x1'], box['y1'], box['x2'], box['y2']
        class_id = box['class_id']
        #confidence = box['confidence']
        
        # 获取类名
        # class_name = class_names_dict.get(class_id, f"Class {class_id}")
        class_name = class_names_dict.get(class_id, DEFAULT_CLASS_NAME_TEMPLATE)
        # label = f"{class_name} {confidence:.2f}"
        label = f"{class_name}"
        
        # 计算文字大小
        bbox = draw.textbbox((0, 0), label, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]
        
        # 绘制背景矩形（蓝色）
        label_x = x1
        label_y = max(y1 - text_height - LABEL_OFFSET_Y, 0)
        draw.rectangle(
            [(label_x, label_y), (label_x + text_width + LABEL_BG_PAD_X, label_y + text_height + LABEL_BG_PAD_Y)],
            fill=TEXT_BG_COLOR
        )
        
        # 绘制文字（白色）
        draw.text((label_x + TEXT_MARGIN_X, label_y + TEXT_MARGIN_Y), label, fill=TEXT_COLOR, font=font)
    
    # 转换回 OpenCV 格式
    annotated_frame = cv2.cvtColor(np.array(annotated_frame_pil), cv2.COLOR_RGB2BGR)
    
    return annotated_frame


# ============= 主处理函数 =============

def images_and_labels_to_video(image_folder, label_folder, output_path, fps=24, 
                               video_width=None, video_height=None):
    """
    从图像和标签文件生成视频
    
    参数:
        image_folder: 图像文件夹路径
        label_folder: 标签文件夹路径
        output_path: 输出视频路径
        fps: 帧率
        video_width: 视频宽度（None表示使用第一张图片的宽度）
        video_height: 视频高度（None表示使用第一张图片的高度）
    """
    
    # 从全局变量获取类名
    class_names_dict = load_classes(CLASSES_FILE)
    
    # 检查输入文件夹
    if not os.path.exists(image_folder):
        print(f"✗ 图像文件夹不存在: {image_folder}")
        return False
    
    if not os.path.exists(label_folder):
        print(f"✗ 标签文件夹不存在: {label_folder}")
        return False
    
    # 获取所有图像文件
    image_files = []
    for ext in IMAGE_GLOB_PATTERNS:
        image_files.extend(sorted(glob.glob(os.path.join(image_folder, ext))))
        image_files.extend(sorted(glob.glob(os.path.join(image_folder, ext.upper()))))
    
    image_files = sorted(list(set(image_files)))  # 去重并排序
    
    if not image_files:
        print(f"✗ 未找到图像文件: {image_folder}")
        return False
    
    print(f"\n📁 输入信息:")
    print(f"   图像文件夹: {image_folder}")
    print(f"   标签文件夹: {label_folder}")
    print(f"   找到 {len(image_files)} 张图像")
    
    # 读取第一张图像获取尺寸
    first_image = cv2.imread(image_files[0])
    if first_image is None:
        print(f"✗ 无法读取图像: {image_files[0]}")
        return False
    
    if video_width is None:
        video_width = first_image.shape[1]
    if video_height is None:
        video_height = first_image.shape[0]
    
    print(f"\n🎬 视频配置:")
    print(f"   分辨率: {video_width}x{video_height}")
    print(f"   帧率: {fps} fps")
    print(f"   输出文件: {output_path}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
    
    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    out = cv2.VideoWriter(output_path, fourcc, fps, (video_width, video_height))
    
    if not out.isOpened():
        print(f"✗ 无法创建输出视频")
        return False
    
    # 处理每张图像
    print(f"\n开始生成视频...")
    
    total_images = len(image_files)
    frame_count = 0
    total_boxes = 0
    
    for idx, image_file in enumerate(image_files, 1):
        # 读取图像
        frame = cv2.imread(image_file)
        if frame is None:
            print(f"⚠ 警告: 无法读取图像 {image_file}，跳过")
            continue
        
        # 调整图像大小
        if frame.shape[1] != video_width or frame.shape[0] != video_height:
            frame = cv2.resize(frame, (video_width, video_height))
        
        # 获取对应的标签文件
        image_name = Path(image_file).stem
        label_file = os.path.join(label_folder, f"{image_name}.txt")
        
        # 加载标签
        boxes = load_yolo_labels(label_file, frame.shape)
        
        # 在图像上绘制检测框
        annotated_frame = draw_boxes_on_frame(frame, boxes, class_names_dict)
        total_boxes += len(boxes)
        
        # 保存帧到视频
        out.write(annotated_frame)
        frame_count += 1
        
        # 打印进度
        if len(boxes) > 0:
            print(f"[{idx}/{total_images}] {Path(image_file).name}: 检测到 {len(boxes)} 个对象")
        else:
            print(f"[{idx}/{total_images}] {Path(image_file).name}: 无检测")
        
        # 显示进度百分比
        if idx % max(1, total_images // 10) == 0 or idx == total_images:
            progress = (idx / total_images) * 100
            print(f"⏳ 进度: {progress:.1f}%")
    
    # 释放资源
    out.release()
    cv2.destroyAllWindows()
    
    # 输出完成信息
    print(f"\n✓ 视频生成完成!")
    print(f"   处理图像数: {frame_count}")
    print(f"   总检测数: {total_boxes}")
    
    if os.path.exists(output_path):
        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"   输出文件大小: {file_size:.2f} MB")
        print(f"   输出位置: {output_path}")
    
    return True


# ============= 主程序 =============

if __name__ == '__main__':
    # 加载类名
    class_names = load_classes(CLASSES_FILE)
    
    if not class_names:
        print("✗ 错误: 无法加载类名，请检查 CLASSES_FILE 配置")
        exit()
    
    # 处理图像和标签生成视频
    images_and_labels_to_video(
        image_folder=IMAGE_FOLDER,
        label_folder=LABEL_FOLDER,
        output_path=OUTPUT_VIDEO,
        fps=FPS,
        video_width=VIDEO_WIDTH,
        video_height=VIDEO_HEIGHT
    )
