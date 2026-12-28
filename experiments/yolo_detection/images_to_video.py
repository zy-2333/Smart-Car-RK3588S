import sys
sys.path.insert(0, 'ultralytics')

import os
import cv2
import numpy as np
from pathlib import Path
import re

# ========================================
# 文件功能说明
# 1. 读取目录内图片并按自然顺序排序（如 1,2,10）。
# 2. 支持自动检测或手动指定分辨率，将图片序列编码为视频。
# 3. 输出转换进度、视频时长和文件大小等信息。
# ========================================

# ========================================
# 修改区（请按需修改）
# ========================================
# 输入文件夹路径（包含所有图片）
INPUT_FOLDER = './test_images'

# 输出视频路径
OUTPUT_VIDEO = './video_output/road_video.mp4'

# 视频帧率 (fps)
FPS = 1

# 视频分辨率 (宽, 高) - 如为 None 则自动使用第一张图片的分辨率
VIDEO_SIZE = None  # 例如: (1920, 1080) 或 None 自动检测

# 支持的图片格式
SUPPORTED_FORMATS = ('.jpg', '.jpeg', '.png', '.bmp', '.webp', '.gif')

# 视频编码器（fourcc）
VIDEO_CODEC = 'mp4v'
# 进度打印分段数（10 表示约每 10% 打印一次）
PROGRESS_STEPS = 10
# 预览打印前 N 张图片文件名
PREVIEW_COUNT = 5

# ============= 工具函数 =============

def natural_sort_key(text):
    """
    自然排序键生成函数，用于自然排序文件名
    例如: 1.jpg, 2.jpg, 10.jpg 而不是 1.jpg, 10.jpg, 2.jpg
    """
    def convert(text):
        return int(text) if text.isdigit() else text.lower()
    
    return [convert(c) for c in re.split('([0-9]+)', text)]


def get_image_files(folder_path):
    """
    获取文件夹中所有图片文件，按自然顺序排序
    """
    if not os.path.exists(folder_path):
        print(f"✗ 文件夹不存在: {folder_path}")
        return []
    
    image_files = []
    for file in os.listdir(folder_path):
        if file.lower().endswith(SUPPORTED_FORMATS):
            file_path = os.path.join(folder_path, file)
            if os.path.isfile(file_path):
                # 验证图片是否有效
                img = cv2.imread(file_path)
                if img is not None:
                    image_files.append(file_path)
                else:
                    print(f"⚠ 跳过无效图片: {file}")
    
    # 自然顺序排序（1.jpg, 2.jpg, 10.jpg 而不是 1.jpg, 10.jpg, 2.jpg）
    image_files = sorted(image_files, key=lambda x: natural_sort_key(os.path.basename(x)))
    
    
    return image_files


def detect_video_size(image_files):
    """
    自动检测视频分辨率（使用第一张图片）
    """
    if not image_files:
        return None
    
    img = cv2.imread(image_files[0])
    if img is None:
        return None
    
    h, w = img.shape[:2]
    return (w, h)


def images_to_video(input_folder, output_video, fps=30, video_size=None):
    """
    将文件夹中的图片合成为视频
    
    参数:
        input_folder: 输入文件夹路径
        output_video: 输出视频路径
        fps: 帧率
        video_size: 视频分辨率 (宽, 高)，如为 None 自动检测
    """
    
    print(f"\n📁 开始处理图片到视频的转换")
    print(f"   输入文件夹: {input_folder}")
    print(f"   输出视频: {output_video}")
    print(f"   帧率: {fps} fps")
    
    # 获取所有图片文件
    image_files = get_image_files(input_folder)
    
    if not image_files:
        print(f"✗ 在文件夹中未找到有效的图片文件")
        return False
    
    print(f"✓ 找到 {len(image_files)} 个图片文件")
    
    # 显示前5个文件
    for i, img_file in enumerate(image_files[:PREVIEW_COUNT]):
        print(f"   {i+1}. {os.path.basename(img_file)}")
    if len(image_files) > PREVIEW_COUNT:
        print(f"   ... 以及其他 {len(image_files) - PREVIEW_COUNT} 个文件")
    
    # 自动检测分辨率
    if video_size is None:
        video_size = detect_video_size(image_files)
        if video_size is None:
            print(f"✗ 无法自动检测图片分辨率")
            return False
        print(f"✓ 自动检测到分辨率: {video_size[0]}x{video_size[1]}")
    else:
        print(f"✓ 使用指定分辨率: {video_size[0]}x{video_size[1]}")
    
    # 创建输出目录
    os.makedirs(os.path.dirname(output_video) or '.', exist_ok=True)
    
    # 初始化视频写入器
    fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
    out = cv2.VideoWriter(output_video, fourcc, fps, video_size)
    
    if not out.isOpened():
        print(f"✗ 无法创建输出视频文件")
        return False
    
    print(f"\n开始写入视频...")
    
    # 处理每张图片
    for idx, img_path in enumerate(image_files):
        # 读取图片
        img = cv2.imread(img_path)
        
        if img is None:
            print(f"⚠ 跳过无效图片: {os.path.basename(img_path)}")
            continue
        
        # 调整图片尺寸至指定分辨率
        if img.shape[1] != video_size[0] or img.shape[0] != video_size[1]:
            img = cv2.resize(img, video_size, interpolation=cv2.INTER_LINEAR)
        
        # 写入视频
        out.write(img)
        
        # 显示进度
        progress = ((idx + 1) / len(image_files)) * 100
        if (idx + 1) % max(1, len(image_files) // PROGRESS_STEPS) == 0 or (idx + 1) == len(image_files):
            print(f"⏳ 进度: {progress:.1f}% ({idx + 1}/{len(image_files)})")
    
    # 释放资源
    out.release()
    
    # 输出完成信息
    print(f"\n✓ 视频生成完成!")
    
    if os.path.exists(output_video):
        file_size = os.path.getsize(output_video) / (1024 * 1024)
        duration = len(image_files) / fps
        print(f"   输出文件: {output_video}")
        print(f"   文件大小: {file_size:.2f} MB")
        print(f"   视频时长: {duration:.1f} 秒")
        print(f"   分辨率: {video_size[0]}x{video_size[1]}")
        print(f"   帧率: {fps} fps")
        print(f"   总帧数: {len(image_files)}")
        return True
    else:
        print(f"✗ 输出视频文件创建失败")
        return False


# ============= 主程序 =============

if __name__ == '__main__':
    print("="*60)
    print("          图片序列 → 视频转换工具")
    print("="*60)
    
    # 验证输入文件夹
    if not os.path.exists(INPUT_FOLDER):
        print(f"\n✗ 输入文件夹不存在: {INPUT_FOLDER}")
        print("请检查 INPUT_FOLDER 配置")
        exit()
    
    # 创建输出目录
    os.makedirs(os.path.dirname(OUTPUT_VIDEO) or '.', exist_ok=True)
    
    # 执行转换
    success = images_to_video(
        input_folder=INPUT_FOLDER,
        output_video=OUTPUT_VIDEO,
        fps=FPS,
        video_size=VIDEO_SIZE
    )
    
    if success:
        print("\n✓ 转换成功！")
    else:
        print("\n✗ 转换失败")
        exit(1)
