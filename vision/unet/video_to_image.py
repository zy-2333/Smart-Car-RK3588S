import sys
sys.path.insert(0, 'ultralytics')

import os
import cv2
from pathlib import Path

# ========================================
# 文件功能说明
# 1. 读取输入视频并按固定间隔抽帧保存为图片。
# 2. 支持设置输出格式、JPEG 质量和可选缩放尺寸。
# 3. 输出视频信息、抽帧进度与最终保存统计。
# ========================================

# ========================================
# 修改区（请按需修改）
# ========================================
# 输入视频路径
INPUT_VIDEO = '../941e9d115cd59fc9f90a9bfa05554db5.mp4'

# 输出图片文件夹路径
OUTPUT_FOLDER = '../data/images'

# 抽帧间隔 (抽取每 N 帧保存一张，设为 1 表示每一帧都保存)
FRAME_INTERVAL = 20

# 输出图片格式 ('.jpg' 或 '.png')
IMAGE_FORMAT = '.jpg'

# 输出图片的质量 (0-100，仅适用于 jpg，100 为最高质量)
JPEG_QUALITY = 100

# 是否缩放图片 (None 表示不缩放，或指定 (宽, 高) 如 (640, 480))
RESIZE_SIZE = None  # 例如: (640, 480) 或 None 不缩放

# 文件命名位数（如 6 -> 000001.jpg）
OUTPUT_INDEX_WIDTH = 6
# 进度打印间隔（每保存多少张提示一次）
PROGRESS_PRINT_INTERVAL = 100

# ============= 工具函数 =============

def create_output_folder(output_folder):
    """
    创建输出文件夹（如果不存在）
    """
    Path(output_folder).mkdir(parents=True, exist_ok=True)
    print(f"✓ 输出文件夹: {output_folder}")


def get_video_info(video_path):
    """
    获取视频的基本信息
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"✗ 无法打开视频文件: {video_path}")
        return None
    
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0
    
    cap.release()
    
    return {
        'total_frames': total_frames,
        'fps': fps,
        'width': width,
        'height': height,
        'duration': duration
    }


def video_to_images(input_video, output_folder, frame_interval=1, image_format='.jpg', 
                   jpeg_quality=95, resize_size=None):
    """
    将视频抽帧保存为图片
    
    参数:
        input_video: 输入视频路径
        output_folder: 输出文件夹路径
        frame_interval: 抽帧间隔（每 N 帧保存一张）
        image_format: 输出图片格式 ('.jpg' 或 '.png')
        jpeg_quality: JPEG 质量 (0-100)
        resize_size: 缩放尺寸 (宽, 高) 或 None
    """
    
    # 验证视频文件
    if not os.path.exists(input_video):
        print(f"✗ 视频文件不存在: {input_video}")
        return False
    
    print(f"\n📹 开始视频抽帧处理")
    print(f"   输入视频: {input_video}")
    print(f"   输出文件夹: {output_folder}")
    print(f"   抽帧间隔: 每 {frame_interval} 帧保存一张")
    print(f"   输出格式: {image_format}")
    if resize_size:
        print(f"   缩放大小: {resize_size}")
    
    # 获取视频信息
    video_info = get_video_info(input_video)
    if not video_info:
        return False
    
    print(f"\n📊 视频信息:")
    print(f"   分辨率: {video_info['width']}x{video_info['height']}")
    print(f"   帧率: {video_info['fps']:.2f} fps")
    print(f"   总帧数: {video_info['total_frames']}")
    print(f"   时长: {video_info['duration']:.2f} 秒")
    
    # 计算将提取的帧数
    extracted_frames = (video_info['total_frames'] + frame_interval - 1) // frame_interval
    print(f"   预计提取图片数: {extracted_frames}")
    
    # 创建输出文件夹
    create_output_folder(output_folder)
    
    # 打开视频
    cap = cv2.VideoCapture(input_video)
    
    frame_count = 0
    saved_count = 0
    
    try:
        print(f"\n⏳ 正在处理...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # 按照间隔抽帧
            if frame_count % frame_interval == 0:
                # 缩放图片
                if resize_size:
                    frame = cv2.resize(frame, resize_size, interpolation=cv2.INTER_LINEAR)
                
                # 生成输出文件名（按固定宽度补零）
                image_name = f"{saved_count + 1:0{OUTPUT_INDEX_WIDTH}d}{image_format}"
                image_path = os.path.join(output_folder, image_name)
                
                # 保存图片
                if image_format.lower() == '.jpg' or image_format.lower() == '.jpeg':
                    cv2.imwrite(image_path, frame, [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
                else:
                    cv2.imwrite(image_path, frame)
                
                saved_count += 1
                
                # 进度提示 (每 100 张提示一次)
                if saved_count % PROGRESS_PRINT_INTERVAL == 0:
                    print(f"   已保存: {saved_count} 张图片")
            
            frame_count += 1
        
        cap.release()
        
        print(f"\n✓ 处理完成！")
        print(f"   保存图片: {saved_count} 张")
        print(f"   输出位置: {os.path.abspath(output_folder)}")
        
        return True
    
    except Exception as e:
        print(f"\n✗ 处理出错: {e}")
        cap.release()
        return False


# ============= 主程序 =============

if __name__ == "__main__":
    success = video_to_images(
        input_video=INPUT_VIDEO,
        output_folder=OUTPUT_FOLDER,
        frame_interval=FRAME_INTERVAL,
        image_format=IMAGE_FORMAT,
        jpeg_quality=JPEG_QUALITY,
        resize_size=RESIZE_SIZE
    )
    
    if success:
        print("\n🎉 视频转图片完成！")
    else:
        print("\n❌ 视频转图片失败！")
