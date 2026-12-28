import sys
sys.path.insert(0, 'ultralytics')

import os
import cv2
import glob
from ultralytics import YOLO

# ========================================
# 文件功能说明
# 1. 加载 YOLO 模型对输入视频逐帧推理并绘制检测结果。
# 2. 可选实时显示推理画面，并可保存为输出视频。
# 3. 支持自动选择最新训练模型或手动指定模型。
# ========================================

# ========================================
# 修改区（请按需修改）
# ========================================
# 输入视频路径（支持 .mp4, .avi, .mov 等）
INPUT_VIDEO = './test_videos/road_video.mp4'

# 输出视频路径（可设为 None 不保存）
OUTPUT_VIDEO = './result_videos/road_output.mp4'

# 模型路径选择
# 选项1: 使用最新训练的模型（推荐）
USE_LATEST_TRAINED = False

# 选项2: 直接指定模型路径
MODEL_PATH = 'best.pt'  # 如果 USE_LATEST_TRAINED=False，使用此路径

# 检测置信度阈值 (0-1)
CONFIDENCE = 0.2

# 是否显示实时视频
SHOW_VIDEO = True

# 训练结果目录（用于自动选择最新模型）
RUNS_DETECT_GLOB = './runs/detect/*/'
# 自动选择时的权重相对路径
BEST_WEIGHTS_RELATIVE_PATH = os.path.join('weights', 'best.pt')

# 视频编码器（fourcc）
VIDEO_CODEC = 'mp4v'
# 实时窗口名称
DISPLAY_WINDOW_NAME = 'YOLO Video Detection'
# 进度打印间隔（按秒，基于视频 fps 折算）
PROGRESS_INTERVAL_SECONDS = 1

# ============= 加载模型 =============
try:
    if USE_LATEST_TRAINED:
        # 尝试加载最新训练的模型
        try:
            latest_run = max(glob.glob(RUNS_DETECT_GLOB, recursive=True), key=os.path.getctime)
            model_path = os.path.join(latest_run, BEST_WEIGHTS_RELATIVE_PATH)
            
            if os.path.exists(model_path):
                model = YOLO(model_path)
                print(f"✓ 成功加载训练模型: {model_path}")
            else:
                raise FileNotFoundError("未找到最新模型文件")
        except:
            print(f"⚠ 未找到最新训练模型，使用预训练模型: {MODEL_PATH}")
            model = YOLO(MODEL_PATH)
            print(f"✓ 成功加载预训练模型: {MODEL_PATH}")
    else:
        # 使用指定的模型路径
        model = YOLO(MODEL_PATH)
        print(f"✓ 成功加载模型: {MODEL_PATH}")
        
except Exception as e:
    print(f"✗ 加载模型失败: {e}")
    exit()


# ============= 视频处理函数 =============

def process_video(video_path, output_path=None, conf=0.25, show_video=True):
    """
    处理视频文件
    
    参数:
        video_path: 输入视频路径
        output_path: 输出视频路径
        conf: 检测置信度阈值 (0-1)
        show_video: 是否实时显示视频
    """
    
    # 检查输入视频文件
    if not os.path.exists(video_path):
        print(f"✗ 视频文件不存在: {video_path}")
        return False
    
    # 打开视频
    cap = cv2.VideoCapture(video_path)
    
    if not cap.isOpened():
        print(f"✗ 无法打开视频文件: {video_path}")
        return False
    
    # 获取视频属性
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    print(f"\n📹 视频信息:")
    print(f"   输入文件: {video_path}")
    print(f"   分辨率: {width}x{height}")
    print(f"   帧率: {fps} fps")
    print(f"   总帧数: {total_frames}")
    print(f"   置信度阈值: {conf}")
    
    # 初始化输出视频写入器
    out = None
    if output_path:
        os.makedirs(os.path.dirname(output_path) or '.', exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*VIDEO_CODEC)
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        if not out.isOpened():
            print(f"⚠ 警告: 无法创建输出视频")
            out = None
        else:
            print(f"✓ 输出将保存至: {output_path}")
    
    frame_count = 0
    detected_count = 0
    
    # 处理每一帧
    print(f"\n开始处理视频...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_count += 1
        
        # YOLO 推理
        results = model(frame, conf=conf, verbose=False)
        annotated_frame = results[0].plot()
        
        # 获取检测结果
        boxes = results[0].boxes
        if boxes is not None and len(boxes) > 0:
            detected_count += len(boxes)
            print(f"[帧 {frame_count}/{total_frames}] 检测到 {len(boxes)} 个对象")
            for box in boxes:
                cls_name = model.names[int(box.cls[0])]
                confidence = float(box.conf[0])
                print(f"   - {cls_name}: {confidence:.2%}")
        
        # 显示进度
        if frame_count % max(1, int(fps * PROGRESS_INTERVAL_SECONDS)) == 0:
            progress = (frame_count / total_frames) * 100
            print(f"⏳ 进度: {progress:.1f}%")
        
        # 显示实时视频
        if show_video:
            cv2.imshow(DISPLAY_WINDOW_NAME, annotated_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("用户停止")
                break
        
        # 保存输出帧
        if out:
            out.write(annotated_frame)
    
    # 清理资源
    cap.release()
    if out:
        out.release()
    cv2.destroyAllWindows()
    
    # 输出完成信息
    print(f"\n✓ 处理完成!")
    print(f"   总帧数: {frame_count}")
    print(f"   总检测数: {detected_count}")
    
    if output_path and os.path.exists(output_path):
        file_size = os.path.getsize(output_path) / (1024 * 1024)
        print(f"   输出文件大小: {file_size:.2f} MB")
    
    return True


# ============= 主程序 =============

if __name__ == '__main__':
    # 验证输入视频
    if not os.path.exists(INPUT_VIDEO):
        print(f"✗ 输入视频不存在: {INPUT_VIDEO}")
        print("请检查 INPUT_VIDEO 配置")
        exit()
    
    # 创建输出目录
    if OUTPUT_VIDEO:
        os.makedirs(os.path.dirname(OUTPUT_VIDEO) or '.', exist_ok=True)
    
    # 处理视频
    process_video(
        video_path=INPUT_VIDEO,
        output_path=OUTPUT_VIDEO,
        conf=CONFIDENCE,
        show_video=SHOW_VIDEO
    )
