#!/usr/bin/env python3
"""
PaddleOCR RK3588S NPU 推理脚本
使用官方PP-OCRv4模型 (FP16,不量化)
输入: 单张图片
输出: 文字识别结果 + 保存到文件
"""

import sys
import os
import cv2
import time
import numpy as np
from rknnlite.api import RKNNLite


# ============================================================
# ++++++++++  可修改参数区  ++++++++++
# ============================================================

# 模型文件路径
MODEL_DIR = "./models"
DET_MODEL = os.path.join(MODEL_DIR, "det.rknn")       # 文字检测模型
REC_MODEL = os.path.join(MODEL_DIR, "rec.rknn")       # 文字识别模型
DICT_FILE = os.path.join(MODEL_DIR, "ppocr_keys_v1.txt")  # 识别字典

# 输入图片路径 (命令行--image参数可覆盖)
INPUT_IMAGE = None

# 结果输出目录 (命令行--result_dir参数可覆盖)
RESULT_DIR = "./results"

# 检测参数
DET_INPUT_SIZE = 480          # 检测模型输入尺寸 (宽=高)
DET_THRESH = 0.3              # 检测阈值 (0-1, 越小检出越多)
DET_MIN_AREA = 100            # 最小文字区域面积

# 识别参数
REC_INPUT_H = 48              # 识别模型输入高度
REC_INPUT_W = 320             # 识别模型输入宽度

# NPU核心分配 (0/1/2, -1表示自动)
DET_CORE = 0                  # 检测模型使用的NPU核心
REC_CORE = 1                  # 识别模型使用的NPU核心

# 预处理归一化参数 (通常无需修改)
DET_MEAN = [123.675, 116.28, 103.53]   # 检测模型均值
DET_STD  = [58.395, 57.12, 57.375]     # 检测模型标准差
REC_MEAN = [127.5, 127.5, 127.5]       # 识别模型均值
REC_STD  = [127.5, 127.5, 127.5]       # 识别模型标准差

# ============================================================
# ++++++++++  参数区结束  ++++++++++
# ============================================================


class PaddleOCR_RKNN:
    """PaddleOCR RKNN推理引擎"""

    def __init__(self):
        print("=" * 60)
        print("PaddleOCR RKNN 初始化")
        print("=" * 60)
        print(f"  检测模型: {DET_MODEL}")
        print(f"  识别模型: {REC_MODEL}")
        print(f"  字典文件: {DICT_FILE}")
        print(f"  检测尺寸: {DET_INPUT_SIZE}x{DET_INPUT_SIZE}")
        print(f"  识别尺寸: {REC_INPUT_H}x{REC_INPUT_W}")
        print(f"  NPU核心: det={DET_CORE}, rec={REC_CORE}")
        print("-" * 60)

        # 加载模型
        self.det_model = self._load_model(DET_MODEL, DET_CORE)
        self.rec_model = self._load_model(REC_MODEL, REC_CORE)

        # 加载字典
        self.character_dict = self._load_dict(DICT_FILE)

        print("初始化完成!\n")

    def _load_model(self, model_path, core):
        """加载RKNN模型到NPU"""
        rknn = RKNNLite(verbose=False)
        ret = rknn.load_rknn(model_path)
        if ret != 0:
            raise Exception(f"加载模型失败: {model_path}, ret={ret}")

        core_mask = getattr(RKNNLite, f'NPU_CORE_{core}') if core >= 0 else RKNNLite.NPU_CORE_0_1_2
        ret = rknn.init_runtime(core_mask=core_mask)
        if ret != 0:
            raise Exception(f"初始化NPU失败: {model_path}, ret={ret}")
        return rknn

    def _load_dict(self, dict_path):
        """加载识别字符字典"""
        character = ['blank']
        try:
            with open(dict_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        character.append(line)
        except FileNotFoundError:
            print(f"  警告: 字典文件不存在 {dict_path}，仅识别英文数字")
        character.append(' ')
        return character

    def _det_preprocess(self, image):
        """检测模型预处理: 缩放+填充+归一化"""
        h, w = image.shape[:2]
        input_size = DET_INPUT_SIZE

        # 等比例缩放
        ratio = input_size / max(h, w)
        new_h, new_w = int(h * ratio), int(w * ratio)
        resized = cv2.resize(image, (new_w, new_h))

        # 填充
        padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        padded[:new_h, :new_w, :] = resized

        # 归一化 NCHW
        padded = padded.astype(np.float32)
        padded = (padded - np.array(DET_MEAN)) / np.array(DET_STD)
        padded = padded.transpose(2, 0, 1)
        padded = np.expand_dims(padded, 0)
        return padded, ratio

    def _det_postprocess(self, output, ratio):
        """检测模型后处理: 找轮廓->提取文字框"""
        pred = output[0][0]
        binary = (pred > DET_THRESH).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for contour in contours:
            if cv2.contourArea(contour) < DET_MIN_AREA:
                continue
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect).astype(np.float32)
            box = box / ratio  # 还原到原图坐标
            boxes.append(box)
        return boxes

    def _crop_image(self, image, box):
        """根据四点坐标裁剪文字区域"""
        w = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
        h = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))
        dst_pts = np.array([[0, 0], [w, 0], [w, h], [0, h]], dtype=np.float32)
        M = cv2.getPerspectiveTransform(box, dst_pts)
        return cv2.warpPerspective(image, M, (w, h))

    def _rec_preprocess(self, image):
        """识别模型预处理: 缩放+填充+归一化"""
        h, w = image.shape[:2]
        ratio = REC_INPUT_H / h
        new_w = min(int(w * ratio), REC_INPUT_W)
        resized = cv2.resize(image, (new_w, REC_INPUT_H))

        padded = np.zeros((REC_INPUT_H, REC_INPUT_W, 3), dtype=np.uint8)
        padded[:, :new_w, :] = resized

        padded = padded.astype(np.float32)
        padded = (padded - np.array(REC_MEAN)) / np.array(REC_STD)
        padded = padded.transpose(2, 0, 1)
        padded = np.expand_dims(padded, 0)
        return padded

    def _rec_postprocess(self, output):
        """识别模型后处理: CTC贪心解码"""
        preds = output[0]
        text = ""
        last_idx = 0
        for t in range(preds.shape[0]):
            idx = np.argmax(preds[t])
            if idx != 0 and idx != last_idx:
                if idx < len(self.character_dict):
                    text += self.character_dict[idx]
            last_idx = idx
        return text

    def detect(self, image):
        """文字检测"""
        input_data, ratio = self._det_preprocess(image)
        outputs = self.det_model.inference(inputs=[input_data])
        return self._det_postprocess(outputs, ratio)

    def recognize(self, image, boxes):
        """文字识别"""
        results = []
        for box in boxes:
            crop = self._crop_image(image, box)
            if crop.size == 0:
                continue
            rec_input = self._rec_preprocess(crop)
            rec_output = self.rec_model.inference(inputs=[rec_input])
            text = self._rec_postprocess(rec_output)
            results.append({'box': box.tolist(), 'text': text})
        return results

    def ocr(self, image):
        """完整OCR流程: 检测->排序->识别"""
        boxes = self.detect(image)
        if not boxes:
            return []
        boxes = sorted(boxes, key=lambda b: b[:, 1].mean())  # 从上到下排序
        return self.recognize(image, boxes)

    def release(self):
        """释放NPU资源"""
        self.det_model.release()
        self.rec_model.release()


def main():
    import argparse

    parser = argparse.ArgumentParser(
        description="PaddleOCR RK3588S NPU推理",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python infer.py --image test.jpg
  python infer.py --image test.jpg --result_dir ./my_results
  python infer.py --image test.jpg --det_thresh 0.5
        """
    )
    parser.add_argument("--image", type=str, default=INPUT_IMAGE,
                        help="输入图片路径")
    parser.add_argument("--result_dir", type=str, default=RESULT_DIR,
                        help="结果保存目录")
    parser.add_argument("--det_thresh", type=float, default=DET_THRESH,
                        help=f"检测阈值 (默认: {DET_THRESH})")
    parser.add_argument("--det_min_area", type=int, default=DET_MIN_AREA,
                        help=f"最小文字区域面积 (默认: {DET_MIN_AREA})")

    args = parser.parse_args()

    if not args.image:
        print("错误: 请指定 --image 参数")
        parser.print_help()
        sys.exit(1)

    # 更新全局参数
    global DET_THRESH, DET_MIN_AREA
    DET_THRESH = args.det_thresh
    DET_MIN_AREA = args.det_min_area

    # 初始化OCR引擎
    ocr_engine = PaddleOCR_RKNN()

    # 读取图片
    image_path = args.image
    image = cv2.imread(image_path)
    if image is None:
        print(f"错误: 无法读取图片 {image_path}")
        sys.exit(1)

    print(f"处理: {image_path}  ({image.shape[1]}x{image.shape[0]})")

    # OCR识别
    start_time = time.time()
    results = ocr_engine.ocr(image)
    elapsed = (time.time() - start_time) * 1000

    # 输出结果
    print(f"\n识别结果 (耗时: {elapsed:.1f}ms):")
    print("-" * 60)
    result_lines = []
    for i, result in enumerate(results):
        text = result['text']
        line = f"[{i+1}] {text}"
        print(line)
        result_lines.append(line)
    print("-" * 60)

    # 保存到文件
    os.makedirs(args.result_dir, exist_ok=True)
    img_name = os.path.splitext(os.path.basename(image_path))[0]
    result_file = os.path.join(args.result_dir, f"{img_name}.txt")
    with open(result_file, 'w', encoding='utf-8') as f:
        f.write(f"图片: {os.path.basename(image_path)}\n")
        f.write(f"耗时: {elapsed:.1f}ms\n")
        f.write("-" * 60 + "\n")
        for line in result_lines:
            f.write(line + "\n")
        f.write("-" * 60 + "\n")
    print(f"\n结果已保存: {result_file}")

    # 释放
    ocr_engine.release()


if __name__ == "__main__":
    main()
