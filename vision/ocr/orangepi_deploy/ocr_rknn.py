#!/usr/bin/env python3
"""
PaddleOCR RKNN推理引擎 (RK3588S)
- det模型: [1, 3, 480, 480] 文字检测
- rec模型: [1, 3, 48, 320] 文字识别
"""
import cv2
import numpy as np
from rknnlite.api import RKNNLite


class PaddleOCR_RKNN:
    """PaddleOCR RKNN推理类"""

    def __init__(self, model_dir):
        """初始化OCR引擎"""
        print("加载OCR模型...")
        self.det_model = self._load_model(f'{model_dir}/det.rknn', core_mask=RKNNLite.NPU_CORE_0)
        self.rec_model = self._load_model(f'{model_dir}/rec.rknn', core_mask=RKNNLite.NPU_CORE_1)
        print("模型加载完成!")

        # 加载识别字典
        self.character_dict = self._load_dict(f'{model_dir}/ppocr_keys_v1.txt')

    def _load_model(self, model_path, core_mask=RKNNLite.NPU_CORE_0_1_2):
        """加载RKNN模型"""
        rknn = RKNNLite(verbose=False)
        ret = rknn.load_rknn(model_path)
        if ret != 0:
            raise Exception(f'加载模型失败: {model_path}, ret={ret}')
        ret = rknn.init_runtime(core_mask=core_mask)
        if ret != 0:
            raise Exception(f'初始化运行时失败: {model_path}, ret={ret}')
        return rknn

    def _load_dict(self, dict_path):
        """加载字符字典"""
        character = ['blank']  # blank for CTC
        try:
            with open(dict_path, 'r', encoding='utf-8') as f:
                for line in f:
                    line = line.strip()
                    if line:
                        character.append(line)
        except FileNotFoundError:
            print(f"警告: 字典文件不存在 {dict_path}")
        character.append(' ')
        return character

    def _det_preprocess(self, image, input_size=480):
        """检测模型预处理"""
        h, w = image.shape[:2]

        # 等比例缩放
        ratio = input_size / max(h, w)
        new_h, new_w = int(h * ratio), int(w * ratio)
        resized = cv2.resize(image, (new_w, new_h))

        # 填充到目标尺寸
        padded = np.zeros((input_size, input_size, 3), dtype=np.uint8)
        padded[:new_h, :new_w, :] = resized

        # 归一化
        padded = padded.astype(np.float32)
        padded = (padded - np.array([123.675, 116.28, 103.53])) / np.array([58.395, 57.12, 57.375])
        padded = padded.transpose(2, 0, 1)  # HWC -> CHW
        padded = np.expand_dims(padded, 0)  # 添加batch维度

        return padded, ratio, (new_h, new_w)

    def _det_postprocess(self, output, ratio, new_shape, thresh=0.3, min_area=100):
        """检测模型后处理"""
        # output shape: [1, 1, H, W]
        pred = output[0][0]

        # 二值化
        binary = (pred > thresh).astype(np.uint8) * 255

        # 找轮廓
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        boxes = []
        for contour in contours:
            area = cv2.contourArea(contour)
            if area < min_area:
                continue

            # 获取最小外接矩形
            rect = cv2.minAreaRect(contour)
            box = cv2.boxPoints(rect)
            box = box.astype(np.float32)

            # 还原到原图坐标
            box = box / ratio
            boxes.append(box)

        return boxes

    def _crop_image(self, image, box):
        """根据四点坐标裁剪图片"""
        # 计算目标矩形的宽高
        width = int(max(np.linalg.norm(box[0] - box[1]), np.linalg.norm(box[2] - box[3])))
        height = int(max(np.linalg.norm(box[0] - box[3]), np.linalg.norm(box[1] - box[2])))

        # 目标坐标
        dst_pts = np.array([
            [0, 0], [width, 0], [width, height], [0, height]
        ], dtype=np.float32)

        # 透视变换
        M = cv2.getPerspectiveTransform(box.astype(np.float32), dst_pts)
        crop = cv2.warpPerspective(image, M, (width, height))

        return crop

    def _rec_preprocess(self, image, input_h=48, max_w=320):
        """识别模型预处理"""
        h, w = image.shape[:2]

        # 等比例缩放到固定高度
        ratio = input_h / h
        new_w = min(int(w * ratio), max_w)
        resized = cv2.resize(image, (new_w, input_h))

        # 填充到最大宽度
        padded = np.zeros((input_h, max_w, 3), dtype=np.uint8)
        padded[:, :new_w, :] = resized

        # 归一化
        padded = padded.astype(np.float32)
        padded = (padded - 127.5) / 127.5
        padded = padded.transpose(2, 0, 1)
        padded = np.expand_dims(padded, 0)

        return padded, new_w / max_w

    def _rec_postprocess(self, output):
        """识别模型后处理 (CTC解码)"""
        # output: [1, seq_len, num_classes]
        preds = output[0]

        # CTC贪心解码
        text = ""
        last_idx = 0
        for t in range(preds.shape[0]):
            idx = np.argmax(preds[t])
            if idx != 0 and idx != last_idx:  # 非blank且非重复
                if idx < len(self.character_dict):
                    text += self.character_dict[idx]
            last_idx = idx

        return text

    def detect_text(self, image):
        """文字检测"""
        # 预处理
        input_data, ratio, new_shape = self._det_preprocess(image)

        # NPU推理
        outputs = self.det_model.inference(inputs=[input_data])

        # 后处理
        boxes = self._det_postprocess(outputs, ratio, new_shape)

        return boxes

    def recognize_text(self, image, boxes):
        """文字识别"""
        results = []

        for box in boxes:
            # 裁剪文字区域
            crop = self._crop_image(image, box)

            if crop.size == 0:
                continue

            # 文字识别
            rec_input, valid_ratio = self._rec_preprocess(crop)
            rec_output = self.rec_model.inference(inputs=[rec_input])
            text = self._rec_postprocess(rec_output)

            results.append({
                'box': box.tolist(),
                'text': text,
            })

        return results

    def ocr(self, image):
        """
        完整OCR流程

        Args:
            image: BGR格式图片 (numpy array)

        Returns:
            list: 识别结果列表，每项包含 box, text
        """
        # 文字检测
        boxes = self.detect_text(image)

        if not boxes:
            return []

        # 按y坐标排序（从上到下）
        boxes = sorted(boxes, key=lambda b: b[:, 1].mean())

        # 文字识别
        results = self.recognize_text(image, boxes)

        return results

    def release(self):
        """释放模型资源"""
        self.det_model.release()
        self.rec_model.release()
