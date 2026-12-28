"""
用 .pt 和 .onnx 模型分别跑校准数据集，画出检测结果
"""
import numpy as np
import cv2
import os
from pathlib import Path

# 配置
CLASS_NAMES = ['human', 'car', 'coin', 'traffic_light', 'go_and_stop',
               'speed', 'ban', 'door', 'stone']
COLORS = [
    (0, 255, 0),    # human - green
    (0, 0, 255),    # car - red
    (255, 0, 0),    # coin - blue
    (0, 255, 255),  # traffic_light - yellow
    (255, 255, 0),  # go_and_stop - cyan
    (255, 0, 255),  # speed - magenta
    (0, 165, 255),  # ban - orange
    (128, 0, 128),  # door - purple
    (0, 128, 128),  # stone - teal
]

# 校准数据集路径
CAL_DATASET_FILE = 'cal_data/cal_dataset.txt'
OUTPUT_DIR_PT = 'results_pt'
OUTPUT_DIR_ONNX = 'results_onnx'

def load_image_list():
    """加载校准图片列表"""
    with open(CAL_DATASET_FILE, 'r') as f:
        lines = f.readlines()
    # 转换为绝对路径（相对于 cal_data 目录）
    images = []
    for line in lines:
        line = line.strip()
        if line:
            # 相对路径转换为绝对路径
            abs_path = os.path.abspath(os.path.join('cal_data', line))
            if os.path.exists(abs_path):
                images.append(abs_path)
    return images

def draw_results(img, boxes, scores, class_ids):
    """在图片上绘制检测结果"""
    for box, score, cid in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS[cid % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        label = f'{name} {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img

def letterbox(img, new_shape=640, color=(114, 114, 114)):
    """Letterbox 缩放，保持宽高比"""
    h, w = img.shape[:2]
    r = min(new_shape / h, new_shape / w)
    new_w, new_h = int(w * r), int(h * r)
    img_resized = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_LINEAR)

    dw = (new_shape - new_w) % 32
    dh = (new_shape - new_h) % 32
    dw //= 2
    dh //= 2

    top, bottom = dh, new_shape - new_h - dh
    left, right = dw, new_shape - new_w - dw
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right,
                                     cv2.BORDER_CONSTANT, value=color)
    return img_padded, r, (dw, dh)

def test_pt_model(images, max_images=10):
    """用 .pt 模型测试"""
    print("=" * 50)
    print("测试 .pt 模型 (ultralytics)")
    print("=" * 50)

    from ultralytics import YOLO

    os.makedirs(OUTPUT_DIR_PT, exist_ok=True)

    for pt_file in ['models/best_n.pt', 'models/best_s.pt']:
        if not os.path.exists(pt_file):
            print(f"跳过: {pt_file} 不存在")
            continue

        model_name = Path(pt_file).stem
        print(f"\n模型: {pt_file}")
        model = YOLO(pt_file)

        for i, img_path in enumerate(images[:max_images]):
            img = cv2.imread(img_path)
            if img is None:
                print(f"无法读取: {img_path}")
                continue

            # 推理
            results = model(img, conf=0.25, verbose=False)

            # 绘制结果
            result_img = img.copy()
            for r in results:
                boxes = r.boxes
                for box in boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    x1, y1, x2, y2 = map(int, box.xyxy[0])
                    color = COLORS[cls_id % len(COLORS)]
                    cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
                    name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
                    label = f'{name} {conf:.2f}'
                    cv2.putText(result_img, label, (x1, y1 - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 保存结果
            out_path = os.path.join(OUTPUT_DIR_PT, f'{model_name}_{os.path.basename(img_path)}')
            cv2.imwrite(out_path, result_img)
            print(f"  [{i+1}/{min(len(images), max_images)}] {os.path.basename(img_path)} -> {out_path}")

def test_onnx_model(images, max_images=10):
    """用 .onnx 模型测试"""
    print("\n" + "=" * 50)
    print("测试 .onnx 模型 (onnxruntime)")
    print("=" * 50)

    import onnxruntime as ort

    os.makedirs(OUTPUT_DIR_ONNX, exist_ok=True)

    for onnx_file in ['models/best_n.onnx', 'models/best_s.onnx']:
        if not os.path.exists(onnx_file):
            print(f"跳过: {onnx_file} 不存在")
            continue

        model_name = Path(onnx_file).stem
        print(f"\n模型: {onnx_file}")

        # 加载模型
        session = ort.InferenceSession(onnx_file)
        input_name = session.get_inputs()[0].name

        for i, img_path in enumerate(images[:max_images]):
            img = cv2.imread(img_path)
            if img is None:
                print(f"无法读取: {img_path}")
                continue

            # 预处理（使用 letterbox，与 .pt 模型一致）
            img_letterbox, ratio, pad = letterbox(img, 640)
            img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
            img_normalized = img_rgb.astype(np.float32) / 255.0
            img_input = np.expand_dims(img_normalized, axis=0)
            img_input = img_input.transpose(0, 3, 1, 2)  # NCHW

            # 推理
            outputs = session.run(None, {input_name: img_input})
            pred = outputs[0][0]  # [13, 8400]
            pred = pred.T  # [8400, 13]

            # 后处理
            boxes = pred[:, :4]
            class_scores = pred[:, 4:]
            max_scores = np.max(class_scores, axis=1)
            class_ids = np.argmax(class_scores, axis=1)

            # 过滤
            mask = max_scores > 0.25
            boxes = boxes[mask]
            max_scores = max_scores[mask]
            class_ids = class_ids[mask]

            # xywh -> xyxy
            boxes_xyxy = np.copy(boxes)
            boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
            boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
            boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
            boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

            # 还原到原图坐标（减去 padding，再除以缩放比例）
            boxes_xyxy[:, [0, 2]] -= pad[0]
            boxes_xyxy[:, [1, 3]] -= pad[1]
            boxes_xyxy /= ratio

            h, w = img.shape[:2]
            boxes_xyxy = np.clip(boxes_xyxy, 0, max(h, w))

            # 绘制结果
            result_img = img.copy()
            for box, score, cid in zip(boxes_xyxy, max_scores, class_ids):
                x1, y1, x2, y2 = map(int, box)
                color = COLORS[cid % len(COLORS)]
                cv2.rectangle(result_img, (x1, y1), (x2, y2), color, 2)
                name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
                label = f'{name} {score:.2f}'
                cv2.putText(result_img, label, (x1, y1 - 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

            # 保存结果
            out_path = os.path.join(OUTPUT_DIR_ONNX, f'{model_name}_{os.path.basename(img_path)}')
            cv2.imwrite(out_path, result_img)
            print(f"  [{i+1}/{min(len(images), max_images)}] {os.path.basename(img_path)} -> {out_path}")

if __name__ == '__main__':
    # 加载图片列表
    images = load_image_list()
    print(f"校准数据集: {len(images)} 张图片")

    # 测试前 10 张
    test_pt_model(images, max_images=10)
    test_onnx_model(images, max_images=10)

    print("\n" + "=" * 50)
    print("测试完成!")
    print(f"结果保存在:")
    print(f"  {OUTPUT_DIR_PT}/ (.pt 模型)")
    print(f"  {OUTPUT_DIR_ONNX}/ (.onnx 模型)")
    print("=" * 50)
