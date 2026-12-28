"""
本地测试 .pt 和 .onnx 模型，检查输出是否正常
"""
import numpy as np
import cv2
import os

# 测试图片
TEST_IMAGE = 'cal_data/images/door_000164.jpg'
CLASS_NAMES = ['human', 'car', 'coin', 'traffic_light', 'go_and_stop',
               'speed', 'ban', 'door', 'stone']

def test_pt_model():
    """测试 .pt 模型"""
    print("=" * 50)
    print("测试 .pt 模型 (ultralytics)")
    print("=" * 50)

    from ultralytics import YOLO

    for pt_file in ['models/best_n.pt', 'models/best_s.pt']:
        if not os.path.exists(pt_file):
            print(f"跳过: {pt_file} 不存在")
            continue

        print(f"\n模型: {pt_file}")
        model = YOLO(pt_file)

        # 推理
        results = model(TEST_IMAGE, conf=0.25, verbose=False)

        # 输出结果
        for r in results:
            boxes = r.boxes
            print(f"检测到 {len(boxes)} 个目标:")
            for box in boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0])
                name = CLASS_NAMES[cls_id] if cls_id < len(CLASS_NAMES) else str(cls_id)
                print(f"  {name}: {conf:.2f} @ [{x1},{y1},{x2},{y2}]")

def test_onnx_model():
    """测试 .onnx 模型"""
    print("\n" + "=" * 50)
    print("测试 .onnx 模型 (onnxruntime)")
    print("=" * 50)

    import onnxruntime as ort

    for onnx_file in ['models/best_n.onnx', 'models/best_s.onnx']:
        if not os.path.exists(onnx_file):
            print(f"跳过: {onnx_file} 不存在")
            continue

        print(f"\n模型: {onnx_file}")

        # 加载模型
        session = ort.InferenceSession(onnx_file)
        input_name = session.get_inputs()[0].name
        output_name = session.get_outputs()[0].name
        print(f"输入名: {input_name}, 输出名: {output_name}")
        print(f"输入 shape: {session.get_inputs()[0].shape}")
        print(f"输出 shape: {session.get_outputs()[0].shape}")

        # 预处理
        img = cv2.imread(TEST_IMAGE)
        img_resized = cv2.resize(img, (640, 640))
        img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
        img_normalized = img_rgb.astype(np.float32) / 255.0
        img_input = np.expand_dims(img_normalized, axis=0)  # [1, 640, 640, 3]
        img_input = img_input.transpose(0, 3, 1, 2)  # [1, 3, 640, 640]

        # 推理
        outputs = session.run([output_name], {input_name: img_input})
        pred = outputs[0]  # [1, 13, 8400]

        print(f"输出 shape: {pred.shape}")
        print(f"输出范围: {pred.min():.3f} ~ {pred.max():.3f}")
        print(f"输出均值: {pred.mean():.3f}")

        # 后处理
        pred = pred[0]  # [13, 8400]
        pred = pred.T  # [8400, 13]

        boxes = pred[:, :4]
        class_scores = pred[:, 4:]

        # 检查类别分数
        max_scores = np.max(class_scores, axis=1)
        class_ids = np.argmax(class_scores, axis=1)

        # 过滤低置信度
        mask = max_scores > 0.25
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        print(f"\n置信度 > 0.25 的检测结果:")
        print(f"检测到 {len(boxes)} 个目标:")
        for box, score, cid in zip(boxes[:10], max_scores[:10], class_ids[:10]):  # 只显示前 10 个
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
            print(f"  {name}: {score:.2f} @ cx={box[0]:.1f}, cy={box[1]:.1f}, w={box[2]:.1f}, h={box[3]:.1f}")

if __name__ == '__main__':
    test_pt_model()
    test_onnx_model()
