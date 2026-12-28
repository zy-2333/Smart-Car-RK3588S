"""
测试所有 RKNN 模型（量化 + 不量化）v2
修复 INT8 模型输入格式问题
在 OrangePi 5 上运行
"""
import os
import sys
import time
import numpy as np
import cv2
from rknnlite.api import RKNNLite

# ========================================
# 配置
# ========================================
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


def xywh_to_xyxy(x):
    """中心点格式转角点格式"""
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms(boxes, scores, iou_threshold):
    """非极大值抑制"""
    x1 = boxes[:, 0]
    y1 = boxes[:, 1]
    x2 = boxes[:, 2]
    y2 = boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)

    order = scores.argsort()[::-1]
    keep = []

    while order.size > 0:
        i = order[0]
        keep.append(i)
        if order.size == 1:
            break

        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])

        w = np.maximum(0, xx2 - xx1)
        h = np.maximum(0, yy2 - yy1)
        inter = w * h
        iou = inter / (areas[i] + areas[order[1:]] - inter)

        inds = np.where(iou <= iou_threshold)[0]
        order = order[inds + 1]

    return keep


def postprocess(outputs, img_shape, ratio, pad, conf_thres=0.25, nms_thres=0.45):
    """YOLOv8 后处理"""
    predictions = outputs[0]  # [1, 13, 8400]

    if predictions.ndim == 3:
        predictions = predictions[0]  # [13, 8400]
    predictions = predictions.T  # [8400, 13]

    num_classes = len(CLASS_NAMES)

    # 提取框和类别分数
    boxes = predictions[:, :4]  # cx, cy, w, h
    class_scores = predictions[:, 4:4 + num_classes]

    # 每个 anchor 的最大类别分数
    max_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)

    # 过滤低置信度
    mask = max_scores > conf_thres
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]

    if len(boxes) == 0:
        return [], [], []

    # xywh -> xyxy
    boxes_xyxy = xywh_to_xyxy(boxes)

    # 还原到原图坐标
    boxes_xyxy[:, [0, 2]] -= pad[0]
    boxes_xyxy[:, [1, 3]] -= pad[1]
    boxes_xyxy /= ratio
    boxes_xyxy = np.clip(boxes_xyxy, 0, max(img_shape))

    # 按类别分组做 NMS
    keep = nms(boxes_xyxy, max_scores, nms_thres)

    return boxes_xyxy[keep], max_scores[keep], class_ids[keep]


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


def prepare_input_uint8(img_rgb):
    """准备 uint8 输入 [0, 255]"""
    return np.expand_dims(img_rgb, axis=0)


def prepare_input_float32_normalized(img_rgb):
    """准备 float32 输入 [0, 1]"""
    img_norm = img_rgb.astype(np.float32) / 255.0
    return np.expand_dims(img_norm, axis=0)


def prepare_input_float32_raw(img_rgb):
    """准备 float32 输入 [0, 255]"""
    img_float = img_rgb.astype(np.float32)
    return np.expand_dims(img_float, axis=0)


def test_model(model_path, image_dir, output_dir):
    """测试单个模型，尝试不同的输入格式"""
    print(f'\n{"="*60}')
    print(f'模型: {model_path}')
    print(f'{"="*60}')

    # 判断是 INT8 还是 FP16
    is_int8 = '_int8' in model_path
    model_type = 'INT8' if is_int8 else 'FP16'

    # 加载模型
    rknn = RKNNLite(verbose=False)
    print(f'--> 加载模型: {model_path}')
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        return

    ret = rknn.init_runtime()
    if ret != 0:
        print(f'初始化运行时失败! 错误码: {ret}')
        return

    print(f'模型加载成功 ({model_type})')

    # 创建输出目录
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    model_output_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    # 获取图片列表
    extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    images = [f for f in os.listdir(image_dir) if f.lower().endswith(extensions)]
    images.sort()

    print(f'找到 {len(images)} 张图片')

    # 根据模型类型选择输入格式
    # INT8 模型: 尝试 float32 [0,1]（让 runtime 处理量化）
    # FP16 模型: 使用 uint8 [0,255]（和之前一样）
    if is_int8:
        input_formats = [
            ('float32 [0,1]', prepare_input_float32_normalized),
            ('uint8 [0,255]', prepare_input_uint8),
            ('float32 [0,255]', prepare_input_float32_raw),
        ]
    else:
        input_formats = [
            ('uint8 [0,255]', prepare_input_uint8),
        ]

    for fmt_name, prepare_fn in input_formats:
        print(f'\n--- 测试输入格式: {fmt_name} ---')

        total_time = 0
        total_detections = 0

        for i, img_name in enumerate(images):
            img_path = os.path.join(image_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                print(f'无法读取: {img_path}')
                continue

            # 预处理
            img_letterbox, ratio, pad = letterbox(img, 640)
            img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
            img_input = prepare_fn(img_rgb)

            # 推理
            t0 = time.time()
            outputs = rknn.inference(inputs=[img_input])
            t1 = time.time()
            infer_time = (t1 - t0) * 1000

            # 后处理
            boxes, scores, class_ids = postprocess(
                outputs, img.shape[:2], ratio, pad)

            total_time += infer_time
            total_detections += len(boxes)

            # 打印结果
            print(f'\n  [{i+1}/{len(images)}] {img_name}')
            print(f'    推理耗时: {infer_time:.1f} ms')
            print(f'    检测到 {len(boxes)} 个目标:')
            for box, score, cid in zip(boxes, scores, class_ids):
                name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
                print(f'      {name}: {score:.2f} @ [{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}]')

            # 绘制并保存结果
            result_img = draw_results(img.copy(), boxes, scores, class_ids)
            suffix = fmt_name.replace(' ', '_').replace('[', '').replace(']', '')
            out_path = os.path.join(model_output_dir, f'{suffix}_{img_name}')
            cv2.imwrite(out_path, result_img)

        # 统计
        if images:
            avg_time = total_time / len(images)
            print(f'\n  [{fmt_name}] 平均推理耗时: {avg_time:.1f} ms ({1000/avg_time:.1f} FPS), 总检测数: {total_detections}')

        # 如果找到有效的输入格式，不需要继续测试
        if total_detections > 0:
            print(f'\n  >>> 有效输入格式: {fmt_name} <<<')
            break

    rknn.release()


def main():
    # 测试所有模型
    models = [
        'models/best_n_int8.rknn',
        'models/best_n_fp16.rknn',
        'models/best_s_int8.rknn',
        'models/best_s_fp16.rknn',
    ]

    image_dir = 'images'
    output_dir = 'results'

    print('='*60)
    print('RKNN 模型测试 v2（自动检测有效输入格式）')
    print('='*60)

    for model_path in models:
        if os.path.exists(model_path):
            test_model(model_path, image_dir, output_dir)
        else:
            print(f'\n跳过: {model_path} 不存在')

    print('\n' + '='*60)
    print('全部测试完成!')
    print(f'结果保存在: {output_dir}/')
    print('='*60)


if __name__ == '__main__':
    main()
