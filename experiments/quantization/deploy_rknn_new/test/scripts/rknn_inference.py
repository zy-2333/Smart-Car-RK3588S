"""
RK3588S RKNN 推理脚本（测试版）
在 OrangePi 5 上运行，需要 rknn-lite2 + opencv-python

用法:
  python rknn_inference.py --model ../models/best_n_int8.rknn --image ../images/test.jpg
  python rknn_inference.py --model ../models/best_n_int8.rknn --dir ../images/
"""
import os
import sys
import time
import argparse
import numpy as np
import cv2

# 板子上用 rknn-lite2
from rknnlite.api import RKNNLite

# ========================================
# 类别名称（与训练时一致）
# ========================================
CLASS_NAMES = ['human', 'car', 'coin', 'traffic_light', 'go_and_stop',
               'speed', 'ban', 'door', 'stone']

# 颜色表 (BGR)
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

# 推理参数
INPUT_SIZE = 640
CONF_THRESHOLD = 0.25
NMS_THRESHOLD = 0.45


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


def postprocess(outputs, img_shape, ratio, pad, conf_thres, nms_thres):
    """
    YOLOv8 后处理
    outputs: 模型输出，shape [1, num_classes+4, num_anchors]
    """
    predictions = outputs[0]  # [1, 13, 8400] -> [8400, 13]

    if predictions.ndim == 3:
        predictions = predictions[0]  # 去掉 batch 维
    predictions = predictions.T  # [num_classes+4, num_anchors] -> [num_anchors, num_classes+4]

    # 如果 shape 是 [num_classes+4, num_anchors]，转置
    if predictions.shape[0] < predictions.shape[1]:
        predictions = predictions.T  # -> [num_anchors, num_classes+4]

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


def load_rknn_model(model_path):
    """加载 RKNN 模型"""
    rknn = RKNNLite(verbose=False)
    print(f'--> 加载模型: {model_path}')
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        exit(1)
    ret = rknn.init_runtime()
    if ret != 0:
        print(f'初始化运行时失败! 错误码: {ret}')
        exit(1)
    print('模型加载成功')
    return rknn


def infer_image(rknn, img):
    """单张图片推理"""
    img_letterbox, ratio, pad = letterbox(img, INPUT_SIZE)
    img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
    img_input = np.expand_dims(img_rgb, axis=0)

    outputs = rknn.inference(inputs=[img_input])
    boxes, scores, class_ids = postprocess(
        outputs, img.shape[:2], ratio, pad, CONF_THRESHOLD, NMS_THRESHOLD)

    return boxes, scores, class_ids


def run_single_image(rknn, image_path, output_dir=None):
    """单张图片推理并保存结果"""
    img = cv2.imread(image_path)
    if img is None:
        print(f'无法读取图片: {image_path}')
        return

    t0 = time.time()
    boxes, scores, class_ids = infer_image(rknn, img)
    t1 = time.time()

    infer_time = (t1 - t0) * 1000
    print(f'\n图片: {os.path.basename(image_path)}')
    print(f'推理耗时: {infer_time:.1f} ms')
    print(f'检测到 {len(boxes)} 个目标:')
    for box, score, cid in zip(boxes, scores, class_ids):
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        print(f'  {name}: {score:.2f} @ [{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}]')

    # 绘制结果
    result_img = draw_results(img.copy(), boxes, scores, class_ids)

    # 保存结果
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
        out_path = os.path.join(output_dir, os.path.basename(image_path))
        cv2.imwrite(out_path, result_img)
        print(f'结果保存到: {out_path}')

    return infer_time


def run_batch(rknn, image_dir, output_dir=None):
    """批量推理目录下所有图片"""
    extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    images = [f for f in os.listdir(image_dir) if f.lower().endswith(extensions)]
    images.sort()

    if not images:
        print(f'目录中没有图片: {image_dir}')
        return

    print(f'找到 {len(images)} 张图片')

    total_time = 0
    for img_name in images:
        img_path = os.path.join(image_dir, img_name)
        infer_time = run_single_image(rknn, img_path, output_dir)
        if infer_time:
            total_time += infer_time

    if images:
        avg_time = total_time / len(images)
        print(f'\n{"="*50}')
        print(f'平均推理耗时: {avg_time:.1f} ms ({1000/avg_time:.1f} FPS)')
        print(f'{"="*50}')


def main():
    parser = argparse.ArgumentParser(description='RK3588S RKNN 推理测试')
    parser.add_argument('--model', type=str, required=True, help='RKNN 模型路径')
    parser.add_argument('--image', type=str, default=None, help='单张图片路径')
    parser.add_argument('--dir', type=str, default=None, help='图片目录')
    parser.add_argument('--output', type=str, default=None, help='结果保存目录')
    args = parser.parse_args()

    if not args.image and not args.dir:
        print('请指定 --image 或 --dir')
        return

    rknn = load_rknn_model(args.model)

    if args.image:
        run_single_image(rknn, args.image, args.output)
    elif args.dir:
        run_batch(rknn, args.dir, args.output)

    rknn.release()
    print('\n测试完成!')


if __name__ == '__main__':
    main()
