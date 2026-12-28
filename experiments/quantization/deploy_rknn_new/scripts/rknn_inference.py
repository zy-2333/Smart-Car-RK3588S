"""
RK3588S RKNN 推理脚本
在 OrangePi 5 (RK3588S) 上运行，需要安装 rknn-lite2:
  pip install rknn-lite2

支持：
- 单张图片推理
- 视频流推理（USB 摄像头 / 视频文件）
- 帧率统计

用法:
  # 单张图片
  python rknn_inference.py --model ../models/best_n_int8.rknn --image test.jpg

  # 视频流
  python rknn_inference.py --model ../models/best_n_int8.rknn --video 0

  # 视频文件
  python rknn_inference.py --model ../models/best_n_int8.rknn --video test.mp4
"""
import os
import sys
import time
import argparse
import numpy as np
import cv2

# 板子上用 rknn-lite2，PC 上用 rknn-toolkit2
try:
    from rknnlite.api import RKNNLite
except ImportError:
    from rknn.api import RKNNLite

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
    predictions = predictions.T  # [8400, 13] -> [13, 8400] 不对，应该是 [num_classes+4, num_anchors] -> [num_anchors, num_classes+4]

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


def run_image(rknn, image_path, show=True):
    """单张图片推理"""
    img = cv2.imread(image_path)
    if img is None:
        print(f'无法读取图片: {image_path}')
        return

    t0 = time.time()
    boxes, scores, class_ids = infer_image(rknn, img)
    t1 = time.time()

    print(f'推理耗时: {(t1-t0)*1000:.1f} ms')
    print(f'检测到 {len(boxes)} 个目标:')
    for box, score, cid in zip(boxes, scores, class_ids):
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        print(f'  {name}: {score:.2f} @ [{int(box[0])},{int(box[1])},{int(box[2])},{int(box[3])}]')

    result_img = draw_results(img.copy(), boxes, scores, class_ids)

    if show:
        cv2.imshow('RKNN Detection', result_img)
        cv2.waitKey(0)
        cv2.destroyAllWindows()

    return result_img


def run_video(rknn, video_source, show=True):
    """视频流推理"""
    if video_source.isdigit():
        cap = cv2.VideoCapture(int(video_source))
    else:
        cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print(f'无法打开视频: {video_source}')
        return

    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f'视频: {w}x{h} @ {fps:.1f} fps')

    frame_count = 0
    total_time = 0
    fps_list = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        t0 = time.time()
        boxes, scores, class_ids = infer_image(rknn, frame)
        t1 = time.time()

        infer_time = t1 - t0
        total_time += infer_time
        frame_count += 1
        current_fps = 1.0 / infer_time if infer_time > 0 else 0
        fps_list.append(current_fps)

        result_frame = draw_results(frame.copy(), boxes, scores, class_ids)
        cv2.putText(result_frame, f'FPS: {current_fps:.1f}', (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if show:
            cv2.imshow('RKNN Video Detection', result_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

        if frame_count % 100 == 0:
            avg_fps = frame_count / total_time
            print(f'帧 {frame_count}, 平均 FPS: {avg_fps:.1f}')

    cap.release()
    if show:
        cv2.destroyAllWindows()

    if frame_count > 0:
        avg_fps = frame_count / total_time
        print(f'\n=== 统计 ===')
        print(f'总帧数: {frame_count}')
        print(f'平均推理 FPS: {avg_fps:.1f}')
        print(f'平均推理耗时: {total_time/frame_count*1000:.1f} ms')


def main():
    parser = argparse.ArgumentParser(description='RK3588S RKNN 推理')
    parser.add_argument('--model', type=str, required=True, help='RKNN 模型路径')
    parser.add_argument('--image', type=str, default=None, help='输入图片路径')
    parser.add_argument('--video', type=str, default=None, help='视频路径或摄像头 ID')
    parser.add_argument('--no-show', action='store_true', help='不显示画面')
    args = parser.parse_args()

    if not args.image and not args.video:
        print('请指定 --image 或 --video')
        return

    rknn = load_rknn_model(args.model)

    if args.image:
        run_image(rknn, args.image, show=not args.no_show)
    elif args.video:
        run_video(rknn, args.video, show=not args.no_show)

    rknn.release()


if __name__ == '__main__':
    main()
