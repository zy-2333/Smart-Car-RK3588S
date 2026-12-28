"""
RKNN 模型全面测试 v3
测试所有模型 × 所有输入格式，找出有效的组合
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
    y = np.copy(x)
    y[:, 0] = x[:, 0] - x[:, 2] / 2
    y[:, 1] = x[:, 1] - x[:, 3] / 2
    y[:, 2] = x[:, 0] + x[:, 2] / 2
    y[:, 3] = x[:, 1] + x[:, 3] / 2
    return y


def nms(boxes, scores, iou_threshold):
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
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


def postprocess(outputs, img_shape, ratio, pad):
    """YOLOv8 后处理"""
    predictions = outputs[0]
    if predictions.ndim == 3:
        predictions = predictions[0]
    predictions = predictions.T  # [8400, 13]

    num_classes = len(CLASS_NAMES)
    boxes = predictions[:, :4]
    class_scores = predictions[:, 4:4 + num_classes]
    max_scores = np.max(class_scores, axis=1)
    class_ids = np.argmax(class_scores, axis=1)

    # 调试信息
    print(f'    [DEBUG] 输出 shape: {predictions.shape}')
    print(f'    [DEBUG] 类别分数范围: {class_scores.min():.6f} ~ {class_scores.max():.6f}')
    print(f'    [DEBUG] 最大置信度: {max_scores.max():.6f}')
    print(f'    [DEBUG] > {CONF_THRESHOLD} 的数量: {np.sum(max_scores > CONF_THRESHOLD)}')

    mask = max_scores > CONF_THRESHOLD
    boxes = boxes[mask]
    max_scores = max_scores[mask]
    class_ids = class_ids[mask]

    if len(boxes) == 0:
        return [], [], []

    boxes_xyxy = xywh_to_xyxy(boxes)
    boxes_xyxy[:, [0, 2]] -= pad[0]
    boxes_xyxy[:, [1, 3]] -= pad[1]
    boxes_xyxy /= ratio
    boxes_xyxy = np.clip(boxes_xyxy, 0, max(img_shape))

    keep = nms(boxes_xyxy, max_scores, NMS_THRESHOLD)
    return boxes_xyxy[keep], max_scores[keep], class_ids[keep]


def draw_results(img, boxes, scores, class_ids, label=''):
    """在图片上绘制检测结果"""
    if label:
        cv2.putText(img, label, (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    for box, score, cid in zip(boxes, scores, class_ids):
        x1, y1, x2, y2 = map(int, box)
        color = COLORS[cid % len(COLORS)]
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        label = f'{name} {score:.2f}'
        cv2.putText(img, label, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    return img


# ========================================
# 输入格式定义
# ========================================
def make_input_uint8(img_rgb):
    """uint8 [0, 255]，NHWC（letterbox 后）"""
    return np.expand_dims(img_rgb, axis=0)

def make_input_float32_01(img_rgb):
    """float32 [0, 1]，NHWC（letterbox 后）"""
    return np.expand_dims(img_rgb.astype(np.float32) / 255.0, axis=0)

def make_input_float32_0255(img_rgb):
    """float32 [0, 255]，NHWC（letterbox 后）"""
    return np.expand_dims(img_rgb.astype(np.float32), axis=0)

def make_input_uint8_no_expand(img_rgb):
    """uint8 [0, 255]，HWC（不加 batch 维，letterbox 后）"""
    return img_rgb

INPUT_FORMATS = [
    ('uint8 letterbox', make_input_uint8),
    ('float32_01 letterbox', make_input_float32_01),
    ('float32_0255 letterbox', make_input_float32_0255),
    ('uint8 no_expand', make_input_uint8_no_expand),
]


def preprocess_simple_resize(img, new_shape=640):
    """简单 resize（不保持宽高比，官方部分示例用法）"""
    img_resized = cv2.resize(img, (new_shape, new_shape), interpolation=cv2.INTER_LINEAR)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    return img_rgb, 1.0, (0, 0)


def make_input_official(img_rgb):
    """官方做法：uint8 [0, 255]，简单 resize，不 letterbox"""
    return np.expand_dims(img_rgb, axis=0)


INPUT_FORMATS_WITH_RESIZE = [
    ('official: uint8 resize', make_input_official),
]


def test_single_image(rknn, img, img_rgb, fmt_name, prepare_fn, output_dir, model_name, img_name):
    """测试单张图片的单个输入格式"""
    img_input = prepare_fn(img_rgb)

    try:
        t0 = time.time()
        outputs = rknn.inference(inputs=[img_input])
        t1 = time.time()
        infer_time = (t1 - t0) * 1000
    except Exception as e:
        print(f'    推理异常: {e}')
        return 0, 0

    boxes, scores, class_ids = postprocess(outputs, img.shape[:2], 1.0, (0, 0))

    # 保存结果图
    result_img = draw_results(img.copy(), boxes, scores, class_ids, fmt_name)
    safe_fmt = fmt_name.replace(' ', '_').replace('[', '').replace(']', '')
    out_path = os.path.join(output_dir, f'{safe_fmt}_{img_name}')
    cv2.imwrite(out_path, result_img)

    return len(boxes), infer_time


def test_model(model_path, image_dir, output_dir):
    """测试单个模型的所有输入格式"""
    model_name = os.path.splitext(os.path.basename(model_path))[0]
    is_int8 = '_int8' in model_path
    model_type = 'INT8' if is_int8 else 'FP16'

    print(f'\n{"="*60}')
    print(f'模型: {model_path} ({model_type})')
    print(f'{"="*60}')

    # 加载模型
    rknn = RKNNLite(verbose=False)
    ret = rknn.load_rknn(model_path)
    if ret != 0:
        print(f'加载失败! 错误码: {ret}')
        return
    ret = rknn.init_runtime()
    if ret != 0:
        print(f'初始化运行时失败! 错误码: {ret}')
        return
    print('模型加载成功')

    # 获取图片列表
    extensions = ('.jpg', '.jpeg', '.png', '.bmp')
    images = sorted([f for f in os.listdir(image_dir) if f.lower().endswith(extensions)])
    print(f'找到 {len(images)} 张图片')

    model_output_dir = os.path.join(output_dir, model_name)
    os.makedirs(model_output_dir, exist_ok=True)

    # 对每种输入格式测试（letterbox）
    results = {}
    for fmt_name, prepare_fn in INPUT_FORMATS:
        print(f'\n  --- 输入格式: {fmt_name} ---')

        total_detections = 0
        total_time = 0
        valid_images = 0

        for img_name in images:
            img_path = os.path.join(image_dir, img_name)
            img = cv2.imread(img_path)
            if img is None:
                continue

            img_letterbox, ratio, pad = letterbox(img, 640)
            img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)

            n_det, t_ms = test_single_image(
                rknn, img, img_rgb, fmt_name, prepare_fn,
                model_output_dir, model_name, img_name)

            total_detections += n_det
            total_time += t_ms
            valid_images += 1

            print(f'    [{img_name}] 检测: {n_det}, 耗时: {t_ms:.1f}ms')

        avg_time = total_time / max(valid_images, 1)
        results[fmt_name] = total_detections
        print(f'\n  [{fmt_name}] 总检测数: {total_detections}, 平均耗时: {avg_time:.1f}ms')

        # 如果这个格式有效，不需要测试其他格式
        if total_detections > 0:
            print(f'\n  >>> 有效格式: {fmt_name} <<<')
            break

    # 如果 letterbox 方式都无效，尝试官方做法（简单 resize）
    if all(v == 0 for v in results.values()):
        print(f'\n  --- 尝试官方做法（简单 resize，不 letterbox）---')
        for fmt_name, prepare_fn in INPUT_FORMATS_WITH_RESIZE:
            print(f'\n  --- 输入格式: {fmt_name} ---')
            total_detections = 0
            total_time = 0
            valid_images = 0

            for img_name in images:
                img_path = os.path.join(image_dir, img_name)
                img = cv2.imread(img_path)
                if img is None:
                    continue

                img_resized, ratio, pad = preprocess_simple_resize(img, 640)

                n_det, t_ms = test_single_image(
                    rknn, img, img_resized, fmt_name, prepare_fn,
                    model_output_dir, model_name, img_name)

                total_detections += n_det
                total_time += t_ms
                valid_images += 1
                print(f'    [{img_name}] 检测: {n_det}, 耗时: {t_ms:.1f}ms')

            avg_time = total_time / max(valid_images, 1)
            results[fmt_name] = total_detections
            print(f'\n  [{fmt_name}] 总检测数: {total_detections}, 平均耗时: {avg_time:.1f}ms')

            if total_detections > 0:
                print(f'\n  >>> 有效格式: {fmt_name} <<<')
                break

    rknn.release()
    return results


def main():
    models = [
        'models/best_n_int8_asym_v210.rknn',
        'models/best_n_int8_v210.rknn',
        'models/best_n_fp16_v210.rknn',
    ]

    image_dir = 'images'
    output_dir = 'results_v3'

    print('='*60)
    print('RKNN 模型全面测试 v3')
    print('测试所有模型 × 所有输入格式')
    print('='*60)

    all_results = {}
    for model_path in models:
        if os.path.exists(model_path):
            results = test_model(model_path, image_dir, output_dir)
            if results:
                all_results[model_path] = results
        else:
            print(f'\n跳过: {model_path} 不存在')

    # 汇总
    print('\n' + '='*60)
    print('汇总:')
    print('='*60)
    for model, results in all_results.items():
        print(f'\n{model}:')
        for fmt, count in results.items():
            status = '✓' if count > 0 else '✗'
            print(f'  {status} {fmt}: {count} 个检测')

    print(f'\n结果保存在: {output_dir}/')
    print('='*60)


if __name__ == '__main__':
    main()
