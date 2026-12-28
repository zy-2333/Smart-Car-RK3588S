"""
本地测试 RKNN 模型（用 rknn-toolkit2 而不是 rknn-lite2）
"""
import numpy as np
import cv2
import os

TEST_IMAGE = 'cal_data/images/door_000164.jpg'
CLASS_NAMES = ['human', 'car', 'coin', 'traffic_light', 'go_and_stop',
               'speed', 'ban', 'door', 'stone']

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

def test_rknn_model():
    """测试 RKNN 模型"""
    print("=" * 50)
    print("测试 RKNN 模型 (rknn-toolkit2)")
    print("=" * 50)

    from rknn.api import RKNN

    for rknn_file in ['models/best_n_int8.rknn', 'models/best_s_int8.rknn']:
        if not os.path.exists(rknn_file):
            print(f"跳过: {rknn_file} 不存在")
            continue

        print(f"\n模型: {rknn_file}")

        # 加载模型
        rknn = RKNN(verbose=False)
        ret = rknn.load_rknn(rknn_file)
        if ret != 0:
            print(f"加载失败! 错误码: {ret}")
            continue

        ret = rknn.init_runtime()
        if ret != 0:
            print(f"初始化运行时失败! 错误码: {ret}")
            continue

        # 预处理（与 rknn_inference.py 一致）
        img = cv2.imread(TEST_IMAGE)
        print(f"原图 shape: {img.shape}")

        img_letterbox, ratio, pad = letterbox(img, 640)
        print(f"letterbox 后 shape: {img_letterbox.shape}")
        print(f"ratio: {ratio}, pad: {pad}")

        img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
        img_input = np.expand_dims(img_rgb, axis=0)
        print(f"输入 shape: {img_input.shape}")
        print(f"输入范围: {img_input.min()} ~ {img_input.max()}")

        # 推理
        outputs = rknn.inference(inputs=[img_input])
        pred = outputs[0]  # [1, 13, 8400]
        print(f"输出 shape: {pred.shape}")
        print(f"输出范围: {pred.min():.3f} ~ {pred.max():.3f}")
        print(f"输出均值: {pred.mean():.3f}")
        print(f"输出 dtype: {pred.dtype}")

        # 后处理
        pred = pred[0]  # [13, 8400]
        pred = pred.T  # [8400, 13]

        boxes = pred[:, :4]
        class_scores = pred[:, 4:]

        print(f"\n类别分数统计:")
        print(f"  min: {class_scores.min():.3f}")
        print(f"  max: {class_scores.max():.3f}")
        print(f"  mean: {class_scores.mean():.3f}")
        print(f"  非零数量: {np.count_nonzero(class_scores)}")

        # 检查前 5 个 anchor
        print(f"\n前 5 个 anchor 的类别分数:")
        print(class_scores[:5])

        # 过滤低置信度
        max_scores = np.max(class_scores, axis=1)
        class_ids = np.argmax(class_scores, axis=1)

        mask = max_scores > 0.25
        boxes = boxes[mask]
        max_scores = max_scores[mask]
        class_ids = class_ids[mask]

        print(f"\n置信度 > 0.25 的检测结果:")
        print(f"检测到 {len(boxes)} 个目标:")
        for box, score, cid in zip(boxes[:10], max_scores[:10], class_ids[:10]):
            name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
            print(f"  {name}: {score:.2f} @ cx={box[0]:.1f}, cy={box[1]:.1f}, w={box[2]:.1f}, h={box[3]:.1f}")

        rknn.release()

if __name__ == '__main__':
    test_rknn_model()
