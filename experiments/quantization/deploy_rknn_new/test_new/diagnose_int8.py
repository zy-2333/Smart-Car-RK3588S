"""
诊断 INT8 量化问题
从 ONNX 重新构建，测试不同 mean/std 配置对 INT8 量化的影响
"""
import numpy as np
import cv2
import os
from rknn.api import RKNN

ONNX_MODEL = '../models/best_n.onnx'
TEST_IMAGE = 'images/door_000164.jpg'
CAL_DATASET = '../cal_data/cal_dataset.txt'
CLASS_NAMES = ['human', 'car', 'coin', 'traffic_light', 'go_and_stop',
               'speed', 'ban', 'door', 'stone']


def letterbox(img, new_shape=640, color=(114, 114, 114)):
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


def analyze_output(outputs, label):
    """分析输出"""
    pred = outputs[0]
    print(f"\n  [{label}]")
    print(f"    shape: {pred.shape}, dtype: {pred.dtype}")
    print(f"    范围: {pred.min():.6f} ~ {pred.max():.6f}")
    print(f"    均值: {pred.mean():.6f}")

    if pred.ndim == 3:
        pred = pred[0]
    pred = pred.T  # [8400, 13]

    boxes = pred[:, :4]
    class_scores = pred[:, 4:]
    max_scores = np.max(class_scores, axis=1)

    print(f"    类别分数范围: {class_scores.min():.6f} ~ {class_scores.max():.6f}")
    print(f"    最大置信度: {max_scores.max():.6f}")
    print(f"    > 0.25: {np.sum(max_scores > 0.25)}, > 0.01: {np.sum(max_scores > 0.01)}, > 0.001: {np.sum(max_scores > 0.001)}")

    # 显示前 3 个最高置信度
    top3_idx = np.argsort(max_scores)[-3:][::-1]
    print(f"    前 3 个最高置信度:")
    for idx in top3_idx:
        cid = np.argmax(class_scores[idx])
        name = CLASS_NAMES[cid] if cid < len(CLASS_NAMES) else str(cid)
        print(f"      {name}: {max_scores[idx]:.6f}")


def test_config(config_name, mean_values, std_values, quantize, img_rgb, cal_dataset=None):
    """测试特定配置"""
    print(f"\n{'='*60}")
    print(f"配置: {config_name}")
    print(f"  mean={mean_values}, std={std_values}, quantize={quantize}")
    print(f"{'='*60}")

    rknn = RKNN(verbose=False)

    # 配置
    if mean_values is not None:
        rknn.config(
            mean_values=mean_values,
            std_values=std_values,
            target_platform='rk3588',
        )
    else:
        rknn.config(target_platform='rk3588')

    # 加载 ONNX
    ret = rknn.load_onnx(model=ONNX_MODEL)
    if ret != 0:
        print(f"加载 ONNX 失败! 错误码: {ret}")
        return

    # 构建
    if quantize:
        ret = rknn.build(do_quantization=True, dataset=cal_dataset)
    else:
        ret = rknn.build(do_quantization=False)

    if ret != 0:
        print(f"构建失败! 错误码: {ret}")
        return

    # 初始化运行时
    ret = rknn.init_runtime(target='rk3588')
    if ret != 0:
        print(f"初始化运行时失败! 错误码: {ret}")
        return

    # 测试不同的输入格式
    # 方式 1: uint8 [0, 255]
    input_uint8 = np.expand_dims(img_rgb, axis=0)
    outputs = rknn.inference(inputs=[input_uint8])
    analyze_output(outputs, "uint8 [0,255]")

    # 方式 2: float32 [0, 1]（归一化后）
    img_norm = img_rgb.astype(np.float32) / 255.0
    input_float_norm = np.expand_dims(img_norm, axis=0)
    outputs = rknn.inference(inputs=[input_float_norm])
    analyze_output(outputs, "float32 [0,1]")

    # 方式 3: float32 [0, 255]
    img_float = img_rgb.astype(np.float32)
    input_float_raw = np.expand_dims(img_float, axis=0)
    outputs = rknn.inference(inputs=[input_float_raw])
    analyze_output(outputs, "float32 [0,255]")

    rknn.release()


def main():
    if not os.path.exists(ONNX_MODEL):
        print(f"ONNX 模型不存在: {ONNX_MODEL}")
        return
    if not os.path.exists(TEST_IMAGE):
        print(f"测试图片不存在: {TEST_IMAGE}")
        return
    if not os.path.exists(CAL_DATASET):
        print(f"校准数据集不存在: {CAL_DATASET}")
        return

    img = cv2.imread(TEST_IMAGE)
    print(f"原图 shape: {img.shape}")
    img_letterbox, ratio, pad = letterbox(img, 640)
    img_rgb = cv2.cvtColor(img_letterbox, cv2.COLOR_BGR2RGB)
    print(f"letterbox 后 shape: {img_letterbox.shape}")

    # 配置 1: 有 mean/std，INT8 量化（当前方式）
    test_config(
        "有 mean/std + INT8 量化",
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        quantize=True,
        img_rgb=img_rgb,
        cal_dataset=CAL_DATASET,
    )

    # 配置 2: 无 mean/std，INT8 量化
    test_config(
        "无 mean/std + INT8 量化",
        mean_values=None,
        std_values=None,
        quantize=True,
        img_rgb=img_rgb,
        cal_dataset=CAL_DATASET,
    )

    # 配置 3: 有 mean/std，FP16（对照组）
    test_config(
        "有 mean/std + FP16",
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        quantize=False,
        img_rgb=img_rgb,
    )

    # 配置 4: 无 mean/std，FP16（对照组）
    test_config(
        "无 mean/std + FP16",
        mean_values=None,
        std_values=None,
        quantize=False,
        img_rgb=img_rgb,
    )

    print(f"\n{'='*60}")
    print("诊断完成!")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
