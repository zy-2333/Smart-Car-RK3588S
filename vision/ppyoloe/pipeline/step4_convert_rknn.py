#!/usr/bin/env python3
"""
================================================================================
  Step 4: ONNX → RKNN 模型转换 (INT8量化)
================================================================================
  功能:
    将 RKNN 优化过的 ONNX 模型转换为 RK3588 NPU 可用的 RKNN 格式，
    使用 INT8 量化减小模型体积并加速推理。

  用法:
    # 需要在安装了 RKNN-Toolkit2 的环境中运行
    python3 step4_convert_rknn.py
    # 或指定虚拟环境:
    /path/to/venv_rknn/bin/python3 step4_convert_rknn.py

  输入: ONNX_MODEL_PATH
  输出: RKNN_OUTPUT_PATH

  依赖: RKNN-Toolkit2 (rknn)
================================================================================
"""

import os, sys

# ==============================================================================
#  >>> 参数修改区 <<<
# ==============================================================================

# ---- 模型路径 ----
ONNX_MODEL_PATH  = "../ppyoloe_custom.onnx"      # ONNX 模型路径 (step3输出)
RKNN_OUTPUT_PATH = "../ppyoloe_custom.rknn"      # RKNN 输出路径

# ---- 转换参数 ----
TARGET_PLATFORM  = "rk3588"                      # 目标平台: rk3588, rk3566等
DO_QUANTIZATION  = True                          # 是否 INT8 量化 (推荐True)
CALIB_DATASET    = "../calib_dataset.txt"        # 校准图片列表 (一行一个绝对路径)
                                                 # 设为 "" 则自动从 data_coco/train 生成

# ---- 预处理参数 (与训练一致, 通常无需修改) ----
MEAN_VALUES      = [0, 0, 0]                     # 归一化均值
STD_VALUES       = [255, 255, 255]              # 归一化标准差
INPUT_SHAPE      = [1, 3, 640, 640]             # 输入尺寸 [batch, C, H, W]

# ---- 校准集生成参数 ----
CALIB_TRAIN_DIR  = "../data_coco/train"          # 训练图片目录
CALIB_COUNT      = 150                           # 校准图片数量 (100-200张即可)

# ==============================================================================
#  以下是脚本逻辑
# ==============================================================================


def generate_calib_dataset():
    """自动生成校准图片列表"""
    if CALIB_DATASET and os.path.exists(CALIB_DATASET):
        with open(CALIB_DATASET) as f:
            count = sum(1 for _ in f)
        print(f"[INFO] 使用已有校准集: {CALIB_DATASET} ({count} 张)")
        return CALIB_DATASET

    if not os.path.isdir(CALIB_TRAIN_DIR):
        print(f"[ERROR] 训练图片目录不存在: {CALIB_TRAIN_DIR}")
        print(f"        请设置 CALIB_TRAIN_DIR 或手动创建 {CALIB_DATASET}")
        sys.exit(1)

    # 从训练集中选取前 CALIB_COUNT 张图片
    calib_path = os.path.join(os.path.dirname(__file__), "calib_dataset.txt")
    calib_path = os.path.abspath(calib_path)

    imgs = sorted([
        f for f in os.listdir(CALIB_TRAIN_DIR)
        if f.lower().endswith(('.jpg', '.jpeg', '.png'))
    ])[:CALIB_COUNT]

    with open(calib_path, 'w') as f:
        for img in imgs:
            f.write(os.path.abspath(os.path.join(CALIB_TRAIN_DIR, img)) + '\n')

    print(f"[INFO] 自动生成校准集: {calib_path} ({len(imgs)} 张)")
    return calib_path


def main():
    print("=" * 60)
    print("  Step 4: ONNX → RKNN 转换")
    print(f"  平台: {TARGET_PLATFORM} | 量化: {'i8' if DO_QUANTIZATION else 'fp16'}")
    print("=" * 60)

    # 检查 rknn 是否可用
    try:
        from rknn.api import RKNN
    except ImportError:
        print("\n[ERROR] 未安装 RKNN-Toolkit2!")
        print("  请在安装了 rknn 的虚拟环境中运行此脚本，例如:")
        print("  /path/to/venv_rknn/bin/python3 step4_convert_rknn.py")
        sys.exit(1)

    # 准备校准集
    calib_file = generate_calib_dataset()

    # 创建 RKNN 对象
    rknn = RKNN(verbose=True)

    # 配置预处理
    print("\n--> Config model (预处理参数)")
    rknn.config(
        mean_values=[MEAN_VALUES],
        std_values=[STD_VALUES],
        target_platform=TARGET_PLATFORM
    )
    print("    done")

    # 加载 ONNX (固定输入尺寸, RKNN 不支持动态batch)
    print(f"\n--> Loading ONNX: {ONNX_MODEL_PATH}")
    ret = rknn.load_onnx(
        model=ONNX_MODEL_PATH,
        inputs=['image'],
        input_size_list=[INPUT_SHAPE]
    )
    if ret != 0:
        print(f"    [ERROR] 加载失败! ret={ret}")
        sys.exit(ret)
    print("    done")

    # 构建 RKNN (量化)
    print(f"\n--> Building RKNN (量化校准集: {calib_file})")
    ret = rknn.build(do_quantization=DO_QUANTIZATION, dataset=calib_file)
    if ret != 0:
        print(f"    [ERROR] 构建失败! ret={ret}")
        sys.exit(ret)
    print("    done")

    # 导出
    print(f"\n--> Exporting: {RKNN_OUTPUT_PATH}")
    ret = rknn.export_rknn(RKNN_OUTPUT_PATH)
    if ret != 0:
        print(f"    [ERROR] 导出失败! ret={ret}")
        sys.exit(ret)

    size_mb = os.path.getsize(RKNN_OUTPUT_PATH) / (1024 * 1024)
    print(f"    done ({size_mb:.1f} MB)")

    # 验证
    print("\n--> 验证 RKNN 模型...")
    rknn2 = RKNN(verbose=False)
    rknn2.load_rknn(RKNN_OUTPUT_PATH)
    print(f"    模型加载成功 ✅")

    rknn.release()
    rknn2.release()

    print(f"\n{'='*60}")
    print(f"  ✅ RKNN 转换完成!")
    print(f"  {RKNN_OUTPUT_PATH} ({size_mb:.1f} MB)")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
