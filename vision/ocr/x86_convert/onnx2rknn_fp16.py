#!/usr/bin/env python3
"""
ONNX转RKNN (FP16，不量化)
"""
from rknn.api import RKNN

MODELS = [
    {
        'name': 'det',
        'onnx': './onnx_models/det_sim.onnx',
        'input_shape': [1, 3, 480, 480],
    },
    # cls模型有兼容性问题，跳过
    # {
    #     'name': 'cls',
    #     'onnx': './onnx_models/cls_sim.onnx',
    #     'input_shape': [1, 3, 48, 192],
    # },
    {
        'name': 'rec',
        'onnx': './onnx_models/rec_sim.onnx',
        'input_shape': [1, 3, 48, 320],
    },
]

for m in MODELS:
    print(f"\n[{m['name']}]")
    print("-" * 40)

    rknn = RKNN(verbose=True)

    # 配置
    rknn.config(target_platform='rk3588')

    # 加载ONNX
    ret = rknn.load_onnx(
        model=m['onnx'],
        inputs=['x'],
        input_size_list=[m['input_shape']]
    )
    if ret != 0:
        print(f"✗ 加载失败")
        rknn.release()
        continue

    # 构建FP16
    ret = rknn.build(do_quantization=False)
    if ret != 0:
        print(f"✗ 构建失败")
        rknn.release()
        continue

    # 导出
    out_file = f"./rknn_models/{m['name']}.rknn"
    ret = rknn.export_rknn(out_file)
    if ret == 0:
        print(f"✓ 成功: {out_file}")
    else:
        print(f"✗ 导出失败")

    rknn.release()

print("\n完成!")
