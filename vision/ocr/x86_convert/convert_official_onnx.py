#!/usr/bin/env python3
"""
官方ONNX模型转RKNN (FP16)
"""
from rknn.api import RKNN

MODELS = [
    {
        'name': 'det',
        'onnx': './official_onnx/ppocrv4_det.onnx',
        'input_shape': [1, 3, 480, 480],
        'input_name': 'x',
    },
    {
        'name': 'rec',
        'onnx': './official_onnx/ppocrv4_rec.onnx',
        'input_shape': [1, 3, 48, 320],
        'input_name': 'x',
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
        inputs=[m['input_name']],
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
