"""
从 .pt 文件导出 ONNX 模型。
如果已有的 .onnx 文件在 Linux 上有兼容性问题，在此重新导出即可。

依赖:
  pip install ultralytics

用法:
  python export_onnx.py
"""
import os
import sys

# ========================================
# 修改区
# ========================================
# .pt 模型列表
PT_MODELS = [
    '../models/best_n.pt',
    '../models/best_s.pt',
]

# 导出参数
IMG_SIZE = 640
OPSET = 19          # rknn v2.3.2 最高支持 opset 19
SIMPLIFY = True     # 是否用 onnx-simplify 简化模型


def export(pt_path):
    """将 .pt 导出为 .onnx"""
    onnx_path = pt_path.replace('.pt', '.onnx')

    print(f'\n{"="*50}')
    print(f'导出: {pt_path} -> {onnx_path}')
    print(f'{"="*50}')

    if not os.path.exists(pt_path):
        print(f'跳过: {pt_path} 不存在')
        return False

    from ultralytics import YOLO

    model = YOLO(pt_path)
    model.export(
        format='onnx',
        imgsz=IMG_SIZE,
        opset=OPSET,
        simplify=SIMPLIFY,
    )

    # ultralytics 导出的 onnx 默认在 .pt 同目录，文件名 best_n.onnx
    # 确认导出成功
    if os.path.exists(onnx_path):
        size_mb = os.path.getsize(onnx_path) / (1024 * 1024)
        print(f'导出成功: {onnx_path} ({size_mb:.1f} MB)')
        return True
    else:
        print(f'导出失败: 未找到 {onnx_path}')
        return False


if __name__ == '__main__':
    success = 0
    for pt in PT_MODELS:
        if export(pt):
            success += 1
    print(f'\n导出完成: {success}/{len(PT_MODELS)} 成功')
