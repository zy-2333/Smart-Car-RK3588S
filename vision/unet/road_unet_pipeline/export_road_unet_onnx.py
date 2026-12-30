#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明
--------
将训练好的 road 分割 U-Net 权重导出为 ONNX，并做基础有效性检查。

脚本完成的工作：
1) 加载 best_model.pth
2) 构建与训练一致的 UNetSmall
3) 导出固定输入尺寸 ONNX（NCHW, 1x3xHxW）
4) 用 onnx checker 验证模型结构

可修改参数（优先改这里）
------------------------
"""

from __future__ import annotations

from pathlib import Path

import onnx
import torch

from model_def import UNetSmall


# ==============================
# 修改区：路径与导出参数
# ==============================

CKPT_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_5_and_7_20260704/best_model.pth'
ONNX_OUT_PATH = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet_5_and_7_20260704/road_unet_224.onnx'
INPUT_SIZE = 224
OPSET_VERSION = 12


def load_model(ckpt_path: Path) -> UNetSmall:
    ckpt = torch.load(str(ckpt_path), map_location='cpu')
    model_base = ckpt.get('model_base', 32) if isinstance(ckpt, dict) else 32
    model = UNetSmall(in_channels=3, out_channels=1, base=model_base)
    state = ckpt['model_state_dict'] if isinstance(ckpt, dict) and 'model_state_dict' in ckpt else ckpt
    model.load_state_dict(state)
    model.eval()
    return model


def export_onnx(model: UNetSmall, output_path: Path, input_size: int) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dummy = torch.randn(1, 3, input_size, input_size, dtype=torch.float32)

    torch.onnx.export(
        model,
        dummy,
        str(output_path),
        export_params=True,
        opset_version=OPSET_VERSION,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=None,
    )

    m = onnx.load(str(output_path))
    onnx.checker.check_model(m)


if __name__ == '__main__':
    if not CKPT_PATH.exists():
        raise FileNotFoundError(f'权重不存在: {CKPT_PATH}')

    model = load_model(CKPT_PATH)
    export_onnx(model, ONNX_OUT_PATH, INPUT_SIZE)

    print('[OK] ONNX 导出成功')
    print(f'ckpt : {CKPT_PATH}')
    print(f'onnx : {ONNX_OUT_PATH}')
