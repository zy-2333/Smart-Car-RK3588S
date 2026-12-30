#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

onnx_path = Path(__file__).resolve().parents[1] / 'data/artifacts/road_unet/road_unet_224.onnx'
input_dir = Path(__file__).resolve().parents[1] / 'data/images'
out_dir = Path(__file__).resolve().parents[1] / 'data/images/outputs'
out_dir.mkdir(parents=True, exist_ok=True)

mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
input_size = 224
threshold = 0.5

sess = ort.InferenceSession(str(onnx_path), providers=['CPUExecutionProvider'])
in_name = sess.get_inputs()[0].name

imgs = sorted([p for p in input_dir.iterdir() if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}])
if not imgs:
    raise SystemExit('No images found')

count = 0
for p in imgs:
    bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if bgr is None:
        continue
    h, w = bgr.shape[:2]

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    x = (x - mean) / std
    x = np.transpose(x, (2, 0, 1))[None, ...]

    out = sess.run(None, {in_name: x})[0]
    logit = out[0, 0]
    prob = 1.0 / (1.0 + np.exp(-logit))
    mask = (prob > threshold).astype(np.uint8) * 255
    mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_NEAREST)

    overlay = cv2.addWeighted(bgr, 0.7, cv2.applyColorMap(mask, cv2.COLORMAP_JET), 0.3, 0)

    cv2.imwrite(str(out_dir / f'{p.stem}_mask.png'), mask)
    cv2.imwrite(str(out_dir / f'{p.stem}_overlay.jpg'), overlay)
    count += 1

print(f'ONNX inference done. images={count}, output_dir={out_dir}')
