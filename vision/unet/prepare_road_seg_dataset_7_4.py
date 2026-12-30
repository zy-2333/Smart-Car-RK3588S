#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""7_4_data 数据集整理"""
from __future__ import annotations
import random, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List
import cv2, numpy as np

SRC_IMAGE_DIR = Path(__file__).resolve().parents[0] / 'data/7_4_data/images'
SRC_MASK_DIR = Path(__file__).resolve().parents[0] / 'data/7_4_data/labels'
OUTPUT_ROOT = Path(__file__).resolve().parents[0] / 'data/road_dataset_7_4'
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
RANDOM_SEED = 42
IMAGE_SUFFIXES, MASK_SUFFIXES = {'.jpg','.jpeg','.png'}, {'.png'}

@dataclass
class SplitResult:
    train: List[str]; val: List[str]; test: List[str]

def main() -> None:
    if not SRC_IMAGE_DIR.exists() or not SRC_MASK_DIR.exists():
        raise FileNotFoundError('数据目录不存在')
    if OUTPUT_ROOT.exists(): shutil.rmtree(OUTPUT_ROOT)
    for split in ('train','val','test'):
        (OUTPUT_ROOT/'images'/split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT/'masks'/split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT/'split_files').mkdir(parents=True, exist_ok=True)

    imgs = {p.stem:p for p in SRC_IMAGE_DIR.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES}
    msks = {p.stem:p for p in SRC_MASK_DIR.iterdir() if p.suffix.lower() in MASK_SUFFIXES}
    paired = sorted(set(imgs) & set(msks))
    if not paired: raise RuntimeError('无配对样本')

    random.seed(RANDOM_SEED)
    stems = sorted(paired); random.shuffle(stems)
    n, nt, nv = len(stems), int(round(len(stems)*TRAIN_RATIO)), int(round(len(stems)*VAL_RATIO))
    if nt+nv > n: nv = max(0, n-nt)
    splits = {'train': stems[:nt], 'val': stems[nt:nt+nv], 'test': stems[nt+nv:]}

    for sn, sl in splits.items():
        for s in sl:
            shutil.copy2(imgs[s], OUTPUT_ROOT/'images'/sn/imgs[s].name)
            m = cv2.imread(str(msks[s]), cv2.IMREAD_GRAYSCALE)
            cv2.imwrite(str(OUTPUT_ROOT/'masks'/sn/f'{s}.png'), ((m>0)*255).astype(np.uint8))

    (OUTPUT_ROOT/'split_summary.txt').write_text(
        f'7_4 dataset\npaired={len(paired)}\ntrain/val/test={len(splits["train"])}/{len(splits["val"])}/{len(splits["test"])}')
    print(f'[OK] 7_4 数据整理完成: paired={len(paired)} train/val/test={len(splits["train"])}/{len(splits["val"])}/{len(splits["test"])}')

if __name__ == '__main__': main()
