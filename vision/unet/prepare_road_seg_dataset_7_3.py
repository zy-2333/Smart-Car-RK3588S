#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
将 7_3 数据集（images + labels）整理为 train/val/test 结构。
掩码值 [0,38] → 归一化为 [0,255]。
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np


# ==============================
# 修改区
# ==============================

SRC_IMAGE_DIR = Path(__file__).resolve().parents[0] / 'data/7_3/images'
SRC_MASK_DIR = Path(__file__).resolve().parents[0] / 'data/7_3/labels'
OUTPUT_ROOT = Path(__file__).resolve().parents[0] / 'data/road_dataset_7_3'

TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15
RANDOM_SEED = 42
CLEAN_OUTPUT_ROOT = True

IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
MASK_SUFFIXES = {'.png'}


@dataclass
class SplitResult:
    train: List[str]
    val: List[str]
    test: List[str]


def validate_ratios(train_r: float, val_r: float, test_r: float) -> None:
    total = train_r + val_r + test_r
    if abs(total - 1.0) > 1e-6:
        raise ValueError(f'划分比例之和必须为1.0，当前为 {total:.6f}')


def list_files_by_stem(folder: Path, suffixes: set[str]) -> Dict[str, Path]:
    files: Dict[str, Path] = {}
    for p in folder.iterdir():
        if p.is_file() and p.suffix.lower() in suffixes:
            files[p.stem] = p
    return files


def split_stems(stems: List[str], train_r: float, val_r: float, seed: int) -> SplitResult:
    random.seed(seed)
    stems = sorted(stems)
    random.shuffle(stems)

    n = len(stems)
    n_train = int(round(n * train_r))
    n_val = int(round(n * val_r))

    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = n - n_train - n_val

    return SplitResult(train=stems[:n_train], val=stems[n_train:n_train + n_val], test=stems[n_train + n_val:])


def ensure_output_dirs(root: Path) -> None:
    for split in ('train', 'val', 'test'):
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'masks' / split).mkdir(parents=True, exist_ok=True)
    (root / 'split_files').mkdir(parents=True, exist_ok=True)


def convert_mask_to_255(mask_path: Path) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f'读取掩码失败: {mask_path}')
    binary = (mask > 0).astype(np.uint8) * 255
    return binary


def copy_one_pair(stem: str, img_src: Path, mask_src: Path, out_root: Path, split: str) -> None:
    img_dst = out_root / 'images' / split / img_src.name
    mask_dst = out_root / 'masks' / split / f'{stem}.png'

    shutil.copy2(img_src, img_dst)
    mask_bin = convert_mask_to_255(mask_src)
    cv2.imwrite(str(mask_dst), mask_bin)


def write_split_files(out_root: Path, split_result: SplitResult) -> None:
    split_map = {'train.txt': split_result.train, 'val.txt': split_result.val, 'test.txt': split_result.test}
    for fname, stems in split_map.items():
        fpath = out_root / 'split_files' / fname
        fpath.write_text('\n'.join(stems) + '\n', encoding='utf-8')


def write_summary(out_root: Path, total_images: int, total_masks: int, paired: int,
                  unpaired_images: int, split_result: SplitResult) -> None:
    lines = [
        '7_3 Road Segmentation Dataset Prepare Summary',
        '==============================================',
        f'SRC_IMAGE_DIR: {SRC_IMAGE_DIR}',
        f'SRC_MASK_DIR : {SRC_MASK_DIR}',
        f'OUTPUT_ROOT  : {out_root}',
        '',
        f'Total images in source: {total_images}',
        f'Total masks  in source: {total_masks}',
        f'Paired samples used   : {paired}',
        f'Unlabeled images      : {unpaired_images}',
        '',
        'Split ratio:',
        f'  train={TRAIN_RATIO:.2f}, val={VAL_RATIO:.2f}, test={TEST_RATIO:.2f}',
        'Split count:',
        f'  train={len(split_result.train)}',
        f'  val  ={len(split_result.val)}',
        f'  test ={len(split_result.test)}',
        '',
        'Mask value normalization: background=0, road=255',
    ]
    (out_root / 'split_summary.txt').write_text('\n'.join(lines), encoding='utf-8')


def main() -> None:
    validate_ratios(TRAIN_RATIO, VAL_RATIO, TEST_RATIO)

    if not SRC_IMAGE_DIR.exists():
        raise FileNotFoundError(f'图像目录不存在: {SRC_IMAGE_DIR}')
    if not SRC_MASK_DIR.exists():
        raise FileNotFoundError(f'掩码目录不存在: {SRC_MASK_DIR}')

    if CLEAN_OUTPUT_ROOT and OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    ensure_output_dirs(OUTPUT_ROOT)

    images = list_files_by_stem(SRC_IMAGE_DIR, IMAGE_SUFFIXES)
    masks = list_files_by_stem(SRC_MASK_DIR, MASK_SUFFIXES)

    image_stems = set(images.keys())
    mask_stems = set(masks.keys())
    paired_stems = sorted(image_stems & mask_stems)
    unpaired_image_stems = sorted(image_stems - mask_stems)

    if len(paired_stems) == 0:
        raise RuntimeError('未找到任何图像-掩码配对样本，无法划分。')

    split_result = split_stems(paired_stems, TRAIN_RATIO, VAL_RATIO, RANDOM_SEED)

    for split_name, stems in (
        ('train', split_result.train),
        ('val', split_result.val),
        ('test', split_result.test),
    ):
        for stem in stems:
            copy_one_pair(stem, images[stem], masks[stem], OUTPUT_ROOT, split_name)

    write_split_files(OUTPUT_ROOT, split_result)
    write_summary(OUTPUT_ROOT, len(images), len(masks), len(paired_stems),
                  len(unpaired_image_stems), split_result)

    print('[OK] 7_3 数据整理完成')
    print(f'输出目录: {OUTPUT_ROOT}')
    print(f'配对样本: {len(paired_stems)}')
    print(f'train/val/test = {len(split_result.train)}/{len(split_result.val)}/{len(split_result.test)}')


if __name__ == '__main__':
    main()
