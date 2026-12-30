#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
功能说明
--------
将语义分割原始数据（JPEGImages + SegmentationClass）整理为可直接训练的目录结构，包含以下步骤：
1) 过滤掉没有对应掩码的图片（仅保留“图像-掩码”配对样本）
2) 按设定比例划分为 train / val / test
3) 将掩码像素值统一转换为训练友好的二值格式：背景=0，前景(road)=255（方案A）
4) 导出统计信息与划分清单，便于复现

输出结构
--------
OUTPUT_ROOT/
  images/
    train|val|test/*.jpg
  masks/
    train|val|test/*.png
  split_summary.txt
  split_files/
    train.txt
    val.txt
    test.txt

可修改参数（请优先改这里）
------------------------
"""

from __future__ import annotations

import random
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np


# ==============================
# 修改区：路径与参数配置
# ==============================

# 原始图像目录（含 .jpg/.jpeg/.png）
SRC_IMAGE_DIR = Path(__file__).resolve().parents[0] / 'data/new_imagedata/JPEGImages'

# 原始掩码目录（建议 .png）
SRC_MASK_DIR = Path(__file__).resolve().parents[0] / 'data/new_imagedata/SegmentationClass'

# 输出数据集根目录（脚本会自动创建）
OUTPUT_ROOT = Path(__file__).resolve().parents[0] / 'data/road_dataset'

# 划分比例（推荐：70/15/15；样本很少时更稳）
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# 随机种子（保证每次划分可复现）
RANDOM_SEED = 42

# 是否在“源图像目录”中删除无标注图片（危险操作，默认False）
DELETE_UNLABELED_FROM_SOURCE = False

# 是否清空输出目录后重建（默认True，避免历史脏数据）
CLEAN_OUTPUT_ROOT = True

# 支持的图像后缀
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}

# 支持的掩码后缀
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

    # 防止四舍五入导致越界
    if n_train + n_val > n:
        n_val = max(0, n - n_train)
    n_test = n - n_train - n_val

    train = stems[:n_train]
    val = stems[n_train:n_train + n_val]
    test = stems[n_train + n_val:n_train + n_val + n_test]

    return SplitResult(train=train, val=val, test=test)


def ensure_output_dirs(root: Path) -> None:
    for split in ('train', 'val', 'test'):
        (root / 'images' / split).mkdir(parents=True, exist_ok=True)
        (root / 'masks' / split).mkdir(parents=True, exist_ok=True)
    (root / 'split_files').mkdir(parents=True, exist_ok=True)


def convert_mask_to_255(mask_path: Path) -> np.ndarray:
    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
    if mask is None:
        raise RuntimeError(f'读取掩码失败: {mask_path}')

    # 方案A：任意非零都视为前景road，统一转换为255
    binary = (mask > 0).astype(np.uint8) * 255
    return binary


def copy_one_pair(stem: str, img_src: Path, mask_src: Path, out_root: Path, split: str) -> None:
    img_dst = out_root / 'images' / split / img_src.name
    mask_dst = out_root / 'masks' / split / f'{stem}.png'

    shutil.copy2(img_src, img_dst)

    mask_bin = convert_mask_to_255(mask_src)
    ok = cv2.imwrite(str(mask_dst), mask_bin)
    if not ok:
        raise RuntimeError(f'写入掩码失败: {mask_dst}')


def write_split_files(out_root: Path, split_result: SplitResult) -> None:
    split_map = {
        'train.txt': split_result.train,
        'val.txt': split_result.val,
        'test.txt': split_result.test,
    }
    for fname, stems in split_map.items():
        fpath = out_root / 'split_files' / fname
        with fpath.open('w', encoding='utf-8') as f:
            for s in stems:
                f.write(s + '\n')


def write_summary(
    out_root: Path,
    total_images: int,
    total_masks: int,
    paired: int,
    unpaired_images: int,
    split_result: SplitResult,
) -> None:
    summary = [
        'Road Segmentation Dataset Prepare Summary',
        '========================================',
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
        'Mask value normalization:',
        '  background = 0',
        '  road       = 255',
    ]
    (out_root / 'split_summary.txt').write_text('\n'.join(summary), encoding='utf-8')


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

    if DELETE_UNLABELED_FROM_SOURCE:
        for stem in unpaired_image_stems:
            try:
                images[stem].unlink()
            except Exception as e:
                print(f'[WARN] 删除无标注图片失败: {images[stem]} ({e})')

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
    write_summary(
        OUTPUT_ROOT,
        total_images=len(images),
        total_masks=len(masks),
        paired=len(paired_stems),
        unpaired_images=len(unpaired_image_stems),
        split_result=split_result,
    )

    print('[OK] 数据整理完成')
    print(f'输出目录: {OUTPUT_ROOT}')
    print(f'配对样本: {len(paired_stems)}')
    print(
        f"train/val/test = {len(split_result.train)}/{len(split_result.val)}/{len(split_result.test)}"
    )


if __name__ == '__main__':
    main()
