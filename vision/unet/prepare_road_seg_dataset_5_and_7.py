#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""合并 7_4_data 和 new_data_5_1，加前缀避免重名，整理为 train/val/test"""

from __future__ import annotations
import random, shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple
import cv2, numpy as np

OUTPUT_ROOT = Path(__file__).resolve().parents[0] / 'data/road_dataset_5_and_7'
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15
RANDOM_SEED = 42
IMAGE_SUFFIXES = {'.jpg', '.jpeg', '.png'}
MASK_SUFFIXES = {'.png'}

# 两个数据源的配置：(名称前缀, 图像目录, 掩码目录)
SOURCES: List[Tuple[str, Path, Path]] = [
    ('7_4', Path(__file__).resolve().parents[0] / 'data/7_4_data/images', Path(__file__).resolve().parents[0] / 'data/7_4_data/labels'),
    ('5_1', Path(__file__).resolve().parents[0] / 'data/new_data_5_1/JPEGImages', Path(__file__).resolve().parents[0] / 'data/new_data_5_1/SegmentationClass'),
]

@dataclass
class SplitResult:
    train: List[str]; val: List[str]; test: List[str]

def list_files_by_stem(folder: Path, suffixes: set[str]) -> Dict[str, Path]:
    return {p.stem: p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes}

def main() -> None:
    if OUTPUT_ROOT.exists():
        shutil.rmtree(OUTPUT_ROOT)
    for split in ('train', 'val', 'test'):
        (OUTPUT_ROOT / 'images' / split).mkdir(parents=True, exist_ok=True)
        (OUTPUT_ROOT / 'masks' / split).mkdir(parents=True, exist_ok=True)
    (OUTPUT_ROOT / 'split_files').mkdir(parents=True, exist_ok=True)

    all_pairs: List[Tuple[str, Path, Path]] = []  # (new_stem, img_path, mask_path)

    for prefix, img_dir, mask_dir in SOURCES:
        if not img_dir.exists() or not mask_dir.exists():
            print(f'[WARN] 跳过 {prefix}: 目录不存在')
            continue
        imgs = list_files_by_stem(img_dir, IMAGE_SUFFIXES)
        msks = list_files_by_stem(mask_dir, MASK_SUFFIXES)
        paired = sorted(set(imgs) & set(msks))
        print(f'[{prefix}] images={len(imgs)} masks={len(msks)} paired={len(paired)}')

        for stem in paired:
            new_stem = f'{prefix}_{stem}'
            all_pairs.append((new_stem, imgs[stem], msks[stem]))

    if not all_pairs:
        raise RuntimeError('无配对样本')

    # 随机划分
    random.seed(RANDOM_SEED)
    random.shuffle(all_pairs)
    n = len(all_pairs)
    nt = int(round(n * TRAIN_RATIO))
    nv = int(round(n * VAL_RATIO))
    if nt + nv > n:
        nv = max(0, n - nt)

    splits = {
        'train': all_pairs[:nt],
        'val': all_pairs[nt:nt + nv],
        'test': all_pairs[nt + nv:],
    }

    for sn, items in splits.items():
        for new_stem, img_src, mask_src in items:
            # 图像保持原后缀
            img_dst = OUTPUT_ROOT / 'images' / sn / f'{new_stem}{img_src.suffix}'
            shutil.copy2(img_src, img_dst)
            # 掩码统一为 .png 并归一化
            mask = cv2.imread(str(mask_src), cv2.IMREAD_GRAYSCALE)
            if mask is None:
                raise RuntimeError(f'读取掩码失败: {mask_src}')
            mask_bin = (mask > 0).astype(np.uint8) * 255
            cv2.imwrite(str(OUTPUT_ROOT / 'masks' / sn / f'{new_stem}.png'), mask_bin)

    # 写出划分清单
    for sn in ('train', 'val', 'test'):
        fpath = OUTPUT_ROOT / 'split_files' / f'{sn}.txt'
        fpath.write_text('\n'.join(s[0] for s in splits[sn]) + '\n', encoding='utf-8')

    (OUTPUT_ROOT / 'split_summary.txt').write_text(
        f'5_and_7 merged dataset\n'
        f'total paired samples: {n}\n'
        f'train/val/test={len(splits["train"])}/{len(splits["val"])}/{len(splits["test"])}\n'
        f'sources: 7_4_data + new_data_5_1\n'
        f'prefix: 7_4_ / 5_1_ to avoid filename conflicts\n'
    )

    print(f'\n[OK] 合并完成: total={n} train={len(splits["train"])} val={len(splits["val"])} test={len(splits["test"])}')
    print(f'输出: {OUTPUT_ROOT}')

if __name__ == '__main__':
    main()
