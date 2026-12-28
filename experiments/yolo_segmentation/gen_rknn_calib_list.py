"""
生成 RKNN 量化数据集列表文件（dataset.txt）。

官方 RKNN convert.py 在做 INT8 量化时，通常需要一个文本文件，
每行是 1 张校准图片路径。该脚本用于自动生成该列表。

示例：
D:/app/python311/python.exe gen_rknn_calib_list.py \
  --image_dir ./datasets/100withtag_yolo_seg/images/train \
  --output ./datasets/rknn_calib/dataset.txt \
  --max_images 500
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path


def iter_images(folder: Path):
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in folder.rglob("*"):
        if p.is_file() and p.suffix.lower() in exts:
            yield p


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image_dir", type=str, required=True, help="校准图片目录")
    parser.add_argument("--output", type=str, default="./datasets/rknn_calib/dataset.txt", help="输出txt路径")
    parser.add_argument("--max_images", type=int, default=500, help="最多采样多少张图片")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--absolute", action="store_true", help="是否写入绝对路径（默认相对路径）")
    args = parser.parse_args()

    image_dir = Path(args.image_dir)
    out_path = Path(args.output)

    if not image_dir.exists():
        raise FileNotFoundError(f"image_dir not found: {image_dir}")

    images = sorted(list(iter_images(image_dir)))
    if not images:
        raise RuntimeError(f"No images found in: {image_dir}")

    random.seed(args.seed)
    if len(images) > args.max_images:
        images = random.sample(images, args.max_images)

    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1) 建议使用相对路径，方便迁移到 Linux 环境。
    # 2) 如果你明确要在固定路径运行转换，可开启 --absolute。
    with out_path.open("w", encoding="utf-8") as f:
        for p in images:
            if args.absolute:
                f.write(str(p.resolve()).replace("\\", "/") + "\n")
            else:
                f.write(str(p).replace("\\", "/") + "\n")

    print("=" * 60)
    print(f"calib images: {len(images)}")
    print(f"dataset txt : {out_path}")
    print("=" * 60)


if __name__ == "__main__":
    main()
