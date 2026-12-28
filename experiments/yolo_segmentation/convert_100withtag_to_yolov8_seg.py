import json
import random
import shutil
import re
from pathlib import Path

import cv2
import numpy as np
import yaml


SRC_IMAGES = Path("datasets/100withtag/images")
SRC_LABELS = Path("datasets/100withtag/labels")
OUT_ROOT = Path("datasets/100withtag_yolo_seg")

SPLIT_RATIO = (0.8, 0.1, 0.1)  # train, val, test
SEED = 42
CLASS_NAME = "road"
CLASS_ID = 0
MIN_CONTOUR_AREA = 25.0


def coco_rle_counts_to_list(counts_str: str) -> list[int]:
    """Decode COCO compressed RLE counts string to integer run lengths."""
    counts = []
    p = 0
    n = len(counts_str)
    while p < n:
        x = 0
        k = 0
        more = True
        while more:
            c = ord(counts_str[p]) - 48
            p += 1
            x |= (c & 0x1F) << (5 * k)
            more = (c & 0x20) != 0
            k += 1
            if not more and (c & 0x10):
                x |= -1 << (5 * k)
        # Follow COCO implementation: cumulative offset starts from index > 2.
        if len(counts) > 2:
            x += counts[-2]
        counts.append(int(x))
    return counts


def decode_coco_rle_mask(h: int, w: int, runs: list[int]) -> np.ndarray:
    """
    Decode COCO RLE string to local binary mask (H, W).
    COCO RLE uses Fortran-order flattening.
    """
    total = h * w
    flat = np.zeros(total, dtype=np.uint8)

    idx = 0
    val = 0
    for run_len in runs:
        if run_len < 0:
            raise ValueError(f"Invalid run length: {run_len}")
        end = min(idx + run_len, total)
        if val == 1 and end > idx:
            flat[idx:end] = 1
        idx += run_len
        val = 1 - val
        if idx >= total:
            break

    # COCO convention: column-major
    mask = flat.reshape((h, w), order="F")
    return mask


def contours_to_yolo_lines(contours: list[np.ndarray], img_w: int, img_h: int) -> list[str]:
    lines = []
    for cnt in contours:
        if cnt is None or len(cnt) < 3:
            continue
        area = cv2.contourArea(cnt)
        if area < MIN_CONTOUR_AREA:
            continue

        pts = cnt.reshape(-1, 2).astype(np.float32)
        pts[:, 0] = np.clip(pts[:, 0] / img_w, 0.0, 1.0)
        pts[:, 1] = np.clip(pts[:, 1] / img_h, 0.0, 1.0)

        coords = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
        lines.append(f"{CLASS_ID} {coords}")
    return lines


def polygon_points_to_line(points: list[dict], img_w: int, img_h: int) -> str | None:
    if not points or len(points) < 3:
        return None
    coords = []
    for p in points:
        x = float(np.clip(p["x"] / img_w, 0.0, 1.0))
        y = float(np.clip(p["y"] / img_h, 0.0, 1.0))
        coords.append(f"{x:.6f} {y:.6f}")
    return f"{CLASS_ID} " + " ".join(coords)


def convert_one_json(json_path: Path) -> tuple[list[str], tuple[int, int]]:
    with json_path.open("r", encoding="utf-8") as f:
        data = json.load(f)

    labels = data.get("labels", [])
    if not labels:
        raise ValueError(f"No labels in {json_path.name}")

    size = labels[0].get("size", {})
    img_h = int(size.get("height", 0))
    img_w = int(size.get("width", 0))
    if img_h <= 0 or img_w <= 0:
        raise ValueError(f"Invalid image size in {json_path.name}")

    yolo_lines = []
    for ann in labels:
        if ann.get("name") != CLASS_NAME:
            continue

        shape = ann.get("shape", "")

        if shape == "polygon":
            points = ann.get("meta", {}).get("points", [])
            line = polygon_points_to_line(points, img_w, img_h)
            if line:
                yolo_lines.append(line)
            continue

        if shape == "brush":
            x1 = int(ann["x1"])
            y1 = int(ann["y1"])
            x2 = int(ann["x2"])
            y2 = int(ann["y2"])
            counts_str = ann.get("mask", "")
            if not counts_str:
                continue

            bw = x2 - x1 + 1
            bh = y2 - y1 + 1
            if bw <= 0 or bh <= 0:
                continue

            runs = coco_rle_counts_to_list(counts_str)
            runs_sum = sum(runs)

            # Some label tools store brush RLE on full image, some on local bbox.
            if runs_sum == img_h * img_w:
                full_mask = decode_coco_rle_mask(img_h, img_w, runs)
            elif runs_sum == bh * bw:
                local_mask = decode_coco_rle_mask(bh, bw, runs)
                full_mask = np.zeros((img_h, img_w), dtype=np.uint8)

                cx1 = max(0, x1)
                cy1 = max(0, y1)
                cx2 = min(img_w - 1, x2)
                cy2 = min(img_h - 1, y2)
                if cx2 < cx1 or cy2 < cy1:
                    continue

                sx1 = cx1 - x1
                sy1 = cy1 - y1
                sx2 = sx1 + (cx2 - cx1 + 1)
                sy2 = sy1 + (cy2 - cy1 + 1)

                full_mask[cy1:cy2 + 1, cx1:cx2 + 1] = local_mask[sy1:sy2, sx1:sx2]
            else:
                # Unknown format: skip this annotation to keep conversion deterministic.
                continue

            contours, _ = cv2.findContours(full_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            yolo_lines.extend(contours_to_yolo_lines(contours, img_w, img_h))

    return yolo_lines, (img_h, img_w)


def ensure_dirs(root: Path):
    if root.exists():
        shutil.rmtree(root)
    for split in ["train", "val", "test"]:
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)


def split_items(items: list[Path]) -> tuple[dict[str, list[Path]], dict[str, int]]:
    # Group augmented variants from the same source frame into the same split.
    grouped: dict[str, list[Path]] = {}
    for item in items:
        m = re.match(r"^(\d+)", item.stem)
        key = m.group(1) if m else item.stem.split("_")[0]
        grouped.setdefault(key, []).append(item)

    groups = list(grouped.items())
    random.seed(SEED)
    random.shuffle(groups)

    n = len(groups)
    n_train = int(n * SPLIT_RATIO[0])
    n_val = int(n * SPLIT_RATIO[1])
    n_test = n - n_train - n_val

    # keep each split non-empty for small datasets
    if n >= 3:
        n_train = max(1, n_train)
        n_val = max(1, n_val)
        n_test = max(1, n_test)
        while n_train + n_val + n_test > n:
            if n_train >= n_val and n_train >= n_test and n_train > 1:
                n_train -= 1
            elif n_val >= n_test and n_val > 1:
                n_val -= 1
            elif n_test > 1:
                n_test -= 1

    train_groups = groups[:n_train]
    val_groups = groups[n_train:n_train + n_val]
    test_groups = groups[n_train + n_val:n_train + n_val + n_test]

    train = [p for _, arr in train_groups for p in arr]
    val = [p for _, arr in val_groups for p in arr]
    test = [p for _, arr in test_groups for p in arr]

    split_group_counts = {
        "train_groups": len(train_groups),
        "val_groups": len(val_groups),
        "test_groups": len(test_groups),
    }
    return {"train": train, "val": val, "test": test}, split_group_counts


def write_dataset_yaml(out_root: Path):
    yaml_path = out_root / "dataset.yaml"
    data = {
        "path": str(out_root).replace("\\", "/"),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "nc": 1,
        "names": [CLASS_NAME],
    }
    with yaml_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def main():
    if not SRC_IMAGES.exists() or not SRC_LABELS.exists():
        raise FileNotFoundError("Source images/labels path does not exist.")

    ensure_dirs(OUT_ROOT)

    json_files = sorted(SRC_LABELS.glob("*.json"))
    if not json_files:
        raise RuntimeError("No json labels found.")

    valid_json = []
    skipped_no_img = []
    for jp in json_files:
        img_path = SRC_IMAGES / f"{jp.stem}.jpg"
        if img_path.exists():
            valid_json.append(jp)
        else:
            skipped_no_img.append(jp.name)

    splits, split_group_counts = split_items(valid_json)

    total_lines = 0
    converted = 0
    empty_after_convert = 0

    for split, files in splits.items():
        for jp in files:
            img_src = SRC_IMAGES / f"{jp.stem}.jpg"
            img_dst = OUT_ROOT / "images" / split / img_src.name
            lbl_dst = OUT_ROOT / "labels" / split / f"{jp.stem}.txt"

            lines, _ = convert_one_json(jp)
            if not lines:
                empty_after_convert += 1

            shutil.copy2(img_src, img_dst)
            with lbl_dst.open("w", encoding="utf-8") as f:
                f.write("\n".join(lines))

            total_lines += len(lines)
            converted += 1

    write_dataset_yaml(OUT_ROOT)

    print("=" * 70)
    print("Convert finished")
    print(f"source_json: {len(json_files)}")
    print(f"valid_pairs: {len(valid_json)}")
    print(f"skipped_no_img: {len(skipped_no_img)}")
    print(f"converted: {converted}")
    print(f"total_segments(lines): {total_lines}")
    print(f"empty_labels_after_convert: {empty_after_convert}")
    print("split_counts:")
    print(f"  train: {len(splits['train'])}")
    print(f"  val:   {len(splits['val'])}")
    print(f"  test:  {len(splits['test'])}")
    print("split_group_counts:")
    print(f"  train_groups: {split_group_counts['train_groups']}")
    print(f"  val_groups:   {split_group_counts['val_groups']}")
    print(f"  test_groups:  {split_group_counts['test_groups']}")
    print(f"dataset_yaml: {OUT_ROOT / 'dataset.yaml'}")
    print("=" * 70)


if __name__ == "__main__":
    main()
