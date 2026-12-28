import json
import random
from pathlib import Path

import cv2
import numpy as np

json_dir = Path("datasets/100withtag/labels")
txt_root = Path("datasets/100withtag_yolo_seg/labels")


def coco_rle_counts_to_list(counts_str: str):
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
            if (not more) and (c & 0x10):
                x |= -1 << (5 * k)
        if len(counts) > 2:
            x += counts[-2]
        counts.append(int(x))
    return counts


def decode_mask(h, w, runs):
    total = h * w
    flat = np.zeros(total, dtype=np.uint8)
    i = 0
    v = 0
    for r in runs:
        e = min(i + r, total)
        if v == 1 and e > i:
            flat[i:e] = 1
        i += r
        v = 1 - v
        if i >= total:
            break
    return flat.reshape((h, w), order="F")


def json_to_mask(jp: Path):
    d = json.loads(jp.read_text(encoding="utf-8"))
    labels = d.get("labels", [])
    if not labels:
        return None
    h = int(labels[0]["size"]["height"])
    w = int(labels[0]["size"]["width"])
    full = np.zeros((h, w), dtype=np.uint8)

    for ann in labels:
        if ann.get("name") != "road":
            continue
        sh = ann.get("shape", "")
        if sh == "polygon":
            pts = ann.get("meta", {}).get("points", [])
            if len(pts) >= 3:
                arr = np.array([[int(round(p["x"])), int(round(p["y"]))] for p in pts], dtype=np.int32)
                cv2.fillPoly(full, [arr], 1)
        elif sh == "brush":
            runs = coco_rle_counts_to_list(ann.get("mask", ""))
            x1, y1, x2, y2 = [int(ann[k]) for k in ("x1", "y1", "x2", "y2")]
            bh = y2 - y1 + 1
            bw = x2 - x1 + 1
            s = sum(runs)
            if s == h * w:
                m = decode_mask(h, w, runs)
                full = np.maximum(full, m)
            elif s == bh * bw:
                m = decode_mask(bh, bw, runs)
                cx1 = max(0, x1)
                cy1 = max(0, y1)
                cx2 = min(w - 1, x2)
                cy2 = min(h - 1, y2)
                if cx2 >= cx1 and cy2 >= cy1:
                    sx1 = cx1 - x1
                    sy1 = cy1 - y1
                    sx2 = sx1 + (cx2 - cx1 + 1)
                    sy2 = sy1 + (cy2 - cy1 + 1)
                    full[cy1 : cy2 + 1, cx1 : cx2 + 1] = np.maximum(
                        full[cy1 : cy2 + 1, cx1 : cx2 + 1], m[sy1:sy2, sx1:sx2]
                    )
    return full


def find_txt(stem: str):
    for sp in ("train", "val", "test"):
        p = txt_root / sp / f"{stem}.txt"
        if p.exists():
            return p
    return None


def txt_to_mask(tp: Path, h: int, w: int):
    m = np.zeros((h, w), dtype=np.uint8)
    lines = [ln.strip() for ln in tp.read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        parts = ln.split()
        if len(parts) < 7:
            continue
        cls = int(float(parts[0]))
        if cls != 0:
            continue
        vals = list(map(float, parts[1:]))
        if len(vals) % 2 != 0:
            continue
        pts = []
        for i in range(0, len(vals), 2):
            x = int(round(max(0.0, min(1.0, vals[i])) * (w - 1)))
            y = int(round(max(0.0, min(1.0, vals[i + 1])) * (h - 1)))
            pts.append([x, y])
        if len(pts) >= 3:
            arr = np.array(pts, dtype=np.int32)
            cv2.fillPoly(m, [arr], 1)
    return m


json_files = sorted(json_dir.glob("*.json"))
all_txt = list((txt_root / "train").glob("*.txt")) + list((txt_root / "val").glob("*.txt")) + list((txt_root / "test").glob("*.txt"))

print("json_count", len(json_files))
print("txt_count", len(all_txt))

bad_cls = 0
bad_range = 0
bad_points = 0
for tp in all_txt:
    for ln in [x.strip() for x in tp.read_text(encoding="utf-8").splitlines() if x.strip()]:
        p = ln.split()
        if len(p) < 7:
            bad_points += 1
            continue
        try:
            c = int(float(p[0]))
        except Exception:
            bad_cls += 1
            continue
        if c != 0:
            bad_cls += 1
        vals = list(map(float, p[1:]))
        if len(vals) % 2 != 0 or (len(vals) // 2) < 3:
            bad_points += 1
        if any(v < 0 or v > 1 for v in vals):
            bad_range += 1

print("bad_cls", bad_cls, "bad_range", bad_range, "bad_points", bad_points)

idxs = [
    0,
    1,
    2,
    len(json_files) // 2 - 1,
    len(json_files) // 2,
    len(json_files) // 2 + 1,
    len(json_files) - 3,
    len(json_files) - 2,
    len(json_files) - 1,
]
random.seed(42)
idxs += random.sample(range(len(json_files)), 12)
idxs = sorted(set(i for i in idxs if 0 <= i < len(json_files)))

ious = []
misses = []
for i in idxs:
    jp = json_files[i]
    tp = find_txt(jp.stem)
    if tp is None:
        misses.append(jp.stem)
        continue
    jm = json_to_mask(jp)
    if jm is None:
        continue
    h, w = jm.shape
    tm = txt_to_mask(tp, h, w)
    inter = np.logical_and(jm > 0, tm > 0).sum()
    union = np.logical_or(jm > 0, tm > 0).sum()
    iou = 1.0 if union == 0 else inter / union
    ious.append((jp.stem, float(iou), int(jm.sum()), int(tm.sum())))

print("sample_checked", len(ious), "missing_txt", len(misses))
if ious:
    vals = [x[1] for x in ious]
    print("iou_min", min(vals), "iou_mean", sum(vals) / len(vals), "iou_max", max(vals))
    worst = sorted(ious, key=lambda x: x[1])[:5]
    print("worst5", worst)
