#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import json
from pathlib import Path

json_dir = Path("onnx_test/outputs/labelme_json")
img_dir = Path("onnx_test/sampled_images")
exts = [".jpg", ".jpeg", ".png", ".bmp", ".webp"]

imgs_by_name = {p.name: p for p in img_dir.iterdir() if p.is_file()}
imgs_by_stem = {}
for p in img_dir.iterdir():
    if p.is_file():
        imgs_by_stem.setdefault(p.stem, []).append(p)

fixed = 0
skipped = []

for jp in sorted(json_dir.glob("*.json")):
    try:
        data = json.loads(jp.read_text(encoding="utf-8"))
    except Exception as e:
        skipped.append((jp.name, f"json parse fail: {e}"))
        continue

    cur = str(data.get("imagePath") or "").strip()
    cur_name = Path(cur).name if cur else ""

    target_img = None
    if cur_name and cur_name in imgs_by_name:
        target_img = imgs_by_name[cur_name]
    else:
        cands = imgs_by_stem.get(jp.stem, [])
        if cands:
            target_img = sorted(cands, key=lambda x: x.suffix)[0]
        else:
            for ext in exts:
                p = img_dir / f"{jp.stem}{ext}"
                if p.exists():
                    target_img = p
                    break

    if target_img is None:
        skipped.append((jp.name, "no matching image in sampled_images"))
        continue

    new_path = f"../../sampled_images/{target_img.name}"
    if data.get("imagePath") != new_path:
        data["imagePath"] = new_path
        jp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        fixed += 1

print(f"fixed={fixed}")
print(f"skipped={len(skipped)}")
if skipped:
    print("examples:")
    for it in skipped[:20]:
        print(it)
