import argparse
import glob
import os

import cv2
import yaml


points = []


def on_mouse(event, x, y, flags, param):
    global points
    if event == cv2.EVENT_LBUTTONDOWN:
        if len(points) < 4:
            points.append((x, y))
            print(f"point{len(points)} = ({x}, {y})")


def _load_cfg(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _resolve_images(cfg, image_path: str, index: int, count: int):
    if image_path:
        return [image_path], 0

    dataset_glob = cfg.get("input", {}).get("dataset_glob", "datasets/images/*.jpg")
    paths = sorted(glob.glob(dataset_glob))
    if not paths:
        raise FileNotFoundError(f"未找到图片: {dataset_glob}")

    start = max(0, min(index, len(paths) - 1))
    if count <= 1:
        return [paths[start]], 0

    end = min(len(paths), start + count)
    return paths[start:end], 0


def _load_annotations(path: str):
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            return yaml.safe_load(f) or {}
    return {}


def _save_annotations(path: str, data):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(data, f, allow_unicode=True, sort_keys=False)


def _show_help(roi: bool):
    print("\n操作说明:")
    print("- 鼠标左键: 依次点 4 个点 (LT, RT, RB, LB)")
    print("- r: 重置当前图点位")
    print("- s: 保存当前图点位")
    print("- n: 下一张")
    print("- p: 上一张")
    print("- q: 退出")
    if roi:
        print("- 当前为 ROI 标点，坐标可直接写入 config.yaml 的 ipm.src_points")


def _draw_frame(base, image_path: str, idx: int, total: int, pts, has_saved: bool):
    vis = base.copy()
    for i, (x, y) in enumerate(pts):
        cv2.circle(vis, (x, y), 5, (0, 255, 0), -1)
        cv2.putText(vis, str(i + 1), (x + 6, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

    msg1 = f"[{idx+1}/{total}] {os.path.basename(image_path)}"
    msg2 = "Click LT RT RB LB | s:save r:reset n/p:next/prev q:quit"
    msg3 = "saved" if has_saved else "not saved"
    cv2.putText(vis, msg1, (10, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
    cv2.putText(vis, msg2, (10, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 255, 255), 1)
    cv2.putText(vis, msg3, (10, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 2)
    return vis


def main():
    parser = argparse.ArgumentParser(description="手动点选IPM源点（左上/右上/右下/左下）")
    parser.add_argument("--image", type=str, default="", help="输入图片路径")
    parser.add_argument("--config", type=str, default="src/config.yaml", help="配置文件路径")
    parser.add_argument("--index", type=int, default=0, help="当不传 --image 时，从 dataset_glob 里选第 index 张")
    parser.add_argument("--count", type=int, default=1, help="连续标注图片数量（>=2 时进入多图模式）")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=360)
    parser.add_argument("--roi", action="store_true", help="在 ROI 图上标点（建议开启，坐标可直接用于当前管线）")
    parser.add_argument("--output", type=str, default="output/ipm_points.yaml", help="多图标注输出文件")
    args = parser.parse_args()

    cfg = _load_cfg(args.config)
    image_paths, cur = _resolve_images(cfg, args.image, args.index, args.count)
    annotations = _load_annotations(args.output)

    _show_help(args.roi)

    cv2.namedWindow("pick_ipm")
    cv2.setMouseCallback("pick_ipm", on_mouse)

    while True:
        image_path = image_paths[cur]
        img = cv2.imread(image_path)
        if img is None:
            raise FileNotFoundError(image_path)

        img = cv2.resize(img, (args.width, args.height))
        y0 = 0
        if args.roi:
            y0 = int(cfg.get("roi", {}).get("y_start_ratio", 0.45) * args.height)
            img = img[y0:, :]

        # 加载当前图历史点位
        key_name = os.path.basename(image_path)
        if key_name in annotations and not points:
            saved_pts = annotations.get(key_name, {}).get("src_points", [])
            if len(saved_pts) == 4:
                points.extend([(int(p[0]), int(p[1])) for p in saved_pts])

        while True:
            has_saved = key_name in annotations and len(annotations[key_name].get("src_points", [])) == 4
            vis = _draw_frame(img, image_path, cur, len(image_paths), points, has_saved)
            cv2.imshow("pick_ipm", vis)

            key = cv2.waitKey(20) & 0xFF
            if key == ord("r"):
                points.clear()
            elif key == ord("s"):
                if len(points) == 4:
                    annotations[key_name] = {
                        "image": image_path,
                        "roi": bool(args.roi),
                        "y_offset": int(y0),
                        "src_points": [[int(p[0]), int(p[1])] for p in points],
                    }
                    _save_annotations(args.output, annotations)
                    print(f"已保存: {key_name} -> {annotations[key_name]['src_points']}")
                else:
                    print("当前点不足4个，不能保存。")
            elif key == ord("n"):
                points.clear()
                cur = min(cur + 1, len(image_paths) - 1)
                break
            elif key == ord("p"):
                points.clear()
                cur = max(cur - 1, 0)
                break
            elif key == ord("q") or key == 27:
                cv2.destroyAllWindows()
                print(f"\n标注文件已写入: {args.output}")

                if len(image_paths) == 1 and key_name in annotations:
                    p4 = annotations[key_name]["src_points"]
                    print("\n把以下内容拷贝到 config.yaml 的 ipm.src_points:")
                    for p in p4:
                        print(f"- [{p[0]}, {p[1]}]")
                return


if __name__ == "__main__":
    main()
