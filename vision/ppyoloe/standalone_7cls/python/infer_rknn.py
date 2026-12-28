#!/usr/bin/env python3
"""
PPyoloe RKNN 独立推理脚本 (7类自定义模型)
用法: python infer_rknn.py --model ../model/ppyoloe_custom.rknn --img ../test_images/xxx.jpg
依赖: rknn-toolkit-lite2, opencv-python, numpy
"""

import os, sys, argparse, time
import cv2
import numpy as np

# ===== 配置 =====
CLASSES = ("ban", "coin", "door", "go_and_stop", "speed", "stone", "traffif_light")
OBJ_THRESH = 0.25
NMS_THRESH = 0.45
IMG_SIZE = (640, 640)
# ==============


def letter_box(img, new_shape, pad_color=(0, 0, 0)):
    h, w = img.shape[:2]
    scale = min(new_shape[1] / h, new_shape[0] / w)
    nw, nh = int(w * scale), int(h * scale)
    resized = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    canvas = np.full((new_shape[1], new_shape[0], 3), pad_color, dtype=np.uint8)
    px, py = (new_shape[0] - nw) // 2, (new_shape[1] - nh) // 2
    canvas[py:py+nh, px:px+nw] = resized
    return canvas, scale, px, py


def dfl_numpy(x):
    n, c, h, w = x.shape
    p_num, mc = 4, c // 4  # 68/4=17
    y = x.reshape(n, p_num, mc, h, w)
    y_max = y.max(axis=2, keepdims=True)
    y_exp = np.exp(y - y_max)
    y_soft = y_exp / y_exp.sum(axis=2, keepdims=True)
    return (y_soft * np.arange(mc, dtype=np.float32).reshape(1,1,mc,1,1)).sum(axis=2)


def box_process(reg_dist):
    gh, gw = reg_dist.shape[2:4]
    col, row = np.meshgrid(np.arange(gw), np.arange(gh))
    grid = np.concatenate((col.reshape(1,1,gh,gw), row.reshape(1,1,gh,gw)), axis=1).astype(np.float32)
    stride = np.array([IMG_SIZE[0]//gw, IMG_SIZE[1]//gh], dtype=np.float32).reshape(1,2,1,1)
    pos = dfl_numpy(reg_dist)  # [1,4,h,w]
    xy1 = (grid + 0.5 - pos[:,0:2]) * stride
    xy2 = (grid + 0.5 + pos[:,2:4]) * stride
    return np.concatenate((xy1, xy2), axis=1)


def nms(boxes, scores, thresh):
    x1, y1 = boxes[:,0], boxes[:,1]
    x2, y2 = boxes[:,2], boxes[:,3]
    areas = (x2-x1)*(y2-y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0., xx2-xx1) * np.maximum(0., yy2-yy1)
        ovr = inter / (areas[i] + areas[order[1:]] - inter)
        order = order[np.where(ovr <= thresh)[0] + 1]
    return keep


def post_process(outputs):
    """后处理: 与 RK3588 C++ demo 一致"""
    n_branches, per_branch = 3, len(outputs)//3
    all_boxes, all_cls, all_scores = [], [], []

    for i in range(n_branches):
        reg = outputs[per_branch*i]       # [1,68,H,W]
        cls = outputs[per_branch*i+1]     # [1,7,H,W] sigmoid already applied
        all_boxes.append(box_process(reg))
        all_cls.append(cls)
        all_scores.append(np.ones_like(cls[:,:1,:,:], dtype=np.float32))

    def flat(x):
        return x.transpose(0,2,3,1).reshape(-1, x.shape[1])

    boxes = np.concatenate([flat(b) for b in all_boxes])
    cls_conf = np.concatenate([flat(c) for c in all_cls])
    scores = np.concatenate([flat(s) for s in all_scores]).reshape(-1)

    class_max = cls_conf.max(axis=-1)
    classes = cls_conf.argmax(axis=-1)
    mask = (class_max * scores) >= OBJ_THRESH
    boxes, classes, scores = boxes[mask], classes[mask], (class_max*scores)[mask]

    if len(boxes) == 0:
        return [], [], []

    nboxes, nclasses, nscores = [], [], []
    for c in np.unique(classes):
        inds = np.where(classes == c)[0]
        keep = nms(boxes[inds], scores[inds], NMS_THRESH)
        if keep:
            nboxes.append(boxes[inds][keep])
            nclasses.append(classes[inds][keep])
            nscores.append(scores[inds][keep])
    if not nboxes:
        return [], [], []
    return np.concatenate(nboxes), np.concatenate(nclasses), np.concatenate(nscores)


def draw(img, boxes, classes, scores):
    """画框: 类别名 + 置信度"""
    colors = [(0,0,255),(0,255,0),(255,0,0),(255,255,0),(0,255,255),(255,0,255),(128,128,0)]
    for b, c, s in zip(boxes, classes, scores):
        x1,y1,x2,y2 = map(int, b)
        color = colors[int(c) % 7]
        cv2.rectangle(img, (x1,y1), (x2,y2), color, 2)
        label = f"{CLASSES[int(c)]} {s:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1, y1-th-6), (x1+tw+4, y1), color, -1)
        cv2.putText(img, label, (x1+2, y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)


def get_real_box(boxes, scale, px, py, ow, oh):
    """letterbox坐标 → 原图坐标"""
    b = boxes.copy()
    b[:,[0,2]] = (b[:,[0,2]] - px) / scale
    b[:,[1,3]] = (b[:,[1,3]] - py) / scale
    b[:,0], b[:,2] = np.clip(b[:,0], 0, ow), np.clip(b[:,2], 0, ow)
    b[:,1], b[:,3] = np.clip(b[:,1], 0, oh), np.clip(b[:,3], 0, oh)
    return b.astype(np.int32)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True, help='RKNN model path')
    parser.add_argument('--img', required=True, help='Image or directory path')
    parser.add_argument('--save', action='store_true', help='Save output images')
    args = parser.parse_args()

    # Load RKNN
    from rknnlite.api import RKNNLite
    rknn = RKNNLite()
    rknn.load_rknn(args.model)
    rknn.init_runtime()

    # Get images
    img_paths = []
    if os.path.isdir(args.img):
        img_paths = sorted([os.path.join(args.img, f) for f in os.listdir(args.img)
                           if f.lower().endswith(('.jpg','.png','.jpeg'))])
    else:
        img_paths = [args.img]

    print(f"Model loaded. Running on {len(img_paths)} image(s)...")

    total_time = 0.0
    for i, img_path in enumerate(img_paths):
        img_bgr = cv2.imread(img_path)
        if img_bgr is None:
            print(f"  [{i+1}] {img_path}: load failed")
            continue
        oh, ow = img_bgr.shape[:2]

        # Preprocess
        img_lb, scale, px, py = letter_box(img_bgr, IMG_SIZE)
        img_rgb = cv2.cvtColor(img_lb, cv2.COLOR_BGR2RGB)

        # Inference
        t0 = time.perf_counter()
        outputs = rknn.inference(inputs=[img_rgb])
        t1 = time.perf_counter()
        ms = (t1 - t0) * 1000
        total_time += ms

        # Postprocess
        boxes, classes, scores = post_process(outputs)

        if len(boxes) > 0:
            real_boxes = get_real_box(boxes, scale, px, py, ow, oh)
            print(f"  [{i+1}/{len(img_paths)}] {os.path.basename(img_path)}: {len(boxes)} objects, {ms:.1f}ms")
            for b, c, s in zip(real_boxes, classes, scores):
                print(f"    {CLASSES[int(c)]:<16} {s:.3f}  [{b[0]},{b[1]},{b[2]},{b[3]}]")

            if args.save:
                draw(img_bgr, real_boxes, classes, scores)
                out_dir = "rknn_results"
                os.makedirs(out_dir, exist_ok=True)
                cv2.imwrite(os.path.join(out_dir, os.path.basename(img_path)), img_bgr)
        else:
            print(f"  [{i+1}/{len(img_paths)}] {os.path.basename(img_path)}: no detections, {ms:.1f}ms")

    print(f"\nDone. Avg: {total_time/len(img_paths):.1f}ms/image, FPS: {1000*len(img_paths)/total_time:.1f}")
    rknn.release()


if __name__ == '__main__':
    main()
