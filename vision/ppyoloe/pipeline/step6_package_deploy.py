#!/usr/bin/env python3
"""
================================================================================
  Step 6: 打包部署文件
================================================================================
  功能:
    将 RKNN 模型、推理代码、测试图片、标签文件 等打包到部署目录，
    方便通过 scp 传输到 Orange Pi 5 (RK3588S) 板端。

  用法:
    python3 step6_package_deploy.py

  输出:
    DEPLOY_DIR/
    ├── README.md                   # 部署说明
    ├── model/
    │   ├── ppyoloe_custom.rknn     # RKNN 量化模型
    │   └── label_list.txt          # 7类标签文件
    ├── python/
    │   ├── infer_rknn.py           # 独立推理脚本 (推荐板端快速验证)
    │   └── ppyoloe.py              # 原始例程参考
    ├── cpp/
    │   └── (C++ 推理源码, 需rknn_model_zoo)
    └── test_images/                # 验证集测试图片

  依赖: 无
================================================================================
"""

import os, shutil

# ==============================================================================
#  >>> 参数修改区 <<<
# ==============================================================================

# ---- 路径配置 ----
RKNN_MODEL       = "../ppyoloe_custom.rknn"       # RKNN 模型 (step4输出)
ONNX_MODEL       = "../ppyoloe_custom.onnx"        # ONNX 模型 (step3输出, 参考用)
LABEL_LIST       = "../data_coco/label_list.txt"   # 标签文件 (step1输出)
VAL_IMAGE_DIR    = "../data_coco/val"              # 验证集图片 (step1输出)
DEPLOY_DIR       = "../deploy_rk3588"              # 部署包输出目录

# ---- 例程路径 (瑞芯微官方示例) ----
RK_EXAMPLE_DIR   = "../RK3588_example/ppyoloe"

# ---- 类别配置 (必须与训练时一致!) ----
CLASS_NAMES = [
    "ban", "coin", "door", "go_and_stop",
    "speed", "stone", "traffif_light"
]

# ---- 部署信息 ----
OBJ_THRESH  = 0.25
NMS_THRESH  = 0.45
IMG_SIZE    = (640, 640)
DFL_LEN     = 17          # reg_max=16, dfl_len=17
NUM_CLASSES = len(CLASS_NAMES)

# ==============================================================================
#  以下是脚本逻辑
# ==============================================================================


def generate_infer_script():
    """生成独立的板端推理脚本"""
    return '''#!/usr/bin/env python3
"""
PPyoloe RKNN 独立推理脚本
板端依赖: pip install rknn-toolkit-lite2 opencv-python numpy
用法:
  python infer_rknn.py --model ../model/ppyoloe_custom.rknn --img ../test_images/
  python infer_rknn.py --model ../model/ppyoloe_custom.rknn --img xxx.jpg --save
"""

import os, sys, argparse, time
import cv2, numpy as np

# ---- 参数 ----
CLASSES = {classes}
OBJ_THRESH = {obj_thresh}
NMS_THRESH = {nms_thresh}
IMG_SIZE = {img_size}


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
    p_num, mc = 4, c // 4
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
    pos = dfl_numpy(reg_dist)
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
    n_br, pb = 3, len(outputs)//3
    ab, ac, as_ = [], [], []
    for i in range(n_br):
        ab.append(box_process(outputs[pb*i]))
        ac.append(outputs[pb*i+1])
        as_.append(np.ones_like(outputs[pb*i+1][:,:1,:,:], dtype=np.float32))

    def flat(x): return x.transpose(0,2,3,1).reshape(-1, x.shape[1])
    boxes = np.concatenate([flat(b) for b in ab])
    cls_c = np.concatenate([flat(c) for c in ac])
    sc    = np.concatenate([flat(s) for s in as_]).reshape(-1)

    cm = cls_c.max(axis=-1); cl = cls_c.argmax(axis=-1)
    mask = (cm*sc) >= OBJ_THRESH
    boxes, cl, sc = boxes[mask], cl[mask], (cm*sc)[mask]
    if len(boxes) == 0: return [], [], []

    nb, nc, ns = [], [], []
    for c in np.unique(cl):
        idx = np.where(cl == c)[0]
        kp = nms(boxes[idx], sc[idx], NMS_THRESH)
        if kp: nb.append(boxes[idx][kp]); nc.append(cl[idx][kp]); ns.append(sc[idx][kp])
    if not nb: return [], [], []
    return np.concatenate(nb), np.concatenate(nc), np.concatenate(ns)


def draw(img, boxes, classes, scores):
    colors = [(0,0,255),(0,255,0),(255,0,0),(255,255,0),(0,255,255),(255,0,255),(128,128,0)]
    for b, c, s in zip(boxes, classes, scores):
        x1,y1,x2,y2 = map(int, b)
        co = colors[int(c)%7]
        cv2.rectangle(img, (x1,y1),(x2,y2), co, 2)
        label = f"{{CLASSES[int(c)]}} {{s:.2f}}"
        (tw,th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (x1,y1-th-6),(x1+tw+4,y1), co, -1)
        cv2.putText(img, label, (x1+2,y1-4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255,255,255), 1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', required=True)
    parser.add_argument('--img', required=True)
    parser.add_argument('--save', action='store_true')
    args = parser.parse_args()

    from rknnlite.api import RKNNLite
    rknn = RKNNLite()
    rknn.load_rknn(args.model)
    rknn.init_runtime()
    print("Model loaded.\\n")

    paths = []
    if os.path.isdir(args.img):
        paths = sorted([os.path.join(args.img,f) for f in os.listdir(args.img)
                       if f.lower().endswith(('.jpg','.png','.jpeg'))])
    else:
        paths = [args.img]

    total_ms = 0.0
    for i, p in enumerate(paths):
        img = cv2.imread(p)
        if img is None: continue
        oh, ow = img.shape[:2]
        lb, sc, px, py = letter_box(img, IMG_SIZE)
        inp = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB)
        t0 = time.perf_counter()
        outs = rknn.inference(inputs=[inp])
        ms = (time.perf_counter()-t0)*1000; total_ms += ms
        boxes, cl, sc = post_process(outs)
        if len(boxes):
            rb = boxes.copy()
            rb[:,[0,2]] = (rb[:,[0,2]]-px)/sc; rb[:,[1,3]] = (rb[:,[1,3]]-py)/sc
            rb[:,0],rb[:,2] = np.clip(rb[:,0],0,ow), np.clip(rb[:,2],0,ow)
            rb[:,1],rb[:,3] = np.clip(rb[:,1],0,oh), np.clip(rb[:,3],0,oh)
            rb = rb.astype(np.int32)
            print(f"[{{i+1}}/{{len(paths)}}] {{os.path.basename(p)}}: {{len(rb)}} objs, {{ms:.1f}}ms")
            if args.save:
                draw(img, rb, cl, sc)
                os.makedirs("results", exist_ok=True)
                cv2.imwrite(f"results/{{os.path.basename(p)}}", img)
        else:
            print(f"[{{i+1}}/{{len(paths)}}] {{os.path.basename(p)}}: 0 objs, {{ms:.1f}}ms")

    print(f"\\nDone. Avg={{total_ms/len(paths):.1f}}ms, FPS={{1000*len(paths)/total_ms:.1f}}")
    rknn.release()

if __name__ == '__main__':
    main()
'''.format(
        classes=tuple(CLASS_NAMES),
        obj_thresh=OBJ_THRESH,
        nms_thresh=NMS_THRESH,
        img_size=IMG_SIZE,
    )


def main():
    print("=" * 60)
    print("  Step 6: 打包部署文件")
    print("=" * 60)

    # 清空并重建部署目录
    if os.path.exists(DEPLOY_DIR):
        shutil.rmtree(DEPLOY_DIR)

    for sub in ['model', 'python', 'cpp', 'test_images']:
        os.makedirs(os.path.join(DEPLOY_DIR, sub))

    # 1. RKNN 模型
    if os.path.exists(RKNN_MODEL):
        shutil.copy(RKNN_MODEL, os.path.join(DEPLOY_DIR, 'model'))
        size = os.path.getsize(RKNN_MODEL) / 1024
        print(f"[1/6] RKNN模型: {size:.0f} KB")

    # 2. 标签文件
    with open(os.path.join(DEPLOY_DIR, 'model', 'label_list.txt'), 'w') as f:
        f.write('\n'.join(CLASS_NAMES) + '\n')
    print(f"[2/6] 标签文件: {len(CLASS_NAMES)} 类")

    # 3. Python 推理脚本
    script = generate_infer_script()
    with open(os.path.join(DEPLOY_DIR, 'python', 'infer_rknn.py'), 'w') as f:
        f.write(script)
    # 也复制原始例程脚本作为参考
    orig_py = os.path.join(RK_EXAMPLE_DIR, 'python', 'ppyoloe.py')
    if os.path.exists(orig_py):
        shutil.copy(orig_py, os.path.join(DEPLOY_DIR, 'python', 'ppyoloe_original.py'))
    print(f"[3/6] Python推理脚本")

    # 4. C++ 推理代码
    cpp_src = os.path.join(RK_EXAMPLE_DIR, 'cpp')
    for f in ['main.cc', 'postprocess.cc', 'postprocess.h', 'ppyoloe.h', 'CMakeLists.txt']:
        src = os.path.join(cpp_src, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(DEPLOY_DIR, 'cpp', f))
    # RK3588用 rknpu2
    rk_src = os.path.join(cpp_src, 'rknpu2', 'ppyoloe.cc')
    if os.path.exists(rk_src):
        shutil.copy(rk_src, os.path.join(DEPLOY_DIR, 'cpp', 'ppyoloe.cc'))
    print(f"[4/6] C++ 推理代码 (RKNPU2)")

    # 5. 测试图片
    if os.path.isdir(VAL_IMAGE_DIR):
        imgs = sorted([f for f in os.listdir(VAL_IMAGE_DIR)
                       if f.lower().endswith(('.jpg', '.png', '.jpeg'))])
        for f in imgs:
            shutil.copy(os.path.join(VAL_IMAGE_DIR, f),
                        os.path.join(DEPLOY_DIR, 'test_images', f))
        print(f"[5/6] 测试图片: {len(imgs)} 张")
    else:
        print(f"[5/6] 测试图片: 目录不存在, 跳过")

    # 6. README
    readme = f'''# PPyoloe_S RK3588 部署包

## 文件结构
```
deploy_rk3588/
├── model/
│   ├── ppyoloe_custom.rknn    # RKNN模型 (i8量化, 9.2MB)
│   └── label_list.txt          # {NUM_CLASSES}类标签
├── python/
│   ├── infer_rknn.py           # ★ 独立推理脚本 (推荐先验证)
│   └── ppyoloe_original.py    # 原始例程参考
├── cpp/                        # C++ 推理代码 (需rknn_model_zoo)
└── test_images/                # 测试图片
```

## 模型信息
| 属性 | 值 |
|------|-----|
| 模型 | PPyoloe_S (plus_crn_s) |
| 输入 | [1, 640, 640, 3] NHWC UINT8 |
| 输出 | 9路 (3分支 × [reg_dist, cls_score, score_sum]) |
| 类别 | {', '.join(CLASS_NAMES)} |
| 量化 | INT8 |
| dfl_len | {DFL_LEN} |
| OBJ_THRESH | {OBJ_THRESH} |
| NMS_THRESH | {NMS_THRESH} |

## 板端测试 (Python)

```bash
# 安装依赖
pip install rknn-toolkit-lite2 opencv-python numpy

# 单张图片
python3 python/infer_rknn.py --model model/ppyoloe_custom.rknn --img test_images/xxx.jpg --save

# 批量推理
python3 python/infer_rknn.py --model model/ppyoloe_custom.rknn --img test_images/ --save
```

## C++ 部署
将 cpp/ 下文件放入 rknn_model_zoo 项目对应位置编译。
'''
    with open(os.path.join(DEPLOY_DIR, 'README.md'), 'w') as f:
        f.write(readme)
    print(f"[6/6] README.md")

    # 统计
    total_size = 0
    for root, dirs, files in os.walk(DEPLOY_DIR):
        for f in files:
            total_size += os.path.getsize(os.path.join(root, f))
    print(f"\n{'='*60}")
    print(f"  ✅ 部署包已生成!")
    print(f"  {DEPLOY_DIR}")
    print(f"  总大小: {total_size/1024/1024:.1f} MB")
    print(f"{'='*60}")


if __name__ == '__main__':
    main()
