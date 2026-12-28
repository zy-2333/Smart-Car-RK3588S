#!/bin/bash
# ================================================================================
#  Step 2: PPyoloe 模型训练
# ================================================================================
#  功能:
#    1. 检查 PaddleDetection 环境 (自动克隆/安装缺失的组件)
#    2. 生成数据集配置和模型配置文件
#    3. 启动训练 (支持 S/M 级别切换)
#    4. 每5轮保存一次checkpoint，自动评估mAP
#
#  用法:
#    bash step2_train.sh              # 默认训练 PPyoloe_S
#    MODEL_SIZE=M bash step2_train.sh # 训练 PPyoloe_M
#
#  输入: ../data_coco/ (step1的输出)
#  输出: PaddleDetection/output/ppyoloe_plus_crn_*_custom/
#
#  依赖: PaddlePaddle-GPU, PaddleDetection release/2.5, pycocotools
# ================================================================================

set -e

# ==============================================================================
#  >>> 参数修改区 <<<
# ==============================================================================

# ---- 训练配置 ----
MODEL_SIZE="${MODEL_SIZE:-S}"         # 模型大小: S (小/快) 或 M (中/精)
EPOCHS=80                             # 训练轮数
BATCH_SIZE=8                          # 批大小 (RTX 4060 8GB 建议8)
WORKER_NUM=2                          # 数据加载进程数
USE_GPU=true                          # 是否使用GPU
PRETRAIN_WEIGHTS="https://paddledet.bj.bcebos.com/models/ppyoloe_plus_crn_s_80e_coco.pdparams"
                                      # 预训练权重URL (留空则从头训练)

# ---- 路径配置 ----
PADDLEDET_DIR="../PaddleDetection"    # PaddleDetection 目录
COCO_DIR="../data_coco"               # COCO 数据集目录 (step1输出)
CLASS_NAMES=(                         # 类别列表 (必须与step1一致!)
    "ban" "coin" "door" "go_and_stop"
    "speed" "stone" "traffif_light"
)

# ---- 环境配置 (仅首次运行需要) ----
PADDLE_VERSION="2.6.2.post120"        # PaddlePaddle GPU 版本
PADDLE_CUDA_INDEX="https://www.paddlepaddle.org.cn/packages/stable/cu120/"
PADDLEDET_REPO="https://gitee.com/paddlepaddle/PaddleDetection.git"
PADDLEDET_BRANCH="release/2.5"

# ---- GPU环境 (RTX 4060 需额外设置cuDNN路径) ----
NVIDIA_LIB_PATH=""                    # nvidia cuda/cudnn 库路径 (留空自动检测)

# ==============================================================================
#  以下是脚本逻辑
# ==============================================================================

NUM_CLASSES=${#CLASS_NAMES[@]}
CUSTOM_CONFIG="configs/ppyoloe/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom.yml"

echo "=============================================="
echo "  Step 2: PPyoloe_${MODEL_SIZE} 训练"
echo "  类别数: ${NUM_CLASSES}"
echo "  轮数: ${EPOCHS} | batch_size: ${BATCH_SIZE}"
echo "=============================================="

# --- 检测并设置NVIDIA库路径 ---
if [ -z "$NVIDIA_LIB_PATH" ]; then
    NVIDIA_LIB_PATH=$(find ~/.local/lib/python3.10/site-packages/nvidia -name "*.so*" -exec dirname {} \; 2>/dev/null | sort -u | paste -sd:)
fi
if [ -n "$NVIDIA_LIB_PATH" ]; then
    export LD_LIBRARY_PATH="${NVIDIA_LIB_PATH}:${LD_LIBRARY_PATH}"
fi

cd "$(dirname "$0")"

# --- 1. 检查 PaddlePaddle ---
if ! python3 -c "import paddle; print(paddle.__version__)" 2>/dev/null | grep -q "."; then
    echo "[SETUP] 安装 PaddlePaddle GPU ${PADDLE_VERSION}..."
    pip uninstall paddlepaddle -y 2>/dev/null || true
    pip install paddlepaddle-gpu==${PADDLE_VERSION} -i ${PADDLE_CUDA_INDEX}
fi
echo "[CHECK] PaddlePaddle: $(python3 -c 'import paddle; print(paddle.__version__)')"

# --- 2. 检查 PaddleDetection ---
if [ ! -d "$PADDLEDET_DIR" ]; then
    echo "[SETUP] 克隆 PaddleDetection..."
    git clone --depth=1 "$PADDLEDET_REPO" "$PADDLEDET_DIR"
    cd "$PADDLEDET_DIR"
    git fetch --depth=1 origin "$PADDLEDET_BRANCH":refs/remotes/origin/"$PADDLEDET_BRANCH"
    git checkout -b "$PADDLEDET_BRANCH" origin/"$PADDLEDET_BRANCH" 2>/dev/null || git checkout "$PADDLEDET_BRANCH"
    pip install -r requirements.txt
    pip install -e .
    cd -
fi
echo "[CHECK] PaddleDetection: $PADDLEDET_DIR"

cd "$PADDLEDET_DIR"

# --- 3. 检查pycocotools ---
python3 -c "from pycocotools.coco import COCO" 2>/dev/null || pip install pycocotools

# --- 4. 降级protobuf (PaddleDet 2.5兼容性) ---
python3 -c "import google.protobuf; v=google.protobuf.__version__; assert int(v.split('.')[0])<4" 2>/dev/null || \
    pip install "protobuf>=3.20.2,<4" 2>/dev/null

# --- 5. 创建数据集目录结构 ---
echo "[SETUP] 创建数据集链接..."
mkdir -p dataset/custom/annotations
ln -sf "$(realpath "$COCO_DIR")/train" dataset/custom/train 2>/dev/null || true
ln -sf "$(realpath "$COCO_DIR")/val"   dataset/custom/val   2>/dev/null || true
cp "$COCO_DIR/annotations/train.json" dataset/custom/annotations/train.json
cp "$COCO_DIR/annotations/val.json"   dataset/custom/annotations/val.json

# --- 6. 生成数据集配置文件 ---
cat > configs/datasets/custom_detection.yml << EOF
metric: COCO
num_classes: ${NUM_CLASSES}

TrainDataset:
  !COCODataSet
    image_dir: train
    anno_path: annotations/train.json
    dataset_dir: dataset/custom
    data_fields: ['image', 'gt_bbox', 'gt_class', 'is_crowd']

EvalDataset:
  !COCODataSet
    image_dir: val
    anno_path: annotations/val.json
    dataset_dir: dataset/custom

TestDataset:
  !ImageFolder
    anno_path: annotations/val.json
    dataset_dir: dataset/custom
EOF

# --- 7. 生成模型配置文件 ---
if [ "$MODEL_SIZE" = "S" ]; then
    DEPTH_MULT=0.33; WIDTH_MULT=0.50
else
    DEPTH_MULT=0.67; WIDTH_MULT=0.75
fi

cat > "$CUSTOM_CONFIG" << EOF
_BASE_: [
  '../datasets/custom_detection.yml',
  '../runtime.yml',
  './_base_/optimizer_80e.yml',
  './_base_/ppyoloe_plus_crn.yml',
  './_base_/ppyoloe_plus_reader.yml',
]

log_iter: 100
snapshot_epoch: 5
weights: output/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom/model_final
pretrain_weights: ${PRETRAIN_WEIGHTS}
depth_mult: ${DEPTH_MULT}
width_mult: ${WIDTH_MULT}

num_classes: ${NUM_CLASSES}
EOF

echo "[INFO] 配置文件已生成: $CUSTOM_CONFIG"

# --- 8. 启动训练 ---
echo ""
echo "=============================================="
echo "  开始训练..."
echo "  配置: $CUSTOM_CONFIG"
echo "  输出: output/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom/"
echo "=============================================="
echo ""

python3 tools/train.py \
    -c "$CUSTOM_CONFIG" \
    --eval \
    -o use_gpu=${USE_GPU} \
       epoch=${EPOCHS} \
       TrainReader.batch_size=${BATCH_SIZE} \
       worker_num=${WORKER_NUM} \
       pretrain_weights="${PRETRAIN_WEIGHTS}" \
       2>&1 | tee "../training_log_$(date +%Y%m%d_%H%M%S).txt"

echo ""
echo "=============================================="
echo "  ✅ 训练完成!"
echo "  模型保存在: output/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom/"
echo "=============================================="
