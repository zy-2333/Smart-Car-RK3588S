#!/bin/bash
# ================================================================================
#  Step 3: 导出 ONNX 模型 (含RKNN优化)
# ================================================================================
#  功能:
#    1. 对 PaddleDetection 应用 RKNN 优化 Patch
#       (DFL移至后处理 + 新增score_sum输出)
#    2. 导出 Paddle 推理模型
#    3. 转换为 ONNX 格式
#
#  用法:
#    bash step3_export_onnx.sh
#
#  输入: PaddleDetection/output/ppyoloe_plus_crn_*_custom/ (step2训练产物)
#  输出: ../ppyoloe_custom.onnx
#
#  依赖: PaddleDetection (已训练), paddle2onnx
# ================================================================================

set -e

# ==============================================================================
#  >>> 参数修改区 <<<
# ==============================================================================

# ---- 模型选择 ----
MODEL_SIZE="${MODEL_SIZE:-S}"         # 模型大小: S 或 M (与训练时一致)

# ---- 权重文件 ----
# 使用训练得到的最佳模型 (mAP最高)
WEIGHTS_FILE="output/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom/best_model.pdparams"
# 也可以手动指定: WEIGHTS_FILE="output/xxx/model_final.pdparams"

# ---- ONNX导出参数 ----
ONNX_OPSET=13                         # ONNX opset版本 (11或13)
ONNX_OUTPUT="../ppyoloe_custom.onnx"  # ONNX输出路径

# ---- 路径配置 ----
PADDLEDET_DIR="../PaddleDetection"
PATCH_FILE="../ppyoloe_rknn_optimize.patch"

# ---- paddle2onnx版本 (兼容PaddlePaddle 2.x) ----
PADDLE2ONNX_VERSION="1.3.1"

# ---- GPU环境 ----
NVIDIA_LIB_PATH=""                    # 留空自动检测

# ==============================================================================
#  以下是脚本逻辑
# ==============================================================================

if [ -z "$NVIDIA_LIB_PATH" ]; then
    NVIDIA_LIB_PATH=$(find ~/.local/lib/python3.10/site-packages/nvidia -name "*.so*" -exec dirname {} \; 2>/dev/null | sort -u | paste -sd:)
fi
[ -n "$NVIDIA_LIB_PATH" ] && export LD_LIBRARY_PATH="${NVIDIA_LIB_PATH}:${LD_LIBRARY_PATH}"

cd "$(dirname "$0")"

echo "=============================================="
echo "  Step 3: 导出 ONNX 模型"
echo "  模型级别: PPyoloe_${MODEL_SIZE}"
echo "=============================================="

cd "$PADDLEDET_DIR"

# --- 1. 在独立的 PaddleDetection 副本中准备导出参数 ---
if [ ! -f "$PATCH_FILE" ]; then
    echo "请按 pipeline/README.md 准备外部 RKNN 导出补丁。" >&2
    exit 1
fi
if git apply --check "$PATCH_FILE" 2>/dev/null; then
    git apply --whitespace=nowarn "$PATCH_FILE"
elif ! git apply --reverse --check "$PATCH_FILE" 2>/dev/null; then
    echo "补丁与当前 PaddleDetection 不匹配，请核对基线版本。" >&2
    exit 1
fi

# 保留本项目在 RKNN 标准补丁之外的静态图导出调整。
python3 - <<'PY'
from pathlib import Path

path = Path("ppdet/engine/trainer.py")
src = path.read_bytes()
before = b"self.model, input_spec=input_spec)"
after = b"self.model, input_spec=input_spec, full_graph=True)"
if src.count(before) == 1 and after not in src:
    path.write_bytes(src.replace(before, after))
elif src.count(after) != 1 or before in src:
    raise SystemExit("未找到唯一的静态图导出调用，请检查框架版本")
PY

# --- 检查 paddle2onnx 版本 ---
P2O_VER=$(python3 -c "import paddle2onnx; print(paddle2onnx.__version__)" 2>/dev/null || echo "none")
echo "[CHECK] paddle2onnx: $P2O_VER"
if python3 -c "import paddle2onnx" 2>/dev/null; then
    P2O_MAJOR=$(python3 -c "import paddle2onnx; print(paddle2onnx.__version__.split('.')[0])")
    if [ "$P2O_MAJOR" -ge 2 ]; then
        echo "[WARN] paddle2onnx>=2.0 需要 PaddlePaddle>=3.0，降级到 ${PADDLE2ONNX_VERSION}..."
        pip install "paddle2onnx<2.0" --quiet
    fi
else
    pip install "paddle2onnx<2.0" --quiet
fi

# --- 2. 导出 Paddle 推理模型 ---
echo "[2/3] 导出 Paddle 推理模型..."
set -o pipefail
python3 tools/export_model.py \
    -c "configs/ppyoloe/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom.yml" \
    -o weights="${WEIGHTS_FILE}" \
    exclude_nms=True trt=True exclude_post_process=True use_gpu=False \
    --rknn 2>&1 | tail -5

INFER_DIR="output_inference/ppyoloe_plus_crn_${MODEL_SIZE,,}_80e_custom"
echo "       推理模型: $INFER_DIR"
ls -lh "$INFER_DIR"/model.pd* 2>/dev/null

# --- 3. 转 ONNX ---
echo "[3/3] 转换为 ONNX..."
paddle2onnx \
    --model_dir "$INFER_DIR" \
    --model_filename model.pdmodel \
    --params_filename model.pdiparams \
    --opset_version ${ONNX_OPSET} \
    --save_file "$ONNX_OUTPUT" 2>&1

echo ""
echo "=============================================="
echo "  ✅ ONNX 导出完成!"
echo "  $(ls -lh "$ONNX_OUTPUT" | awk '{print $5, $NF}')"
echo "=============================================="

# 验证
python3 -c "
import onnx
m = onnx.load('$ONNX_OUTPUT')
print(f'  Input:  {m.graph.input[0].name} {[d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]}')
print(f'  Outputs: {len(m.graph.output)} tensors')
for o in m.graph.output:
    print(f'    {o.name}: {[d.dim_value for d in o.type.tensor_type.shape.dim]}')
print(f'  Opset: {m.opset_import[0].version}')
" 2>/dev/null
