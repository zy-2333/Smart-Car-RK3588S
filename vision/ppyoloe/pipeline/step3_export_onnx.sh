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
PATCH_FILE="../RK3588_example/ppyoloe/patch_for_model_export/ppyoloe_rknn_optimize.patch"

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

cd "$PADDLEDET_DIR"

# --- 1. 应用 RKNN 优化 Patch ---
echo "[1/3] 应用 RKNN 优化 Patch..."
PATCH_APPLIED=false
if git apply --check "$PATCH_FILE" 2>/dev/null; then
    git apply "$PATCH_FILE" 2>/dev/null && PATCH_APPLIED=true
    echo "       Patch 应用成功"
else
    # 检查是否已经打过patch
    if grep -q "rknn_optimize" ppdet/engine/trainer.py 2>/dev/null; then
        echo "       Patch 已存在，跳过"
        PATCH_APPLIED=true
    else
        echo "       Patch 应用失败，尝试手动修改..."
        # 手动修改 export_model.py 添加 --rknn 参数
        if ! grep -q "\-\-rknn" tools/export_model.py 2>/dev/null; then
            sed -i '/parser.add_argument.*\-\-output_dir/a\    parser.add_argument("\-\-rknn", action="store_true", default=False, help="Export model optimized for rknn.")' tools/export_model.py
            sed -i 's/trainer.export(FLAGS.output_dir)/trainer.export(FLAGS.output_dir, FLAGS.rknn)/' tools/export_model.py
        fi
        # 修改 trainer.py
        if ! grep -q "rknn_optimize" ppdet/engine/trainer.py 2>/dev/null; then
            sed -i 's/def export(self, output_dir=.output_inference.):/def export(self, output_dir="output_inference", rknn_optimize=False):/' ppdet/engine/trainer.py
            sed -i '/if not os.path.exists(save_dir):/i\        if rknn_optimize:\n            print("export model optimized for RKNN")\n            self.model.rknn_optimize = True\n            self.model.yolo_head.rknn_optimize = True\n' ppdet/engine/trainer.py
        fi
        # 修改 yolo.py — 在 yolo_head_outs 后添加 early return
        if ! grep -q "rknn_optimize" ppdet/modeling/architectures/yolo.py 2>/dev/null; then
            sed -i '/yolo_head_outs = self.yolo_head(neck_feats)/a\            if getattr(self, "rknn_optimize", False):\n                return yolo_head_outs' ppdet/modeling/architectures/yolo.py
        fi
        # 修改 ppyoloe_head.py — 输出 reg_dist + sigmoid(cls) + score_sum
        if ! grep -q "rknn_optimize" ppdet/modeling/heads/ppyoloe_head.py 2>/dev/null; then
            python3 -c "
import re
path = 'ppdet/modeling/heads/ppyoloe_head.py'
with open(path) as f:
    content = f.read()
# 在 forward_eval 开头插入 rk_out_list 初始化
content = content.replace(
    'def forward_eval(self, feats):',
    'def forward_eval(self, feats):\n        if getattr(self, \"rknn_optimize\", False):\n            rk_out_list = []'
)
# 在 cls_logit, reg_dist 计算后插入 rknn 输出逻辑
old = '            reg_dist = self.pred_reg[i](self.stem_reg[i](feat, avg_feat))'
new = '''            reg_dist = self.pred_reg[i](self.stem_reg[i](feat, avg_feat))
            if getattr(self, 'rknn_optimize', False):
                rk_out_list.append(reg_dist)
                rk_out_list.append(F.sigmoid(cls_logit))
                rk_out_list.append(paddle.clip(rk_out_list[-1].sum(1, keepdim=True), 0, 1))
                continue'''
content = content.replace(old, new)
# 在 cls_score_list.append 后添加 early return
old2 = '        cls_score_list = paddle.concat(cls_score_list, axis=-1)'
new2 = '''        if getattr(self, 'rknn_optimize', False):
            return rk_out_list
        cls_score_list = paddle.concat(cls_score_list, axis=-1)'''
content = content.replace(old2, new2)
with open(path, 'w') as f:
    f.write(content)
print('Manual patch applied to ppyoloe_head.py')
"
        fi
        # 修复 PaddlePaddle 2.6 兼容性
        if grep -q "full_graph" ppdet/engine/trainer.py 2>/dev/null; then
            echo "       full_graph 已设置"
        else
            sed -i 's/paddle.jit.to_static(\n                self.model, input_spec=input_spec)/paddle.jit.to_static(\n                self.model, input_spec=input_spec, full_graph=True)/' ppdet/engine/trainer.py 2>/dev/null || true
        fi
        PATCH_APPLIED=true
    fi
fi

# --- 2. 导出 Paddle 推理模型 ---
echo "[2/3] 导出 Paddle 推理模型..."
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
