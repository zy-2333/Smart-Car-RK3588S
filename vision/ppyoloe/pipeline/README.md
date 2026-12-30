# 检测训练与导出流程

[标签差异](../README.md) · [十类训练配置](../configs/)

**先复制实验数据。** [第一步](step1_data_preprocess.py) 的 `DELETE_NO_LABEL` 默认为真，会删除缺少同名标注的原图，并可能重建 `data_coco`。第三步会修改 PaddleDetection 工作副本，第六步要求部署目录尚未创建。不要将唯一数据副本、团队仓库或本项目根目录设为输出路径。

| 顺序 | 脚本 | 输入与产物 |
| --- | --- | --- |
| 1 | [整理标注](step1_data_preprocess.py) | `../data/` 下同名 JPG 和 JSON，经缩放填充与划分后输出 COCO 数据。默认验证比例 0.15，随机种子 42。 |
| 2 | [训练](step2_train.sh) | 对应 PaddleDetection `release/2.5` 工作副本，生成数据集与训练配置，运行 S 或 M 规格模型训练。 |
| 3 | [导出 ONNX](step3_export_onnx.sh) | 使用最优权重和 下方的 RKNN 导出补丁，保留供后处理解码的多尺度分支。 |
| 4 | [转换 RKNN](step4_convert_rknn.py) | 目标平台 `rk3588`，默认 INT8。检查校准图片清单、输入尺寸与归一化设置。 |
| 5 | [验证 ONNX](step5_test_onnx.py) | 在 PC 上检查模型输出、解码、NMS 与绘制结果。 |
| 6 | [生成板端测试包](step6_package_deploy.py) | 打包模型、标签、测试图和独立 Python 推理脚本。 |

## 准备框架与导出补丁

训练副本的基线为 [PaddleDetection release/2.5](https://github.com/PaddlePaddle/PaddleDetection/tree/e3f8dd16bffca04060ec1edc388c5a618e15bbf8)。以下命令从仓库根目录开始，在独立环境中取得框架和原流程使用的 RKNN 补丁。先确认本地没有同名工程和补丁。

```bash
cd vision/ppyoloe
git clone --no-checkout --filter=blob:none https://github.com/PaddlePaddle/PaddleDetection.git
git -C PaddleDetection checkout --detach e3f8dd16bffca04060ec1edc388c5a618e15bbf8
python3 -m pip install -r PaddleDetection/requirements.txt
python3 -m pip install -e PaddleDetection
git show 8fde71d16314f650fa766e48d3b5a729b6c5e1b4:vision/ppyoloe/RK3588_example/ppyoloe/patch_for_model_export/ppyoloe_rknn_optimize.patch > ppyoloe_rknn_optimize.patch
cd pipeline
```

进入 `pipeline/` 后执行各步。第三步会确认补丁可应用或已应用，并保留本项目的 `full_graph=True` 调整。导出时每个尺度分别返回边框分布、类别概率和分数和，三种尺度合计 9 路输出。遇到版本不匹配时会停止，避免只改动部分导出逻辑。

默认打包流程使用[早期七类标签](../standalone_7cls/model/label_list.txt)。复用[十类配置](../configs/)前，先统一预处理、训练、验证和打包的类别顺序。可直接查看[独立推理脚本](../standalone_7cls/python/infer_rknn.py)。
