# 检测训练与导出流程

[标签差异](../README.md) · [十类训练配置](../configs/)

**先复制实验数据。** [第一步](step1_data_preprocess.py) 的 `DELETE_NO_LABEL` 默认为真，会删除缺少同名标注的原图，并可能重建 `data_coco`。第三步会修改 PaddleDetection 工作副本，第六步会重建部署目录。不要将唯一数据副本、团队仓库或本项目根目录设为输出路径。

| 顺序 | 脚本 | 输入与产物 |
| --- | --- | --- |
| 1 | [整理标注](step1_data_preprocess.py) | `../data/` 下同名 JPG 和 JSON，经缩放填充与划分后输出 COCO 数据。默认验证比例 0.15，随机种子 42。 |
| 2 | [训练](step2_train.sh) | 对应 PaddleDetection `release/2.5` 工作副本，生成数据集与训练配置，运行 S 或 M 规格模型训练。 |
| 3 | [导出 ONNX](step3_export_onnx.sh) | 使用最优权重和 [RKNN 导出补丁](../RK3588_example/ppyoloe/patch_for_model_export/ppyoloe_rknn_optimize.patch)，保留供后处理解码的多尺度分支。 |
| 4 | [转换 RKNN](step4_convert_rknn.py) | 目标平台 `rk3588`，默认 INT8。检查校准图片清单、输入尺寸与归一化设置。 |
| 5 | [验证 ONNX](step5_test_onnx.py) | 在 PC 上检查模型输出、解码、NMS 与绘制结果。 |
| 6 | [生成板端测试包](step6_package_deploy.py) | 汇总模型、标签、测试图和推理示例。脚本可从配套 RK3588 示例工程取 Python 与 C++ 文件。 |

原流程按 `pipeline/` 为工作目录，引用相邻的 `PaddleDetection/`、`data/` 和 `RK3588_example/`。仓库随附的是导出补丁，完整训练框架与板端示例需单独准备。先统一预处理、训练、测试和打包中的类别表，再选择相符的训练配置。
