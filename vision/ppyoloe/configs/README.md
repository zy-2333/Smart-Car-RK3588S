# 十类检测实验配置

[返回检测说明](../README.md)

这些配置来自 PaddleDetection `release/2.5` 研发副本。按照 `configs/datasets` 和 `configs/ppyoloe` 的层级放入独立的框架工程，保留框架自己的 `runtime.yml` 和 `_base_`。数据集入口为 [custom_detection.yml](datasets/custom_detection.yml)，其中定义了 `dataset/custom` 下的训练图、验证图和 COCO 标注路径。

| 实验 | 初始权重 |
| --- | --- |
| [merged_finetune](ppyoloe/ppyoloe_plus_crn_s_merged_finetune.yml) | 早期自定义检测实验的 `best_model.pdparams` |
| [merged_finetune_v2](ppyoloe/ppyoloe_plus_crn_s_merged_finetune_v2.yml) | 上一轮 merged_finetune 最优权重 |
| [merged_scratch](ppyoloe/ppyoloe_plus_crn_s_merged_scratch.yml) | 配置指定的 COCO 预训练权重 |
| [merged_scratch_v2](ppyoloe/ppyoloe_plus_crn_s_merged_scratch_v2.yml) | 配置指定的 COCO 预训练权重 |

`scratch` 是实验文件名，具体初始化以 `pretrain_weights` 为准。这里没有包含每轮训练检查点或优化器状态。
