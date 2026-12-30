# PP-YOLOE+ 目标检测

[视觉总览](../README.md) · [样本和标注](../../samples/) · [推理池](../../vehicle/Smart-Car-RK3588S-Final/src/perception/rknn_ppyoloe_pool.cpp)

检测器负责在一帧中同时定位车辆、行人、路牌、金币等元素。每个框使用图像像素坐标，后续决策会结合道路中线判断目标位于哪一侧、距离是否需要触发避让。

[COCO 转换](tools/convert_to_coco.py)、[ONNX 检查](tools/test_onnx_inference.py)和 [RKNN 转换](convert_rknn.py)按当前目录定位数据与模型。复现历史流程时请先核对[外部训练框架和导出补丁](pipeline/)。

## 三套标签的区别

早期 [pipeline](pipeline/) 脚本默认 7 类。后续 [训练配置](configs/) 使用 10 类，归档的[训练侧标签表](label_list.txt)和[车端标签表](../../vehicle/Smart-Car-RK3588S-Final/models/ppyoloe_s/label_list.txt)有三行不同。下表按从 0 开始的输出通道排列。

| 通道 | 训练侧 | 车端 | 影响 |
| --- | --- | --- | --- |
| 0 | `ban` | `sign` | 车端和第 6 通道共用文字名称 |
| 1 | `car` | `car` | 车辆 |
| 2 | `coin` | `coin` | 金币 |
| 3 | `door` | `door` | 门架 |
| 4 | `go_and_stop` | `go_and_stop` | 起停标志 |
| 5 | `human` | `people` | 行人模块按 `people` 比较字符串 |
| 6 | `sign` | `sign` | 路牌 |
| 7 | `speed` | `speed` | 限速牌 |
| 8 | `stone` | `stone` | 石块 |
| 9 | `traffif_light` | `traffic_light` | 保留原始标注拼写 |

若把训练标签直接替换到车端，行人模块的字符串判断就会发生变化。核对时请用带标注的图片验证每个通道，与模型导出时的类别顺序一起确认，避免按字母重排或直接删掉重复名称。

## 模型输出

[十类候选模型](../../weights/ppyoloe/ppyoloe_10cls.rknn) 同名 ONNX 的输入为 RGB、NCHW、640 × 640。实测有 9 个输出张量。20 × 20、40 × 40、80 × 80 三个尺度各包含 68 个边框分布通道、10 个分类通道和 1 个总分通道。68 个通道对应四个方向，每个方向 17 个离散值。后处理需要解码分布、映射回图像坐标并做非极大值抑制。

车端配置的置信度门限为 0.25，NMS 门限为 0.45。检查[近距离车辆样本](../../samples/detection/new_00044.json)时，先看框位置和通道，再看是否触发元素逻辑。识别出类别与发生避让属于不同阶段。
