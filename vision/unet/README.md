# Road U-Net 道路分割

[视觉总览](../README.md) · [成对样本](../../samples/segmentation/) · [车端推理](../../vehicle/Smart-Car-RK3588S-Final/src/perception/unet_seg_async.cpp)

道路分割把 RGB 画面转换为像素级道路概率。车端取名为 `road` 的掩码，结合车体区域剔除、透视变换和边线跟踪生成候选中线。分割结果没有直接给出方向盘转角。

## 数据与训练

[数据整理脚本](prepare_road_seg_dataset_5_and_7.py) 按主文件名匹配原图和掩码，统一成 `images/train`、`images/val`、`masks/train`、`masks/val`。脚本重建输出目录，运行前先检查 `SOURCES` 和 `OUTPUT_ROOT`。样本原始 PNG 为调色板索引 0 和 1，预处理用 `mask > 0` 转为 0 和 255。若跳过该步，训练脚本的 `mask > 127` 可能将道路判为背景。

[网络结构](road_unet_pipeline/model_def.py) 使用 `UNetSmall`。[训练脚本](road_unet_pipeline/train_road_unet.py) 默认输入边长 224，批大小 8，最多 100 轮，BCE 和 Dice 损失权重各为 0.5。同时记录验证集 IoU 与 Dice。数据准备和训练脚本以本目录的 `data/` 为起点。运行前请核对各实验的数据子目录和输出位置。

## 导出并测试

| 环节 | 入口 |
| --- | --- |
| 训练权重转 ONNX | [export_road_unet_onnx.py](road_unet_pipeline/export_road_unet_onnx.py) |
| 电脑端检查概率与掩码 | [run_onnx_infer_images.py](road_unet_pipeline/run_onnx_infer_images.py) |
| 板端转换 | [INT8 量化](road_unet_pipeline/convert_road_unet_to_rknn.py) · [FP16 版本](road_unet_pipeline/convert_road_unet_to_rknn_fp16.py) |
| 单张图片推理 | [infer_rk3588_road_unet.py](road_unet_pipeline/infer_rk3588_road_unet.py) |
| 与 AR 帧源联调 | [读取共享内存](rk_test/rk_unet_shm_frame_grabber.py) · [实时分割](rk_test/rk_unet_shm_seg_infer.py) |

在已具备 RKNN 板端运行环境的设备上，从仓库根目录测试单图。

```bash
python3 vision/unet/road_unet_pipeline/infer_rk3588_road_unet.py \
  --model weights/unet/road_unet_224_int8_20260703.rknn \
  --image samples/segmentation/images/000302.jpg \
  --out_dir vision/unet/outputs
```

[批量测试脚本](rk_test/rk_unet_test.py) 从自身目录的 `model/` 和 `images/` 读取内容。随附模型来自 7 月 3 日测试包，训练脚本中还有其他日期的实验目录，无法由日期推定两者完全对应。
