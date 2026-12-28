# 模型下载与版本对应

[项目首页](../README.md) · [视觉工程](../vision/) · [样本](../samples/) · [验证记录](../docs/verification.md)

在 RK3588S 上做板端测试，直接使用本目录的 RKNN 文件。在普通电脑上查看模型结构或做 CPU 推理，下载下方 ONNX 附件。所有文件保留归档原名。

## 板端权重

| 模块 | 文件 | 大小 | 与默认配置的关系 |
| --- | --- | ---: | --- |
| PP-YOLOE+ | [ppyoloe_10cls.rknn](ppyoloe/ppyoloe_10cls.rknn) | 9.20 MiB | 十类候选，原配置指定 `model-7-10.rknn`。需核对[类别顺序](../vision/ppyoloe/)。 |
| U-Net | [road_unet_224_int8_20260703.rknn](unet/road_unet_224_int8_20260703.rknn) | 17.88 MiB | 7 月 3 日板端测试包使用的 INT8 模型，原配置指定 `model-7-6.rknn`。 |
| OCR 文字检测 | [det.rknn](ocr/det.rknn) | 3.75 MiB | 与默认配置同名，转换目录和板端测试目录的文件哈希一致。 |
| OCR 文字识别 | [rec.rknn](ocr/rec.rknn) | 6.74 MiB | 与默认配置同名，需配套[字符字典](../vehicle/Smart-Car-RK3588S-Final/models/ocr/ppocr_keys_v1.txt)。 |

检测和分割的两个配置文件名在归档中均无同名权重。请先验证候选模型，再在本机 `build/config.json` 设置路径，不要仅靠改名认定版本。OCR 字典与板端测试目录内的字典逐字节相同。`.rknn` 文件头和哈希已核对，仍需目标开发板才能验证 NPU 执行效果。

## PC 端 ONNX

以下模型保存在 [v1.0.0 发版附件](https://github.com/zy-2333/Smart-Car-RK3588S/releases/tag/v1.0.0)。可单独下载，克隆仓库无需同时取回这些文件。

| 下载 | 大小 | 单张图片输入 | 本次检查到的输出 |
| --- | ---: | --- | --- |
| [ppyoloe_10cls.onnx](https://github.com/zy-2333/Smart-Car-RK3588S/releases/download/v1.0.0/ppyoloe_10cls.onnx) | 28.75 MiB | `1 × 3 × 640 × 640` | 3 个尺度，各含回归、分类、总分分支 |
| [road_unet_224_20260703.onnx](https://github.com/zy-2333/Smart-Car-RK3588S/releases/download/v1.0.0/road_unet_224_20260703.onnx) | 66.60 MiB | `1 × 3 × 224 × 224` | `1 × 1 × 224 × 224` |
| [ppocrv4_det.onnx](https://github.com/zy-2333/Smart-Car-RK3588S/releases/download/v1.0.0/ppocrv4_det.onnx) | 4.55 MiB | `1 × 3 × 480 × 480` | `1 × 1 × 480 × 480` |
| [ppocrv4_rec.onnx](https://github.com/zy-2333/Smart-Car-RK3588S/releases/download/v1.0.0/ppocrv4_rec.onnx) | 10.36 MiB | `1 × 3 × 48 × 320` | `1 × 40 × 6625` |

OCR 的两个 ONNX 来自转换工程的 `official_onnx` 目录。它们可供检查输入输出约定，部署文件与导出文件的完整转换过程尚未重现。

## 完整性检查

Linux 下从仓库根目录执行以下命令。第二条校验命令假定四个 ONNX 已下载到 `weights/`。

```bash
sha256sum -c weights/SHA256SUMS
(cd weights && sha256sum -c ONNX-SHA256SUMS)
```

Windows 可以用 `Get-FileHash -Algorithm SHA256` 对照 [RKNN 清单](SHA256SUMS) 与 [ONNX 清单](ONNX-SHA256SUMS)。哈希用于核对下载内容，模型是否满足赛道任务还需通过实际输入验证。
