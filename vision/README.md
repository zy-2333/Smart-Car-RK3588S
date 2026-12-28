# 视觉模型与板端移植

[返回首页](../README.md) · [模型权重](../weights/) · [标注样本](../samples/)

三条视觉链路的输出分别服务于目标定位、道路几何和路牌语义。检测与分割共享整帧图像，文字识别按路牌事件触发。三者有各自的输入尺寸、后处理和验证方法。

| 任务 | 训练或转换入口 | 输入示例 | 输出与使用方 |
| --- | --- | --- | --- |
| [PP-YOLOE+](ppyoloe/) | PaddleDetection → ONNX → RKNN | [出租车与金币](../samples/detection/new_00044.jpg) | 目标框、分数和类别，交给[赛道元素](../vehicle/Smart-Car-RK3588S-Final/src/elements/) |
| [Road U-Net](unet/) | PyTorch → ONNX → INT8 / FP16 RKNN | [分岔图](../samples/segmentation/images/000302.jpg) 与[掩码](../samples/segmentation/masks/000302.png) | 道路二值图，交给[中线提取](../vehicle/Smart-Car-RK3588S-Final/src/perception/sideline.cpp) |
| [PaddleOCR](ocr/) | 文字检测与识别模型分别转换 | [带数字的路牌](../samples/detection/new2_00026.jpg) | 字符序列，交给[路牌推理任务](../vehicle/Smart-Car-RK3588S-Final/src/tasks/task_sign_recognition.cpp) |

## 建议的验证顺序

1. 取一组图片与标注，核对颜色通道、缩放、填充和坐标。检测图已是 640 × 640，分割图是 640 × 480。
2. 在电脑上对照[本次 ONNX 验证记录](../docs/verification.md)，先检查张量形状和输出是否为有限值。
3. 使用独立环境做 RKNN 转换。INT8 校准应覆盖实际场景，仓库内少量样本仅供阅读和功能检查。
4. 在板端用同一张图核对预处理、类别顺序、分割阈值和 OCR 字典，最后再接入异步车载链路。

历史脚本保留原始目录常量。训练和打包前，请在实验副本里检查输入输出目录，特别是会清理旧文件的步骤。
