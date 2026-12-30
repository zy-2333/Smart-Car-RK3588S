# 组件来源与许可

[项目来源](../docs/sources.md) · [依赖清单](../docs/dependencies.md) · [项目首页](../README.md)

[TC264 控制入口](../embedded/tc264-v0.0.9/user/cpu0_main.c)基于逐飞的 CPU0 模板改写，保留原文件的声明和 [GPL v3 全文](../embedded/COPYING)。[早期 ROS 实验](../experiments/unet/ros/)保留了[原目录的许可文本](../experiments/unet/ros/LICENSE)。

下表列出独立获取的组件及其原始声明。使用历史快照时，以各文件附带的许可为准。

| 组件 | 查阅位置 |
| --- | --- |
| 串口 | [CSerialPort](https://github.com/itas109/CSerialPort) · [快照中的许可和例外说明](https://github.com/zy-2333/Smart-Car-RK3588S/blob/8fde71d16314f650fa766e48d3b5a729b6c5e1b4/vehicle/Smart-Car-RK3588S-Final/third_party/CSerialPort/LICENSE) · [GPL v3 附文](GPL-3.0.txt) |
| 并发与数据解析 | [moodycamel ConcurrentQueue](https://github.com/cameron314/concurrentqueue) · [nlohmann/json](https://github.com/nlohmann/json) |
| HTTP 客户端 | [openai.hpp 文件头](https://github.com/zy-2333/Smart-Car-RK3588S/blob/8fde71d16314f650fa766e48d3b5a729b6c5e1b4/vehicle/Smart-Car-RK3588S-Final/third_party/openai/openai.hpp) |
| 场外定位 | [AprilTag](https://github.com/AprilRobotics/apriltag) |
| 训练与移植 | [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection/tree/e3f8dd16bffca04060ec1edc388c5a618e15bbf8) · [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) · [RKNN Toolkit2](https://github.com/airockchip/rknn-toolkit2) · [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) |

项目源码、模型、样本和依赖的来源不同。此索引没有为整个仓库额外指定统一许可。
