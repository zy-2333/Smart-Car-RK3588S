# 组件与许可文件

[项目来源](../docs/sources.md) · [工程首页](../README.md)

下表按组件列出原始声明或随附许可，便于查阅各依赖的来源。

| 组件 | 参考位置 |
| --- | --- |
| 逐飞 TC264 开源库相关文件 | [源文件声明](../embedded/tc264-v0.0.9/user/cpu0_main.c) · [GPL v3 文本](../embedded/COPYING) |
| [CSerialPort v5.0.0](https://github.com/itas109/CSerialPort/tree/v5.0.0) | [原项目许可和例外说明](../vehicle/Smart-Car-RK3588S-Final/third_party/CSerialPort/LICENSE) · [GPL v3 附文](GPL-3.0.txt) |
| [nlohmann/json](https://github.com/nlohmann/json) | [车载工程的 MIT 许可](../vehicle/Smart-Car-RK3588S-Final/third_party/nlohmann/LICENSE.MIT) · [定位工程的 MIT 许可](../localization/include/nlohmann/LICENSE.MIT) |
| moodycamel ConcurrentQueue | [头文件中的版权与许可](../vehicle/Smart-Car-RK3588S-Final/third_party/moodycamel/concurrentqueue.h) |
| C++ OpenAI 客户端 | [openai.hpp 文件头](../vehicle/Smart-Car-RK3588S-Final/third_party/openai/openai.hpp) |
| AprilTag | [随源码提供的许可](../localization/apriltag/LICENSE.md) |
| [PaddleDetection](https://github.com/PaddlePaddle/PaddleDetection/tree/release/2.5)、[PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 和 [RKNN 工具链](https://github.com/airockchip/rknn-toolkit2) | 训练和移植所用的上游项目。完整框架与 SDK 由各项目分别提供。 |

项目源码、模型、样本和依赖的来源不同。此索引没有为整个仓库额外指定统一许可。
