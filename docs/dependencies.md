# 按模块准备依赖

[项目首页](../README.md) · [版本来源](sources.md) · [许可索引](../licenses/)

阅读源码、查看样本或运行[只读监控](../vehicle/Final-Local/)无需准备板级驱动。以下命令供构建对应模块时使用。在仓库根目录的 Linux 终端或 Git Bash 中执行，按需要选择一组即可。

`git archive` 从个人仓库的历史提交中提取指定组件，`tar -xk` 遇到同名文件会拒绝覆盖。请使用干净的工作目录。生成的依赖目录已加入 `.gitignore`。源码 ZIP 没有版本记录，请按[首页步骤](../README.md)克隆仓库。

## 车载程序

[车载构建说明](../vehicle/Smart-Car-RK3588S-Final/)使用的 CSerialPort 版本头为 `5.0.0.251211`。并发队列使用 moodycamel，JSON 使用 nlohmann/json 3.12.0，路牌推理客户端依赖 `openai.hpp` 与系统 libcurl。

```bash
git archive 8fde71d16314f650fa766e48d3b5a729b6c5e1b4 -- \
  vehicle/Smart-Car-RK3588S-Final/third_party/{CSerialPort,moodycamel,nlohmann,openai} | tar -xk
```

另行准备 OpenCV 和 [RKNN Toolkit2 v2.3.2 的 Linux Runtime](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknpu2/runtime/Linux/librknn_api)。按车载构建说明放置 `include/rknn_api.h` 和 AArch64 版 `librknnrt.so`。本仓库无需初始化子模块。

## 场外定位

[定位工程](../localization/)使用 AprilTag 和 nlohmann/json 3.12.0。原工程的 AprilTag 包版本标记为 3.4.5，线程兼容文件经过本地调整。可按以下方式取得当时的副本。

```bash
git archive 8fde71d16314f650fa766e48d3b5a729b6c5e1b4 -- \
  localization/apriltag localization/include/nlohmann | tar -xk
```

## 训练和实验

- [PP-YOLOE+ 流水线](../vision/ppyoloe/pipeline/)列有 PaddleDetection 的基线、导出补丁的准备命令和标签差异。
- [TC264 控制代码](../embedded/tc264-v0.0.9/)需要另行准备匹配硬件的逐飞工程，接入方法见该目录。
- [早期 ROS 实验](../experiments/unet/ros/)使用 [RKNN Model Zoo](https://github.com/airockchip/rknn_model_zoo) 的 `py_utils`。以下命令补齐通用模块，服务和调试代码保留在当前项目中。

```bash
git archive 8fde71d16314f650fa766e48d3b5a729b6c5e1b4 -- \
  experiments/unet/ros/src/{py_utils,test_code/py_utils}/{coco_utils,onnx_executor,pytorch_executor,rknn_executor}.py | tar -xk
```
