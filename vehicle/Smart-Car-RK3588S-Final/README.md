# RK3588S 车载工程

[项目首页](../../README.md) · [源码导读](src/) · [模型匹配表](../../weights/) · [监控入口](../Final-Local/)

主程序在 Linux 上读取 AR 系统创建的共享内存，调用 NPU 推理，提取路线，再由通信线程发送控制量。[CMakeLists.txt](CMakeLists.txt) 构建 C++17 目标 `smart-car`，默认采用 Release、`-march=native` 和链接时优化。建议在目标 AArch64 板上构建。

## 构建前准备

- 准备支持 C++17 的编译器、CMake、OpenCV 开发包、libcurl 开发包和 POSIX 线程环境。
- 从仓库根目录按[车载依赖清单](../../docs/dependencies.md#车载程序)准备 CSerialPort、并发队列、JSON 解析与 HTTP 客户端，再回到本目录。Rockchip 的运行库和 SDK 头文件需从相应发行版单独取得。
- [模型目录](models/)保留配置需要的标签与字典。模型权重统一放在仓库根部的 [weights](../../weights/)。构建完成后仍需配套模型和设备配置。

以下命令在本目录下执行。将 `RKNN_SDK` 指向已取得的 RKNN Toolkit2 v2.3.2 目录中的 `rknpu2/runtime/Linux/librknn_api`。

```bash
export RKNN_SDK=/path/to/rknn-toolkit2/rknpu2/runtime/Linux/librknn_api
mkdir -p third_party/rknn_api/include third_party/rknn_api/lib/aarch64
cp "$RKNN_SDK"/include/*.h third_party/rknn_api/include/
cp "$RKNN_SDK"/aarch64/librknnrt.so third_party/rknn_api/lib/aarch64/
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j2
ls -l build/smart-car build/libcserialport.so build/librknnrt.so
```

CMake 查找 `librknnrt.so` 时限制在工程的 `third_party/rknn_api/lib/aarch64`。构建完成后会把串口库与找到的 RKNN 运行库放到可执行文件旁，运行时搜索路径指向该目录。若更换 SDK，重新检查 CMake 缓存和板上驱动。

## 运行目录与配置

[app.cpp](src/app/app.cpp) 从当前目录向上搜索 `config.json`。默认模型和提示词路径以 `../models/`、`../prompt.md` 开头，运行工作目录应为本工程的 `build/`。在本地建立 `build/config.json` 作为设备副本，保留根目录原始配置作比较。

| 文件 | 作用 |
| --- | --- |
| [config.json](config.json) | 默认配置。任务开关、模型路径、透视参数、速度与转向参数、通信方式均从这里读取。 |
| [config1.json](config1.json) | 另一组实验参数，检测模型名为 `model-8-19-sc.rknn`，车辆避让和起步等参数也不同，程序不会自动切换。 |
| [env_example.json](env_example.json) | 个人凭据的结构示例。只有计划调用外部服务时才在本地建立 `env.json`。 |
| [prompt.md](prompt.md) | 文字推理任务使用的系统提示词。外部请求会包含识别文本，离线测试应在本地配置中关闭 `tasks.sign_recognition.enable`。 |

## 上车前逐项核对

1. **输入源**。启动外部 AR 帧源，确认 `/shm_ar_video` 已建立，帧号递增，宽高、像素顺序和垂直翻转一致。程序会等待共享内存，普通摄像头设备无法直接代替它。
2. **感知**。先单独测试 [U-Net](../../vision/unet/) 和 [OCR](../../vision/ocr/)。检测候选模型与分割候选模型的原名和配置不同，先对齐输入形状、输出含义与标签，再设置本地 `model_path`。
3. **控制**。默认使用 `/dev/ttyUSB0` 和 `921600`。检查协议、控制权、急停和车轮离地条件。程序建立通信后会尝试发送 `-rk`，退出清理时尝试发送 `-stop -rc`。历史 v0.0.9 的命令集有差异。
4. **现场参数**。核对 `tasks.show_frame.stream` 的目标地址，复查 `find_line` 标定点和 `tasks.camera_setup` 的设备。原配置会尝试锁定曝光，运行前确认适用于当前摄像头和 3A 服务。

上述条件均确认后，从 `build/` 运行 `./smart-car`。电脑端离线验证无需执行这一步。
