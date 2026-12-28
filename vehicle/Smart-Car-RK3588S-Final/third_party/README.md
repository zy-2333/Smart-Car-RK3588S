# 构建依赖

[回到构建步骤](../README.md) · [来源与许可](../../../docs/sources.md)

| 路径 | 作用 |
| --- | --- |
| [CSerialPort](CSerialPort/) | CMake 子项目，提供 UART 通信。版本头标记 `5.0.0.251211`。 |
| [moodycamel](moodycamel/) | 线程之间传递任务和结果使用的并发队列 |
| [nlohmann](nlohmann/) | JSON 配置和请求、响应解析 |
| [openai](openai/) | 路牌任务调用兼容接口使用的 C++ 客户端，链接 libcurl |
| `rknn_api/` | 在本地补齐 Rockchip SDK。CMake 需要 `include/rknn_api.h` 与 `lib/aarch64/librknnrt.so`。 |

归档参考的 SDK 为 [RKNN Toolkit2 v2.3.2 的 Linux 运行库目录](https://github.com/airockchip/rknn-toolkit2/tree/v2.3.2/rknpu2/runtime/Linux/librknn_api)。主头文件与该版本的 Git 文件对象标识一致。以下为归档文件 SHA-256，可用于区分版本。

```text
c48e11a6f41b451a5fd1e4ad774ea60252d3d94f78bee9b21ea3d21b21deba9a  include/rknn_api.h
d31fc19c85b85f6091b2bd0f6af9d962d5264a4e410bfb536402ec92bac738e8  lib/aarch64/librknnrt.so
```
