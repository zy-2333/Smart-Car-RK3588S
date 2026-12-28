# 监控与辅助工具

[返回车载工程](../README.md) · [只读查看器](../../Final-Local/)

| 工具 | 用途 | 运行前注意 |
| --- | --- | --- |
| [monitor](monitor/) | 车载画面、定位画面、地图位置和录像回放 | 查看时使用电脑端只读启动器。 |
| [run_monitor.py](run_monitor.py) | 原始监控入口 | 可录制视频、发送定位命令和裁判系统请求，先核对网络配置。 |
| [video_receiver.py](video_receiver.py) | 单独接收车载 JPEG 分片并提供 MJPEG 页面 | 默认用 UDP 9008 和 HTTP 8080，避免与另一个接收器争用端口。 |
| [handle_for_ar.py](handle_for_ar.py) | 从手柄采集动作并通过 HTTP 发送到 AR 车辆 | 依赖 `inputs` 与 `requests`，会向配置的设备发送指令。 |
| [glb_ocr](glb_ocr/) | 离线解析 GLB 纹理，准备路牌推理示例 | 后续步骤会访问外部服务并追加写入提示词文件。 |

本次发布只保留配置模板。历史模拟接口包含按凭据片段匹配的逻辑，未随仓库发布。
