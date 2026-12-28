# 设备与通信

[源码导读](../README.md) · [整车接口核对表](../../../../docs/interfaces.md)

- [comm_bridge.cpp](comm_bridge.cpp) 根据配置选择串口或 UDP。默认串口设备为 `/dev/ttyUSB0`，波特率 921600。
- [command_utils.cpp](command_utils.cpp) 将转向量、自动旋转标志、旋转系数和速度格式化为同一条文本指令。
- [uart.cpp](uart.cpp) 负责串口收发和组帧。发送格式是头字节 `AA`、长度、文本、累加和低 8 位、尾字节 `55`，累加范围包括头、长度和文本。
- [udp_transport.cpp](udp_transport.cpp) 实现 UDP 传输。电脑端视频的分片格式另见 [monitor](../../tools/monitor/)。
- [camera_util.cpp](camera_util.cpp) 处理相机曝光与相关服务。图像帧从 [read_frame](../tasks/task_read_frame.cpp) 的共享内存入口进入。

协议核对要同时看帧格式与帧内命令。历史固件能识别部分文本字段，仍可能无法执行本版本的转向命令。
