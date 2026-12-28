# TC264 v0.0.9 · 串口解析与执行环

[上位机协议对照](../README.md) · [逐飞组件许可文本](../COPYING)

此目录保存研发阶段的 `user/` 和 `code/`。在配套逐飞 TC264 工程里核对启动文件、芯片型号、时钟、板上引脚、库版本和中断向量后，才能构建完整固件。

| 阅读顺序 | 文件 | 作用 |
| --- | --- | --- |
| 1 | [cpu0_main.c](user/cpu0_main.c) | 初始化通信、速度 PID 和两个周期为 10 ms 的 PIT 通道。`cc60_pit_ch0_isr` 读取编码器与 IMU，调用电机和舵机控制。 |
| 2 | [parser.h](code/parser.h) · [parser.c](code/parser.c) | 接收状态机检查帧头、长度、数据、校验和、帧尾，然后由 `cmd_parser` 解析文本命令。 |
| 3 | [motor.c](code/motor.c) · [pid_control.c](code/pid_control.c) | 对照目标量、反馈量、左右轮 PID 和驱动输出。 |
| 4 | [servo_motor.c](code/servo_motor.c) · [sensor.c](code/sensor.c) | 查看转向执行与传感器读取。 |

串口头文件指定 UART2，发送引脚 P10.5，接收引脚 P10.6。这些定义属于历史接线。移植时对照实际原理图，重点核对控制量单位、舵机中值、限幅和停止逻辑。
