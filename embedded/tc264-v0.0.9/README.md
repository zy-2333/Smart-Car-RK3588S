# TC264 v0.0.9 · 串口解析与执行环

[上位机协议对照](../README.md) · [逐飞组件许可文本](../COPYING)

`code/` 保存应用层逻辑。`user/` 仅保留集成了控制循环与接收中断的 CPU0 入口，文件开头沿用逐飞的版权声明。此处不包含完整固件工程。

| 阅读顺序 | 文件 | 作用 |
| --- | --- | --- |
| 1 | [cpu0_main.c](user/cpu0_main.c) | 初始化通信、速度 PID 和两个周期为 10 ms 的 PIT 通道。`cc60_pit_ch0_isr` 读取编码器与 IMU，调用电机和舵机控制。 |
| 2 | [parser.h](code/parser.h) · [parser.c](code/parser.c) | 接收状态机检查帧头、长度、数据、校验和、帧尾，然后由 `cmd_parser` 解析文本命令。 |
| 3 | [motor.c](code/motor.c) · [pid_control.c](code/pid_control.c) | 对照目标量、反馈量、左右轮 PID 和驱动输出。 |
| 4 | [servo_motor.c](code/servo_motor.c) · [sensor.c](code/sensor.c) | 查看转向执行与传感器读取。 |

## 接入已有 TC264 工程

- 使用配套的逐飞工程提供 `zf_common_headfile.h`、芯片启动、时钟、外设驱动、CPU1 入口和中断配置。将 `code/` 下的应用头文件加入工程包含路径，按类型声明顺序引入 [typedef.h](code/typedef.h) 和 [function_prototype.h](code/function_prototype.h)。
- 对照 CPU0 入口合并 `cc60_pit_ch0_isr`、`cc60_pit_ch1_isr` 和 `uart2_rx_isr`，避免在默认中断文件中重复定义。历史配置中两个 PIT 通道都由 CPU0 处理，优先级依次为 30 和 31，UART2 接收优先级为 38。UART0 调试中断由板级工程管理。
- [variable.h](code/variable.h) 含有变量定义，只能由一个编译单元引入。先核对原工程的 PID 参数、编码器方向与量纲，再移植控制逻辑。

串口头文件指定 UART2，发送引脚 P10.5，接收引脚 P10.6。这些定义属于历史接线。移植时对照实际原理图，重点核对控制量单位、舵机中值、限幅和停止逻辑。
