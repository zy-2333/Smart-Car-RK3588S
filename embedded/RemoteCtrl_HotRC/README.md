# HotRC 遥控接收与模式切换

[返回下位机说明](../README.md)

[接收驱动](zf_device_uart_receiver.c) 和[接口头文件](zf_device_uart_receiver.h) 对应逐飞工程的 `libraries/zf_device`。应用层由 [RemoteCtrl.c](RemoteCtrl.c) 和 [RemoteCtrl.h](RemoteCtrl.h) 提供。

- `RemoteCtrl_Program` 汇总按键、控制模式与接收机状态。
- `RemoteCtrl_Direction_Speed` 根据控制状态处理方向和速度，`CtrlMode_Switch` 处理模式变化。
- `UART_RECEIVER_FALL` 根据接收完成标志更新失联状态。联调时要确认标志变化后执行器的实际行为。

这一模块与历史 TC264 应用代码分别保存。对接之前，确认接收机通道映射、中断挂接、调用周期以及遥控和车载程序之间的控制权交接。
