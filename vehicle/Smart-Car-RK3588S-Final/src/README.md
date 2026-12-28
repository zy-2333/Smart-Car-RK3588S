# 车载源码导读

[车载工程](../README.md) · [按单帧追踪](../../../docs/frame-walkthrough.md)

建议先读 [main.cpp](app/main.cpp) → [app.cpp](app/app.cpp) → [task_runtime.cpp](app/task_runtime.cpp)，再跟一张图进入 [task_read_frame.cpp](tasks/task_read_frame.cpp) 和 [task_decision.cpp](tasks/task_decision.cpp)。

| 模块 | 负责的工作 | 阅读时关注 |
| --- | --- | --- |
| [app](app/) | 进程入口、配置、运行上下文、线程生命周期 | 哪些状态由多个任务共享 |
| [tasks](tasks/) | 将读帧、推理、决策、显示和文字识别串起来 | 谁生产数据，谁触发下一次决策 |
| [perception](perception/) | NPU 推理池、OCR、道路边界与中线提取 | 网络输出怎样转成目标框与路径 |
| [elements](elements/) | 车辆、行人、金币、路牌的状态机 | 谁在占用车道，谁可以修改速度 |
| [control](control/) | 速度分档、路径采样和非线性 PD | 横向误差怎样变成转向量 |
| [io](io/) | 串口、UDP、相机和消息格式 | 文本指令如何封装，如何收发 |
| [utils](utils/) | 一阶滤波、时间统计和记录分析 | 如何检查时延与控制变化 |
