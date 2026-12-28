# 任务调度和数据流

[源码导读](../README.md) · [任务注册点](../app/task_runtime.cpp) · [配置](../../config.json)

| 配置项 | 默认状态 | 工作内容 |
| --- | --- | --- |
| [read_frame](task_read_frame.cpp) | 开 | 读共享内存，RGB 转 BGR，按配置垂直翻转并分发。 |
| [ppyoloe_detect](task_ppyoloe_detect.cpp) | 开 | 建立 2 个检测工作线程，按队列顺序取结果。 |
| [unet_seg](task_unet_seg.cpp) | 开 | 建立 3 个分割工作线程，优先取新结果。 |
| [decision](task_decision.cpp) | 开 | 用缓存路径更新元素状态，再由分割结果驱动巡线和指令输出。 |
| [show_frame](task_show_frame.cpp) | 开 | 叠加信息，默认开启 UDP 视频流，本地窗口和存盘关闭。 |
| [sign_recognition](task_sign_recognition.cpp) | 开 | 对路牌区域做 OCR，拼接文本并请求方向判断。 |
| [camera_setup](task_camera_setup.cpp) | 开 | 延时后锁定相机曝光，行为依赖现场设备。 |
| [udp_receiver](task_udp_receiver.cpp) | 关 | 处理额外 UDP 输入。 |
| [web_monitor](task_web_monitor.cpp) | 关 | 独立的车端监控任务。电脑端查看视频走 `show_frame.stream`。 |

[task_shared.cpp](task_shared.cpp) 中的 `dispatchFrameToPipelines` 给同一张图分配统一序号，两路推理共享图像。共享内存里的 `fid` 用于判重，决策匹配使用分发时的本地序号。排查错帧时请区分两者。

`decisionWorker` 每轮先尝试从检测池取一帧，按帧号查最近路径。随后处理分割结果并更新缓存。这两个步骤不同于 `RacePhase` 的起步、行驶和停车阶段。
