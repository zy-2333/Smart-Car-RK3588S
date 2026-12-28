# 滤波、计时与记录分析

[源码导读](../README.md)

| 文件 | 使用场景 |
| --- | --- |
| [first_order_lpf.hpp](first_order_lpf.hpp) | 跟踪转向误差的平滑过程，结合 [control.cpp](../control/control.cpp) 查看输入和滤波参数 |
| [time_counter.hpp](time_counter.hpp) | 查看时间间隔与计时状态，用于理解各任务的超时和阶段切换 |
| [analyze_record.cpp](analyze_record.cpp) | 查看记录分析流程，以及它对输入目录与文件格式的要求 |

`record_analyze.dir` 沿用现场设备的目录。回放 MP4 请使用[监控历史页](../../../Final-Local/)，无需依赖记录分析目录。
