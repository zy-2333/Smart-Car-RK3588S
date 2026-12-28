# 程序入口与运行时

[上一级](../README.md) · [默认配置](../../config.json)

1. [main.cpp](main.cpp) 调用 [app.cpp](app.cpp) 的 `runApp`。程序通过 [app_config.cpp](app_config.cpp) 查找配置并建立运行上下文。
2. [app_context.hpp](app_context.hpp) 集中持有任务状态、模型队列、路径缓存和线程对象。跟踪一个跨线程变量时，先在此确认归属。
3. [task_runtime.cpp](task_runtime.cpp) 的 `initializeFromConfig` 负责初始化，`initTasks` 按配置注册各任务。主线程在 `runUntilStop` 等待退出，`cleanup` 执行清理。

通信初始化可能申请下位机控制权。仅调试页面时请使用[只读启动器](../../../Final-Local/)，避免运行整个车载程序。
