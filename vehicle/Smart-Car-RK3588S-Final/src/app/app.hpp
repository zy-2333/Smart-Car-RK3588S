#pragma once

/**
 * @brief 运行应用主流程。
 *
 * 执行顺序：
 * 1. 加载并校验配置文件；
 * 2. 初始化通信桥、控制参数与已启用任务；
 * 3. 进入主循环，等待停止信号；
 * 4. 统一执行线程与通信资源清理。
 *
 * @param configPath 配置文件路径
 * @return int 0 表示正常退出，-1 表示初始化失败
 */
int runApp(const char* configPath);
