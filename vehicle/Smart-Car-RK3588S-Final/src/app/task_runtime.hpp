#pragma once

#include "app_context.hpp"

/**
 * @brief 任务运行时编排器。
 *
 * 该类负责把 AppContext 中的配置与各功能任务连接起来，
 * 覆盖“初始化 -> 运行等待 -> 统一清理”的完整生命周期。
 */
class TaskRuntime {
public:
    explicit TaskRuntime(AppContext& context);

    /**
     * @brief 根据配置完成运行时初始化。
     *
     * 主要顺序：
     * 1) 初始化通信桥（可选监听）；
     * 2) 初始化控制参数；
     * 3) 逐个初始化并启动 enable=true 的任务（任务名硬编码直接分派）；
     * 4) 初始化巡线相关参数。
     */
    bool initializeFromConfig();

    /**
     * @brief 主线程等待运行结束。
     *
     * 当任一任务将 ctx_.isRunning 置为 false 后退出等待。
     */
    void runUntilStop();

    /**
     * @brief 统一停止并清理运行时资源。
     *
     * 包括：设置停止标记、等待线程退出、关闭通信桥接。
     */
    void cleanup();

private:
    AppContext& ctx_;

    // 初始化通信桥（UART/UDP）及其收发工作线程。
    bool initializeCommBridge();

    // 加载控制参数并初始化 PD 控制器。
    void initControl();

    // 逐个手动调用各任务初始化函数（省略注册表间接层）。
    void initTasks();

    // 读取巡线模块配置（sideline + 透视变换）。
    void initFindLine();

    // 等待所有已启动线程结束。
    void joinThreads();
};
