#include "app.hpp"

#include <iostream>
#include <string>

#ifndef _WIN32
#include <csignal>
#endif

#include <opencv2/opencv.hpp>

#include "app_config.hpp"
#include "app_context.hpp"
#include "io/camera_util.hpp"
#include "task_runtime.hpp"
#include "utils/analyze_record.hpp"

#ifndef _WIN32
// ============================================================
// SIGINT 信号处理：Ctrl+C 时正常退出
// ============================================================
static std::atomic<bool>* g_isRunning = nullptr;

static void signalHandler(int /*signum*/)
{
    std::cout << "\n[INFO] 收到中断信号 (Ctrl+C)，正在退出..." << std::endl;
    if (g_isRunning) {
        g_isRunning->store(false, std::memory_order_release);
    }
}
#endif

void analyzeRecord(const nlohmann::json& config)
{
    const nlohmann::json recordAnalyzeConfig = config.value("record_analyze", nlohmann::json::object());
    if (!recordAnalyzeConfig.value("enable", false)) {
        return;
    }
    const std::string recordDir = recordAnalyzeConfig.value("dir", "");
    if (recordDir.empty()) {
        std::cerr << "[ERROR] 配置文件中未指定 record_analyze.dir" << std::endl;
        return;
    }

    main_analyze(recordDir);
}

int runApp(const char* configPath)
{
    // ============================================================
    // 限制 OpenCV 内部线程数为 1，避免与应用自身线程叠加导致 CPU 超载。
    // 本项目已自行管理 ~19 个线程（推理池 worker、
    // 决策/显示/通信等），OpenCV 默认使用全部 CPU 核数会导致有效
    // 线程数远超物理核心数，大量时间浪费在线程切换而非实际计算上。
    // 单线程 OpenCV 下单个操作（resize/cvtColor 等）的绝对耗时略增，
    // 但消除了 19×N 的线程风暴，整体吞吐量和帧率稳定性大幅提升。
    // ============================================================
    cv::setNumThreads(1);

    AppContext context;
    context.isRunning.store(true, std::memory_order_release);

#ifndef _WIN32
    // 注册 SIGINT 信号处理，Ctrl+C 时正常退出（效果等同于视频窗口按 Q）
    g_isRunning = &context.isRunning;
    std::signal(SIGINT, signalHandler);
#endif

    // 1) 解析配置路径：空参数时向上逐级查找默认配置文件。
    std::string resolvedConfigPath;
    if (configPath != nullptr && configPath[0] != '\0') {
        resolvedConfigPath = configPath;
    } else {
        resolvedConfigPath = findConfigFile("config.json", 3);
        if (resolvedConfigPath.empty()) {
            std::cerr << "[ERROR] 未找到配置文件 config.json（向上查找 3 层）" << std::endl;
            return -1;
        }
    }

    // 2) 加载配置，失败时直接退出，避免进入不完整初始化状态。
    std::string loadError;
    if (!loadConfigFromFile(resolvedConfigPath, context.config, &loadError)) {
        std::cerr << loadError << std::endl;
        return -1;
    }

    // 2.5) 程序启动早期打印摄像头设备列表（纯 V4L2 查询，失败仅警告不影响主流程）。
    camera_util::printCameraList();

    // 3) 根据配置初始化运行时（通信桥、控制器、任务线程等）。
    TaskRuntime runtime(context);
    if (!runtime.initializeFromConfig())
    {
        runtime.cleanup();
        return -1;
    }

    // 4) 阻塞运行直到某个任务将 isRunning 置为 false。
    runtime.runUntilStop();

    // 5) 统一回收线程与通信资源。
    runtime.cleanup();

    analyzeRecord(context.config);

    return 0;
}
