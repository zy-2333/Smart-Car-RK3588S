#include "tasks.hpp"

#include <chrono>
#include <iostream>
#include <string>
#include <thread>

#include "app/app_context.hpp"
#include "io/camera_util.hpp"

namespace {

// ============================================================
// 曝光锁定工作线程：程序启动计时 lockDelayMs 毫秒后，
// 锁定指定摄像头当前曝光值（可选先冻结 rkaiq_3A 进程）。
//
// 采用分段睡眠（每 100ms 检查一次退出标志）：
// 程序在计时结束前退出时放弃锁定，避免 join 等待整个延迟周期。
// ============================================================
void exposureLockWorker(AppContext* ctx, std::string devicePath,
                        int lockDelayMs, bool freeze3aService)
{
    const auto deadline =
        std::chrono::steady_clock::now() + std::chrono::milliseconds(lockDelayMs);
    while (ctx->isRunning.load(std::memory_order_acquire) &&
           std::chrono::steady_clock::now() < deadline)
    {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    // 程序已提前退出：放弃曝光锁定
    if (!ctx->isRunning.load(std::memory_order_acquire)) {
        std::cout << "[INFO] 程序退出，跳过摄像头曝光锁定" << std::endl;
        return;
    }

    std::cout << "[INFO] 曝光锁定计时结束 (" << lockDelayMs << "ms)，锁定摄像头 "
              << devicePath << " 当前曝光值" << std::endl;
    camera_util::lockCameraExposure(devicePath, freeze3aService);
}

}  // namespace

void initTask_camera_setup(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: camera_setup" << std::endl;
        return;
    }

    // 摄像头设备节点路径（RK3588+OV13855 平台为 sensor subdev 节点）
    const std::string devicePath = task.value("device_path", std::string("/dev/v4l-subdev2"));
    // 曝光锁定延迟：程序启动计时多少毫秒后锁定（默认 5000ms = 5 秒）
    const int lockDelayMs = task.value("lock_delay_ms", 5000);
    // 锁定前是否冻结 rkaiq_3A 进程（RK sensor 无硬件自动曝光，必填 true；
    // SIGSTOP 暂停而非杀死，需 root/CAP_KILL。
    // 若使用带硬件自动曝光的 USB 摄像头可设 false）
    const bool freeze3aService = task.value("freeze_3a_service", true);

    if (lockDelayMs <= 0) {
        std::cerr << "[WARN] camera_setup.lock_delay_ms 必须为正数，已忽略无效配置"
                  << std::endl;
        return;
    }

    // 起后台线程：计时结束后锁定曝光，线程执行完自动退出
    ctx.threads.emplace_back(exposureLockWorker, &ctx, devicePath, lockDelayMs, freeze3aService);
}
