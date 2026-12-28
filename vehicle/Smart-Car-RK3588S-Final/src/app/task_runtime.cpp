#include "task_runtime.hpp"

#include <chrono>
#include <iostream>
#include <thread>
#include <vector>

#include "tasks/tasks.hpp"
#include "tasks/task_shared.hpp"
#include "control/control.hpp"
#include "io/camera_util.hpp"
#include "io/comm_bridge.hpp"
#include "perception/sideline.hpp"

namespace {

void commBridgeWorker(AppContext* ctx)
{
    // send 用 wait_dequeue_timed 阻塞等待，有指令时立即唤醒发送；
    // recv 用 try_dequeue 非阻塞出队，每次循环顺带检查。
    const bool isPrintSend = isCommBridgePrintSend();
    const bool isPrintRecv = isCommBridgePrintRecv();

    while (ctx->isRunning.load(std::memory_order_acquire))
    {
        std::string sendData;
        if (ctx->sendQueue.wait_dequeue_timed(sendData, 20))
        {
            {
                std::lock_guard<std::mutex> cmdLk(ctx->cmdMutex);
                ctx->cmd = sendData;
            }
            int result = sendCommBridgeText(sendData);
            if (isPrintSend) {
                std::cout << "[COMM] Send: " << sendData << " Code: " << result << std::endl;
            }
        }

        std::string recvData;
        if (ctx->recvQueue.try_dequeue(recvData))
        {
            if (isPrintRecv) {
                std::cout << "[COMM] Received from Comm Bridge: " << recvData << std::endl;
            }
        }
    }
}

}  // namespace

TaskRuntime::TaskRuntime(AppContext& context) : ctx_(context)
{
}

bool TaskRuntime::initializeFromConfig()
{
    // 初始化顺序：先装配通信/控制参数，再逐个初始化任务，最后初始化巡线参数。
    if (!initializeCommBridge()) {
        return false;
    }

    initControl();
    initTasks();
    initFindLine();

    return true;
}

void TaskRuntime::runUntilStop()
{
    if (ctx_.threads.empty()) {
        return;
    }

    // 主线程只做保活等待，真正业务处理在各任务线程中完成。
    while (ctx_.isRunning.load(std::memory_order_acquire)) {
        std::this_thread::sleep_for(std::chrono::milliseconds(1000));
    }
}

void TaskRuntime::cleanup()
{
    // 先广播停止信号，再等待所有线程退出，避免资源提前释放。
    ctx_.isRunning.store(false, std::memory_order_release);

    joinThreads();

    // 退出时恢复自动曝光：仅当本次运行停止过 rkaiq_3A 服务才重启。
    // 此时曝光锁定线程已退出，不会再有 V4L2 写入与 3A 抢占。
    camera_util::restoreAutoExposure();

    if (isCommBridgeOpen())
    {
        // 与下位机保持约定：退出前发送停止命令，移交下位机控制权
        if (sendCommBridgeText("-stop -rc")) {
            std::cout << "[INFO] 发送停止命令成功" << std::endl;
        } else {
            std::cerr << "[WARN] 发送停止命令失败" << std::endl;
        }

        stopCommBridgeListen();
        closeCommBridge();
    }
}

bool TaskRuntime::initializeCommBridge()
{
    if (!initCommBridge(ctx_.config)) {
        std::cerr << "[ERROR] 初始化通信桥接配置失败" << std::endl;
        return false;
    }

    if (!openCommBridge()) {
        std::cerr << "[ERROR] 打开通信桥接失败" << std::endl;
        return false;
    }

    if (!isCommBridgeOpen()) {
        return true;
    }

    // 获得下位机控制权
    std::cout << "[INFO] 下位机控制权请求结果: " << sendCommBridgeText("-rk") << std::endl;

    const CommBridgeMode connectMode = getCommBridgeMode();
    // 只要桥接被启用（发送或监听任一场景），都启动统一 worker 处理队列。
    const bool shouldStartWorker = (connectMode != CommBridgeMode::None) || isCommBridgeListenEnabled();

    if (isCommBridgeListenEnabled())
    {
        if (!startCommBridgeListen(&ctx_.recvQueue)) {
            std::cerr << "[ERROR] 启动通信桥接接收监听失败" << std::endl;
            return false;
        }
    }

    if (shouldStartWorker) {
        ctx_.threads.emplace_back(commBridgeWorker, &ctx_);
    }

    return true;
}

void TaskRuntime::initControl()
{
    if (ctx_.config.contains("control")) {
        control::initFromConfig(ctx_.config["control"]);
    } else {
        control::initFromConfig(nlohmann::json::object());
    }
}

void TaskRuntime::initTasks()
{
    const auto configTasks = ctx_.config.value("tasks", nlohmann::json::object());
    if (!configTasks.is_object()) {
        std::cerr << "[WARN] tasks should be an object." << std::endl;
        return;
    }

    const auto findConfig = [configTasks] (const std::string& taskName) -> nlohmann::json {
        return configTasks.value(taskName, nlohmann::json::object());
    };
    
    // 逐个手动初始化（省略注册表间接层，任务名在此处硬编码）。
    // 各 init 函数内部自行检查 enable，未配置或禁用时跳过。
    initTask_read_frame         (ctx_, findConfig("read_frame"));
    initTask_ppyoloe_detect     (ctx_, findConfig("ppyoloe_detect"));
    initTask_unet_seg           (ctx_, findConfig("unet_seg"));
    initTask_show_frame         (ctx_, findConfig("show_frame"));
    initTask_decision           (ctx_, findConfig("decision"));
    initTask_udp_receiver       (ctx_, findConfig("udp_receiver"));
    initTask_sign_recognition   (ctx_, findConfig("sign_recognition"));
    initTask_web_monitor        (ctx_, findConfig("web_monitor"));
    initTask_camera_setup       (ctx_, findConfig("camera_setup"));
}

void TaskRuntime::initFindLine()
{
    auto findLineConfig = ctx_.config.value("find_line", nlohmann::json::object());
    if (!findLineConfig.is_object()) {
        return;
    }

    // 程序启动时显式设置：巡左边线
    ctx_.decisionContext.sidelineDir = 0;

    // ---- 全局透视变换矩阵：统一在 find_line 中配置并计算 ----
    // 正向（原图→变换空间）用于 warpPerspective / perspectiveTransform
    // 逆向（变换空间→原图）用于 sideline 模式结果回投
    const auto perspectiveSrc = parsePerspectivePoints(
        findLineConfig.value("perspective_src", nlohmann::json::array()),
        {cv::Point2f(0, 0), cv::Point2f(640, 0), cv::Point2f(640, 480), cv::Point2f(0, 480)});
    const auto perspectiveDst = parsePerspectivePoints(
        findLineConfig.value("perspective_dst", nlohmann::json::array()),
        {cv::Point2f(0, 0), cv::Point2f(640, 0), cv::Point2f(640, 480), cv::Point2f(0, 480)});
    ctx_.perspectiveMatrix = cv::getPerspectiveTransform(perspectiveSrc, perspectiveDst);
    ctx_.perspectiveMatrixInv = ctx_.perspectiveMatrix.inv();

    // DecisionContext 指针指向全局实例，供 element 代码通过 DecisionContext 访问
    ctx_.decisionContext.perspectiveMatrix = &ctx_.perspectiveMatrix;
    ctx_.decisionContext.perspectiveMatrixInv = &ctx_.perspectiveMatrixInv;

    // ---- 巡线专用大画布矩阵：平移 dst 点列到贴底居中位置（不缩放道路） ----
    // 仅巡线使用，全局 perspectiveMatrix 保持 640×480 不变（coin 等元素仍用全局矩阵）。
    // 大画布为远处道路内容预留空间，避免被 640×480 上边界截断。
    const float laneScale = findLineConfig.value("lane_ipm_scale", 1.0f);
    if (laneScale > 1.0f) {
        // 从 perspective_dst 边界求道路矩形中心 X 与底边 Y（用于贴底居中）
        float minDstX = perspectiveDst.front().x, maxDstX = minDstX;
        float maxDstY = perspectiveDst.front().y;
        for (const auto& p : perspectiveDst) {
            if (p.x < minDstX) minDstX = p.x;
            if (p.x > maxDstX) maxDstX = p.x;
            if (p.y > maxDstY) maxDstY = p.y;
        }
        const float roadCenterX = (minDstX + maxDstX) / 2.0f;
        const float roadBottomY = maxDstY;
        const float laneW = 640.0f * laneScale;
        const float laneH = 480.0f * laneScale;
        ctx_.laneOffset = cv::Point2f(laneW / 2.0f - roadCenterX, laneH - roadBottomY);

        // dst 点列整体平移，平移不改变道路像素尺寸（road_width 等参数不变）
        std::vector<cv::Point2f> dstLane = perspectiveDst;
        for (auto& p : dstLane) {
            p += ctx_.laneOffset;
        }
        ctx_.laneMatrix = cv::getPerspectiveTransform(perspectiveSrc, dstLane);
        ctx_.laneIpmSize = cv::Size(static_cast<int>(laneW + 0.5f), static_cast<int>(laneH + 0.5f));
    }

    // 加载 sideline 配置（需在透视矩阵计算之后，用于预计算 IPM 有效底边）
    if (laneScale > 1.0f) {
        // 大画布模式：传入 laneMatrix + 大画布尺寸，预计算大画布有效底边
        sideline::init(findLineConfig.value("sideline", nlohmann::json::object()), 0.5f,
                       ctx_.laneMatrix, ctx_.laneIpmSize);
    } else {
        sideline::init(findLineConfig.value("sideline", nlohmann::json::object()), 0.5f,
                       ctx_.perspectiveMatrix);
    }

}

void TaskRuntime::joinThreads()
{
    for (auto& thread : ctx_.threads)
    {
        if (thread.joinable()) {
            thread.join();
        }
    }
    std::cout << "[INFO] 所有线程已结束" << std::endl;
}
