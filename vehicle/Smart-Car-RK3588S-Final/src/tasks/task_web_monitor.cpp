/**
 * @file task_web_monitor.cpp
 * @brief UDP 监视器任务 —— 替代原 WebSocket 实现
 *
 * 单线程 UDP 监听，接收来自 Flask monitor 的控制/PID 命令。
 * 协议基于 JSON over UDP，通过 type 字段区分消息类型：
 *
 *   Flask → 车端:
 *     {"type":"control","speed":100,"direction":"左","offset":0.5}
 *     {"type":"get_pid"}
 *     {"type":"set_pid","params":[{...}]}
 *
 *   车端 → Flask（仅 get_pid / set_pid 有回复，通过 recvfrom 获取发送者地址回复）:
 *     {"type":"pid","params":[{...}]}
 *
 * control 命令直接执行，无回复。get_pid/set_pid 回复 PID 参数确认。
 *
 * 线程模型：
 *   - 单一 UDP 监听线程：bind → recvfrom（100ms 超时）→ 分发处理
 *   - 无定时器、无实时推送
 */

#include "tasks.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <mutex>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>

#include "nlohmann/json.hpp"

#include "app/app_context.hpp"
#include "control/control.hpp"
#include "elements/decision_config.hpp"
#include "perception/sideline.hpp"

// ============================================================================
// 匿名命名空间：UDP 监视器内部实现
// ============================================================================
namespace {

// ---- 配置 ----
struct WebMonitorConfig {
    int listenPort = 9011;   // UDP 监听端口
};

// ---- 全局状态（任务单例） ----
WebMonitorConfig  g_config;
int               g_socketFd = -1;                         // UDP socket 句柄

// PID 参数存储（vector<{speed, kp, kp2, kd, nearRate, farRate, ...}>）
std::vector<nlohmann::json> g_pidParams;
std::mutex                   g_pidMutex;

// ============================================================================
// 子流程：构建 PID 参数 JSON
// ============================================================================
std::string buildPidJson()
{
    std::lock_guard<std::mutex> lock(g_pidMutex);
    nlohmann::json j;
    j["type"]   = "pid";
    j["params"] = g_pidParams;
    return j.dump();
}

// ============================================================================
// 子流程：处理 control 消息
// ============================================================================
// 解析 {"type":"control","speed":...,"direction":"...","offset":...}
//   - speed     → control::setSpeed() 更新基础速度
//   - direction → 切换巡线方向（左/右道路边线）
//   - offset    → sideline::setOffsetRatio() 调整偏移量
void applyControlJson(AppContext* ctx, const nlohmann::json& j)
{

    if (j.contains("speed")) {
        double speed = j["speed"].get<double>();
        control::setSpeed(speed);
    }

    if (j.contains("direction")) {
        std::string dir = j["direction"].get<std::string>();
        if (dir == "左") {
            ctx->decisionContext.sidelineDir = 0;
        } else if (dir == "右") {
            ctx->decisionContext.sidelineDir = -1;
        }
    }

    if (j.contains("offset")) {
        float offset = j["offset"].get<float>();
        sideline::setOffsetRatio(offset);
    }
}

// ============================================================================
// 子流程：处理 set_pid 消息
// ============================================================================
// 解析 {"type":"set_pid","params":[{speed,kp,kp2,kd,...}]}
// 更新本地 PID 参数缓存
void applyPidJson(const nlohmann::json& j)
{
    if (!j.contains("params") || !j["params"].is_array()) return;

    std::lock_guard<std::mutex> lock(g_pidMutex);
    g_pidParams.clear();
    for (const auto& item : j["params"]) {
        g_pidParams.push_back(item);
    }
    std::cout << "[WebMonitor] PID 参数已更新，共 " << g_pidParams.size() << " 组" << std::endl;
}

// ============================================================================
// 子流程：加载 PID 参数初始值
// ============================================================================
// 从 config.json["control"]["speed_pd"] 读取 PID 参数表作为初始值。
// 完整包含 9 个字段：speed / kp / kp2 / kd / near_rate / far_rate /
// far_weight / curve_coeff / rotate_k。
void loadPidParamsFromConfig(const nlohmann::json& config)
{
    std::lock_guard<std::mutex> lock(g_pidMutex);
    g_pidParams.clear();

    const auto& speedPd = config.value("control", nlohmann::json::object())
                                .value("speed_pd", nlohmann::json::array());
    for (const auto& entry : speedPd) {
        nlohmann::json item;
        item["speed"]       = entry.value("speed", 0.0);
        item["kp"]          = entry.value("kp", 0.0);
        item["kp2"]         = entry.value("kp2", 0.0);
        item["kd"]          = entry.value("kd", 0.0);
        item["near_rate"]   = entry.value("near_rate", 0.0);
        item["far_rate"]    = entry.value("far_rate", 0.0);
        item["far_weight"]  = entry.value("far_weight", 0.0);
        item["curve_coeff"] = entry.value("curve_coeff", 0.0);
        item["rotate_k"]    = entry.value("rotate_k", 0.0);
        g_pidParams.push_back(item);
    }

    if (!g_pidParams.empty()) {
        std::cout << "[WebMonitor] PID 参数已加载，共 " << g_pidParams.size() << " 组" << std::endl;
    }
}

// ============================================================================
// 子流程：UDP 监听工作线程入口
// ============================================================================
// 创建 UDP socket → 绑定监听端口 → 进入 recvfrom 循环分发命令。
// recvfrom 超时 100ms，用于定期检查 ctx.isRunning 以响应退出信号。
void webMonitorWorker(AppContext* ctx, int listenPort)
{

    // ---- 创建 UDP socket ----
    g_socketFd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_socketFd < 0) {
        std::cerr << "[WebMonitor] 创建 UDP socket 失败" << std::endl;
        return;
    }

    // ---- 设置地址复用 ----
    int reuseAddr = 1;
    setsockopt(g_socketFd, SOL_SOCKET, SO_REUSEADDR, &reuseAddr, sizeof(reuseAddr));

    // ---- 设置接收超时（用于定期检查 ctx.isRunning） ----
    timeval tv{};
    tv.tv_sec  = 0;
    tv.tv_usec = 100000;  // 100ms
    setsockopt(g_socketFd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    // ---- 绑定监听端口 ----
    sockaddr_in localAddr{};
    localAddr.sin_family      = AF_INET;
    localAddr.sin_port        = htons(static_cast<std::uint16_t>(listenPort));
    localAddr.sin_addr.s_addr = htonl(INADDR_ANY);

    if (bind(g_socketFd, reinterpret_cast<const sockaddr*>(&localAddr), sizeof(localAddr)) != 0) {
        std::cerr << "[WebMonitor] 绑定端口 " << listenPort << " 失败" << std::endl;
        close(g_socketFd);
        g_socketFd = -1;
        return;
    }

    std::cout << "[WebMonitor] UDP 监听已启动，端口 " << listenPort << std::endl;

    // ---- 接收循环 ----
    // 检查 AppContext::isRunning，与主线程 cleanup() 中的停止信号联动
    static constexpr int kBufferSize = 2048;
    char buffer[kBufferSize];

    while (ctx->isRunning.load(std::memory_order_acquire))
    {
        sockaddr_in remoteAddr{};
        socklen_t   remoteAddrLen = sizeof(remoteAddr);
        int recvLen = static_cast<int>(recvfrom(
            g_socketFd, buffer, kBufferSize, 0,
            reinterpret_cast<sockaddr*>(&remoteAddr), &remoteAddrLen));

        // 超时或错误 → 继续循环检查 ctx.isRunning
        if (recvLen <= 0) {
            continue;
        }

        std::string payload(buffer, buffer + recvLen);

        // 仅处理 JSON 文本（首字符为 '{'）
        if (payload.empty() || payload[0] != '{') continue;

        nlohmann::json j;
        try {
            j = nlohmann::json::parse(payload);
        } catch (const nlohmann::json::exception& e) {
            std::cerr << "[WebMonitor] JSON 解析失败: " << e.what() << std::endl;
            continue;
        }

        std::string type = j.value("type", "");

        if (type == "control") {
            // control 命令：直接执行，无回复
            applyControlJson(ctx, j);
        } else if (type == "get_pid") {
            // 向发送者回复 PID 参数
            std::string response = buildPidJson();
            sendto(g_socketFd, response.data(), response.size(), 0,
                   reinterpret_cast<const sockaddr*>(&remoteAddr), remoteAddrLen);
        } else if (type == "set_pid") {
            // 更新 PID 参数后回复确认
            applyPidJson(j);
            std::string response = buildPidJson();
            sendto(g_socketFd, response.data(), response.size(), 0,
                   reinterpret_cast<const sockaddr*>(&remoteAddr), remoteAddrLen);
        }
    }

    close(g_socketFd);
    g_socketFd = -1;
    std::cout << "[WebMonitor] UDP 监听已停止" << std::endl;
}

}  // namespace

// ============================================================================
// 初始化函数：对接到任务系统
// ============================================================================
// 启动 UDP 监听线程并放入 ctx.threads，由 joinThreads() 统一管理生命周期。
// 线程通过检查 ctx.isRunning 响应退出信号，无需额外停止函数。
void initTask_web_monitor(AppContext& ctx, const nlohmann::json& taskConfig)
{
    // enable=false 或缺省配置时跳过初始化
    if (!taskConfig.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: web_monitor" << std::endl;
        return;
    }

    // ---- 解析配置 ----
    g_config.listenPort = taskConfig.value("listen_port", 9011);

    // ---- 从 config.json 加载 PID 初始值 ----
    loadPidParamsFromConfig(ctx.config);

    // ---- 启动 UDP 监听线程 ----
    int port = g_config.listenPort;
    ctx.threads.emplace_back(webMonitorWorker, &ctx, port);

    std::cout << "[WebMonitor] 任务已启动，UDP 监听端口 " << port << std::endl;
}
