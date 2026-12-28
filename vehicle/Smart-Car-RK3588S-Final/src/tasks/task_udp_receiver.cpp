/**
 * @brief UDP 接收任务（Linux）
 * @details 实时监听指定 IP 和端口的 UDP 数据包，解析 JSON 格式的机器人姿态数据并存储，
 *          同时打印接收内容到控制台。独立线程运行。
 *
 *          JSON 格式：
 *          { "type": "robot_position", "pos": [x, y, z], "euler": [roll, pitch, yaw] }
 */

#include "tasks.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <netinet/in.h>
#include <string>
#include <sys/socket.h>
#include <sys/time.h>
#include <thread>
#include <unistd.h>
#include <vector>
#include <thread>
#include <chrono>

#include "nlohmann/json.hpp"

#include "app/app_context.hpp"

namespace {

// ============================================================
// UDP 接收工作线程
// ============================================================
void udpReceiverWorker(AppContext* ctx,
                       const std::string& ip,
                       int port,
                       int bufferSize,
                       int recvTimeoutMs)
{
    // ---- 解析目标地址 ----
    sockaddr_in localAddr{};
    localAddr.sin_family = AF_INET;
    localAddr.sin_port = htons(static_cast<std::uint16_t>(port));

    if (inet_pton(AF_INET, ip.c_str(), &localAddr.sin_addr) != 1) {
        std::cerr << "[ERROR] udp_receiver: 无效 IP 地址: " << ip << std::endl;
        return;
    }

    // ---- 创建 UDP socket ----
    int sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (sock < 0) {
        std::cerr << "[ERROR] udp_receiver: 创建 socket 失败" << std::endl;
        return;
    }

    // ---- 设置地址复用 ----
    int reuseAddr = 1;
    setsockopt(sock, SOL_SOCKET, SO_REUSEADDR, &reuseAddr, sizeof(reuseAddr));

    // ---- 设置接收超时（用于定期检查 isRunning） ----
    timeval tv{};
    tv.tv_sec = recvTimeoutMs / 1000;
    tv.tv_usec = (recvTimeoutMs % 1000) * 1000;
    if (setsockopt(sock, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) != 0) {
        std::cerr << "[WARN] udp_receiver: 设置接收超时失败" << std::endl;
    }

    // ---- 绑定地址 ----
    if (bind(sock, reinterpret_cast<const sockaddr*>(&localAddr), sizeof(localAddr)) != 0) {
        std::cerr << "[ERROR] udp_receiver: bind 失败 " << ip << ":" << port << std::endl;
        close(sock);
        return;
    }

    std::cout << "[INFO] udp_receiver: 开始监听 " << ip << ":" << port << std::endl;

    // ---- 接收循环 ----
    std::vector<char> buffer(static_cast<std::size_t>(bufferSize));

    bool firstPacket = true;

    while (ctx->isRunning.load(std::memory_order_acquire))
    {
        sockaddr_in remoteAddr{};
        socklen_t remoteAddrLen = sizeof(remoteAddr);
        int recvLen = static_cast<int>(recvfrom(
            sock, buffer.data(), bufferSize, 0,
            reinterpret_cast<sockaddr*>(&remoteAddr), &remoteAddrLen));

        if (recvLen > 0)
        {
            char remoteIpBuf[INET_ADDRSTRLEN];
            inet_ntop(AF_INET, &remoteAddr.sin_addr, remoteIpBuf, sizeof(remoteIpBuf));
            int remotePort = ntohs(remoteAddr.sin_port);

            std::string payload(buffer.data(), buffer.data() + recvLen);
            // std::cout << "[UDP] " << remoteIpBuf << ":" << remotePort
            //           << " -> " << recvLen << " bytes: " << payload << std::endl;

            ctx->sendQueue.enqueue("-odom.get");
            
            if (firstPacket) {

                // ---- 尝试解析 JSON 机器人姿态 ----
                try
                {
                    nlohmann::json j = nlohmann::json::parse(payload);
                    if (j.value("type", "") == "robot_position")
                    {
                        auto& pos = j["pos"];
                        auto& euler = j["euler"];
                        double posX = pos.at(0).get<double>();
                        double posY = pos.at(1).get<double>();
                        double posZ = pos.at(2).get<double>();
                        double eulerX = euler.at(0).get<double>();
                        double eulerY = euler.at(1).get<double>();
                        double eulerZ = euler.at(2).get<double>();

                        ctx->sendQueue.enqueue("-odom.set " +
                            std::to_string(posX * 1000) + " " +
                            std::to_string(posZ * 1000) + " " +
                            std::to_string(eulerY / 180.0 * 3.14159265358979323846));
                        firstPacket = false;
                    }
                }
                catch (const nlohmann::json::exception& e)
                {
                    std::cerr << "[WARN] udp_receiver: JSON 解析失败: " << e.what() << std::endl;
                }
            }
        }
        else if (recvLen == 0)
        {
            continue;
        }
        else
        {
            if (errno == EAGAIN || errno == EWOULDBLOCK) {
                continue;
            }
            std::cerr << "[WARN] udp_receiver: recvfrom 失败，停止监听" << std::endl;
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }

    close(sock);
    std::cout << "[INFO] udp_receiver: 监听已停止" << std::endl;
}

}  // namespace

// ============================================================
// 任务初始化入口
// ============================================================
void initTask_udp_receiver(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: udp_receiver" << std::endl;
        return;
    }

    std::string ip = task.value("ip", std::string("0.0.0.0"));
    int port = task.value("port", 12345);
    int bufferSize = task.value("buffer_size", 2048);
    int recvTimeoutMs = task.value("recv_timeout_ms", 100);

    ctx.threads.emplace_back(udpReceiverWorker, &ctx, ip, port, bufferSize, recvTimeoutMs);
}
