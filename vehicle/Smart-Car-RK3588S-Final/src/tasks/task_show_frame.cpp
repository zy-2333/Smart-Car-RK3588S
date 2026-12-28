/**
 * @file task_show_frame.cpp
 * @brief 可视化显示任务
 *
 * 简化后改为单窗口 "Smart Car"，只从 decisionContext.renderedImageQueue 取帧。
 * 原三窗口（Detect Result / UNet Seg Result / Decision Result）已合并，
 * 检测框、分割掩码、中线、决策路径统一叠加在同一帧上，由本线程渲染。
 *
 * 子流程拆分：
 *   - renderUnifiedFrame  —— 统一渲染帧（6 层叠加）
 *   - initVideoWriter     —— 视频保存初始化
 *   - initUdpStream       —— UDP 视频流初始化
 *   - sendUdpFrame        —— UDP 发送一帧 JPEG
 *   - closeUdpStream      —— 关闭 UDP socket
 *   - handleKeyboardInput —— 键盘输入处理
 *
 * 键盘控制：
 *   A/D — 切换左/右侧道路中线
 *   W   — 循环切换 sideline 偏移量档位（仅在 sideline 巡线模式下生效）
 *   S   — 切换显示全部道路 / 仅目标道路（renderAllRoads）
 *   Q   — 退出程序
 */
#include "tasks.hpp"

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <iostream>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

#include <sys/socket.h>
#include <arpa/inet.h>
#include <unistd.h>

#include "app/app_context.hpp"
#include "control/control.hpp"
#include "elements/elements.hpp"
#include "perception/sideline.hpp"
#include "task_shared.hpp"

namespace {

// ============================================================================
// 子流程：统一渲染帧
// ============================================================================
// 从 RenderData 渲染为 640x480 BGR 图像，叠加 6 层信息：
//   1. 道路分割掩码（半透明绿色）
//   2. 全部中线（renderAllRoads 开启时，橙色细线）
//   3. YOLO 检测框（黄色边框 + 类别/置信度标签）
//   4. 原始道路中线（半透明绿色虚线，避障基准参考线）
//   5. 当前跟踪路径（红色实线 = 避障偏移生效，绿色实线 = 纯巡线）
//   6. 文字信息（方向、避障类型、调试文本、检测统计）
// 成功返回 true，frame 为渲染结果；失败返回 false（源图为空或 resize 失败）。
bool renderUnifiedFrame(AppContext* ctx, const RenderData& rd, cv::Mat& frame, double elapsedSeconds)
{
    if (rd.segImage.empty()) return false;

    // 合并 clone + resize：若原图已是目标尺寸则直接 clone，否则 resize 时分配（省一次中间拷贝）
    // 目标尺寸 640x480，与 VideoWriter 和 UDP 流一致
    if (rd.segImage.cols == 640 && rd.segImage.rows == 480) {
        frame = rd.segImage.clone();
    } else {
        cv::resize(rd.segImage, frame, cv::Size(640, 480), 0, 0, cv::INTER_LINEAR);
    }
    if (frame.empty()) return false;

    // ---- 1. 道路分割掩码叠加（半透明绿色） ----
    if (!rd.mask.empty()) {
        // 使用零矩阵替代 clone（省 ~900KB 深拷贝），非 mask 区域 addWeighted 后保持不变
        // mask 区域：frame*1.0 + green*0.3 = frame 叠加绿色半透明层
        cv::Mat overlay = cv::Mat::zeros(frame.size(), frame.type());
        overlay.setTo(cv::Scalar(0, 255, 0), rd.mask);
        cv::addWeighted(frame, 1.0, overlay, 0.2, 0, frame);
    }

    // ---- 2. 全部中线（细蓝线，提供全局路网视图） ----
    if (ctx->unetSegContext.renderAllRoads) {
        for (const auto& cl : rd.allCenterlines) {
            for (size_t i = 0; i + 1 < cl.size(); ++i) {
                cv::line(frame, cl[i], cl[i + 1], cv::Scalar(255, 150, 0), 1, cv::LINE_8);
            }
        }
    }

    // ---- 3. YOLO 检测框（黄色边框 + 类别/置信度标签） ----
    for (const auto& d : rd.detections) {
        cv::rectangle(frame, d.box, cv::Scalar(0, 255, 255), 2);
        const std::string label = d.class_name + " " + cv::format("%.2f", d.score);
        int baseline = 0;
        const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
        const int textX = std::min(d.box.x, 640 - ts.width - 4);
        const int textY = std::max(0, d.box.y - ts.height - baseline - 2);
        cv::rectangle(frame, cv::Rect(textX, textY, ts.width + 4, ts.height + baseline + 2),
            cv::Scalar(0, 255, 255), cv::FILLED);
        cv::putText(frame, label, cv::Point(textX + 2, textY + ts.height + 2),
            cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
    }

    // ---- 4. 原始道路中线（半透明绿色虚线） ----
    if (rd.baseImgPath.size() >= 2) {
        for (size_t i = 0; i + 1 < rd.baseImgPath.size(); ++i) {
            // 虚线效果：每 8 像素画前 4 像素
            if (i % 8 < 4) {
                cv::line(frame, rd.baseImgPath[i], rd.baseImgPath[i + 1],
                         cv::Scalar(0, 180, 0), 1, cv::LINE_8);
            }
        }
    }

    // ---- 5. 巡线/导航路径（亮色实线） ----
    // 避障偏移已在 Phase 1 经 sideline 生效，此处统一用绿色绘制最终路径
    if (rd.outputImgPath.size() >= 2) {
        const cv::Scalar color = cv::Scalar(0, 255, 0);
        const int thickness = 2;
        for (size_t i = 0; i + 1 < rd.outputImgPath.size(); ++i) {
            cv::line(frame, rd.outputImgPath[i], rd.outputImgPath[i + 1], color, thickness, cv::LINE_8);
        }
    }

    // ---- 6. 文字信息叠加 ----

    cv::Mat overlay = cv::Mat::zeros(frame.size(), frame.type());
    cv::rectangle(overlay,
        cv::Rect(0, 0, 640, 168),
        cv::Scalar(255, 255, 255), cv::FILLED);
    cv::addWeighted(frame, 1.0, overlay, 0.3, 0, frame);

    // 速度+方向标签（左上角）
    {
        char buf[128];
        snprintf(buf, sizeof(buf), "[Control] Speed=%.0f, Dir=%d, Offset=%.2f, %sRoad",
            control::getSpeed(),
            ctx->decisionContext.sidelineDir,
            sideline::getOffsetRatio(),
            rd.hasRoad ? "Has" : "No");
        cv::putText(frame, buf,
            cv::Point(10, 22),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1);
    }

    // 视频已流逝时间（右上角，MM:SS 格式）
    {
        int minutes = static_cast<int>(elapsedSeconds) / 60;
        int seconds = static_cast<int>(elapsedSeconds) % 60;
        char buf[16];
        snprintf(buf, sizeof(buf), "%02d:%02d", minutes, seconds);
        cv::putText(frame, buf,
            cv::Point(585, 22),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1);
    }

    // 检测/分割 FPS（由 decisionWorker 打包在 RenderData 中）
    {
        char buf[48];
        snprintf(buf, sizeof(buf), "[FPS] Det: %d,  Seg: %d", rd.detectFps, rd.segFps);
        cv::putText(frame, buf,
            cv::Point(10, 44),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1);
    }

    // 发送指令
    {
        std::string cmd;
        {
            std::lock_guard<std::mutex> cmdLk(ctx->cmdMutex);
            cmd = ctx->cmd;
        }
        cv::putText(frame, "[CMD] " + cmd,
            cv::Point(10, 66),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1);
    }

    // 行人避障调试信息
    cv::putText(frame, "[Human] " + elements::people::debugText(),
        cv::Point(10, 88),
        cv::FONT_HERSHEY_SIMPLEX, 0.5,
        cv::Scalar(0, 0, 0), 1);

    // 车调试信息
    {
        cv::putText(frame, "[Car] " + elements::car::debugText(),
            cv::Point(10, 110),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1);
    }

    // 金币
    cv::putText(frame, "[Coin] " + elements::coin::debugText(),
        cv::Point(10, 132),
        cv::FONT_HERSHEY_SIMPLEX, 0.5,
        cv::Scalar(0, 0, 0), 1);

    // 路牌
    {
        cv::putText(frame, "[Sign] " + elements::sign::debugText(),
            cv::Point(10, 154),
            cv::FONT_HERSHEY_SIMPLEX, 0.5,
            cv::Scalar(0, 0, 0), 1);
    }

    return true;
}

// ============================================================================
// 子流程：视频保存初始化
// ============================================================================
// 打开 FpsControlledWriter，输出 640x480 MP4 文件。
// 文件名自动使用当前时间戳，保存目录由 showFrameConfig.saveDir 指定。
// 内部基于挂钟时间控制写入帧率，多余丢弃、不足补帧，确保视频时间与实际一致。
// 成功返回 true，writer 可直接使用；失败返回 false 并输出警告。
bool initVideoWriter(const ShowFrameConfig& config, FpsControlledWriter& writer)
{
    const std::string saveDir = config.saveDir + "/";
    const std::string saveFileName = saveDir + getCurrentDateTime() + "-rendered.mp4";
    std::filesystem::create_directories(saveDir);
    if (!writer.open(saveFileName, config.saveFps, cv::Size(640, 480))) {
        std::cerr << "[WARN] 打开视频存储路径失败: " << saveFileName << std::endl;
        return false;
    }
    return true;
}

// ============================================================================
// 子流程：UDP 视频流（分片协议）
// ============================================================================
// UDP 视频流状态，独立于 comm_bridge，使用单独的 socket 发送 JPEG 压缩帧。
// 用途：用户在自己电脑上运行 Python 接收脚本（tools/monitor 或 tools/video_receiver.py）。
//
// 分片协议（与 tools/monitor/udp_receiver.py 保持一致）：
//   12 字节头部（小端序）+ chunk 数据
//   头部布局：frame_id:u32 + chunk_idx:u16 + total_chunks:u16 + total_size:u32
//
// JPEG quality=50 时帧大小约 20-50KB，通常 total_chunks=1（单包发送）。

constexpr int FRAGMENT_HEADER_SIZE = 12;                       // 分片头部字节数
constexpr int CHUNK_DATA_SIZE = 65535 - FRAGMENT_HEADER_SIZE;  // 每片数据容量 65523

struct UdpStreamState {
    bool enabled = false;
    int socketFd = -1;
    sockaddr_in targetAddr{};
    uint32_t frameId = 0;  // 帧序号，每发送一帧自增，用于接收端重组
};

// UDP 视频流初始化：创建 socket 并解析目标地址。
// 成功返回 true，state.enabled 置 true；失败返回 false 并输出警告。
bool initUdpStream(const ShowFrameConfig& config, UdpStreamState& state)
{
    state = {};
    if (!config.enableStream || config.streamTargetIp.empty() || config.streamTargetPort <= 0) {
        return false;
    }

    state.socketFd = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (state.socketFd < 0) {
        std::cerr << "[WARN] UDP 视频流: 创建 socket 失败" << std::endl;
        return false;
    }

    state.targetAddr.sin_family = AF_INET;
    state.targetAddr.sin_port = htons(static_cast<uint16_t>(config.streamTargetPort));
    if (inet_pton(AF_INET, config.streamTargetIp.c_str(), &state.targetAddr.sin_addr) != 1) {
        std::cerr << "[WARN] UDP 视频流: 目标 IP 格式无效: " << config.streamTargetIp << std::endl;
        close(state.socketFd);
        state.socketFd = -1;
        return false;
    }

    state.enabled = true;
    return true;
}

// 打包 12 字节分片头部（小端序）。
// 布局：frame_id:u32 + chunk_idx:u16 + total_chunks:u16 + total_size:u32
inline void packFragmentHeader(uint8_t* buf, uint32_t frameId, uint16_t chunkIdx,
                                uint16_t totalChunks, uint32_t totalSize)
{
    buf[0]  = static_cast<uint8_t>(frameId);
    buf[1]  = static_cast<uint8_t>(frameId >> 8);
    buf[2]  = static_cast<uint8_t>(frameId >> 16);
    buf[3]  = static_cast<uint8_t>(frameId >> 24);
    buf[4]  = static_cast<uint8_t>(chunkIdx);
    buf[5]  = static_cast<uint8_t>(chunkIdx >> 8);
    buf[6]  = static_cast<uint8_t>(totalChunks);
    buf[7]  = static_cast<uint8_t>(totalChunks >> 8);
    buf[8]  = static_cast<uint8_t>(totalSize);
    buf[9]  = static_cast<uint8_t>(totalSize >> 8);
    buf[10] = static_cast<uint8_t>(totalSize >> 16);
    buf[11] = static_cast<uint8_t>(totalSize >> 24);
}

// UDP 发送一帧 JPEG 编码图像（分片协议）。
// 编码后按 CHUNK_DATA_SIZE 切分，每片加 12 字节头部后 sendto 发送。
// quality=50 时帧大小约 20-50KB，通常 total_chunks==1（单包发送）。
void sendUdpFrame(UdpStreamState& state, const cv::Mat& frame, int jpegQuality)
{
    if (!state.enabled || frame.empty()) return;

    std::vector<uchar> jpegBuf;
    std::vector<int> encodeParams = {cv::IMWRITE_JPEG_QUALITY, jpegQuality};
    if (!cv::imencode(".jpg", frame, jpegBuf, encodeParams)) return;

    const uint32_t totalSize = static_cast<uint32_t>(jpegBuf.size());
    const uint16_t totalChunks = static_cast<uint16_t>(
        (totalSize + CHUNK_DATA_SIZE - 1) / CHUNK_DATA_SIZE);

    // 发送缓冲区：12 字节头部 + 最大 chunk 数据，循环复用
    std::vector<uint8_t> packet(FRAGMENT_HEADER_SIZE + CHUNK_DATA_SIZE);

    for (uint16_t chunkIdx = 0; chunkIdx < totalChunks; ++chunkIdx) {
        const uint32_t offset = static_cast<uint32_t>(chunkIdx) * CHUNK_DATA_SIZE;
        const uint32_t chunkSize = std::min<uint32_t>(totalSize - offset, CHUNK_DATA_SIZE);

        // 打包 12 字节头部
        packFragmentHeader(packet.data(), state.frameId, chunkIdx, totalChunks, totalSize);

        // 拷贝 chunk 数据到头部之后
        std::memcpy(packet.data() + FRAGMENT_HEADER_SIZE, jpegBuf.data() + offset, chunkSize);

        sendto(
            state.socketFd,
            reinterpret_cast<const char*>(packet.data()),
            static_cast<int>(FRAGMENT_HEADER_SIZE + chunkSize),
            0,
            reinterpret_cast<const sockaddr*>(&state.targetAddr),
            sizeof(state.targetAddr));
    }

    ++state.frameId;
}

// 关闭 UDP socket。
void closeUdpStream(UdpStreamState& state)
{
    if (state.socketFd >= 0) {
        close(state.socketFd);
        state.socketFd = -1;
    }
    state.enabled = false;
}

// ============================================================================
// 子流程：键盘输入处理
// ============================================================================
// A/D 切换左右路，W 切换 sideline 偏移档位，S 切换全部/目标道路，Q 退出。
void handleKeyboardInput(AppContext* ctx, int key)
{
    if (key == 'A' || key == 'a') {
        sideline::setOffsetRatio(0.1f);
    } else if (key == 'D' || key == 'd') {
        sideline::setOffsetRatio(0.9f);
    } else if (key == 'W' || key == 'w') {
        sideline::setOffsetRatio(0.5f);
    } else if (key == 'S' || key == 's') {
        ctx->unetSegContext.renderAllRoads = !ctx->unetSegContext.renderAllRoads;
    } else if (key == 'Q' || key == 'q') {
        ctx->isRunning.store(false, std::memory_order_release);
    }
}

// ============================================================================
// 可视化工作线程
// ============================================================================
// 主循环：从 renderedImageQueue 取 RenderData → 渲染 → 显示/保存/UDP 发送。
// wait_dequeue_timed 阻塞等待，有数据时立即唤醒，无数据时挂起到超时。
void showWorker(AppContext* ctx)
{
    std::cout << "[INFO] showWorker 启动" << std::endl;

    // ---- 视频保存初始化 ----
    FpsControlledWriter writer;
    const bool videoSaveEnabled =
        ctx->showFrameConfig.enableSave && initVideoWriter(ctx->showFrameConfig, writer);

    // ---- UDP 视频流初始化 ----
    UdpStreamState udpState;
    const bool udpEnabled = initUdpStream(ctx->showFrameConfig, udpState);
    if (udpEnabled) {
        std::cout << "[INFO] UDP 视频流已启用 → "
                  << ctx->showFrameConfig.streamTargetIp
                  << ":" << ctx->showFrameConfig.streamTargetPort
                  << " (JPEG quality=" << ctx->showFrameConfig.streamJpegQuality << ")"
                  << std::endl;
    }

    // ---- 窗口显示（仅在 enableWindow 时启用 imshow + 键盘输入） ----
    const bool windowEnabled = ctx->showFrameConfig.enableWindow;

    // ---- 主循环：取帧 → 渲染 → 保存/显示/UDP 发送 ----
    // 渲染始终执行（save 和 stream 都需要渲染后的帧）
    RenderData rd;
    cv::Mat frame;
    bool firstFrame = true;                                    // 首帧标记，记录视频起始时间
    std::chrono::steady_clock::time_point videoStartTime;     // 视频起始时刻
    while (ctx->isRunning.load(std::memory_order_acquire)) {
        if (!ctx->decisionContext.renderedImageQueue.wait_dequeue_timed(rd, 20000))
            continue;

        // 计算从首帧到当前的已流逝秒数
        auto now = std::chrono::steady_clock::now();
        if (firstFrame) {
            firstFrame = false;
            videoStartTime = now;
        }
        double elapsedSeconds = std::chrono::duration<double>(now - videoStartTime).count();

        if (renderUnifiedFrame(ctx, rd, frame, elapsedSeconds)) {
            if (videoSaveEnabled) {
                writer.write(frame);
            }
            if (windowEnabled) {
                cv::imshow("Smart Car", frame);
            }
            if (udpEnabled) {
                sendUdpFrame(udpState, frame, ctx->showFrameConfig.streamJpegQuality);
            }
        }

        // 仅有窗口时才驱动 OpenCV GUI 事件循环和键盘输入
        if (windowEnabled) {
            int key = cv::waitKey(1);
            if (key >= 0) {
                handleKeyboardInput(ctx, key);
            }
        }
    }

    // ---- 清理资源 ----
    if (windowEnabled) {
        cv::destroyAllWindows();
    }
    if (videoSaveEnabled) {
        writer.release();
    }
    closeUdpStream(udpState);
}

}  // namespace

void initTask_show_frame(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: show_frame" << std::endl;
        return;
    }

    auto& showFrameConfig = ctx.showFrameConfig;
    showFrameConfig.enableTask = task.value("enable", false);

    // 读取窗口显示配置
    const auto windowJson = task.value("window", nlohmann::json::object());
    showFrameConfig.enableWindow = windowJson.value("enable", false);

    // 读取视频保存配置
    const auto saveJson = task.value("save", nlohmann::json::object());
    showFrameConfig.enableSave = saveJson.value("enable", false);
    showFrameConfig.saveDir = saveJson.value("save_dir", "");
    showFrameConfig.saveFps = saveJson.value("save_fps", showFrameConfig.saveFps);

    // 读取 UDP 视频流配置
    const auto streamJson = task.value("stream", nlohmann::json::object());
    showFrameConfig.enableStream = streamJson.value("enable", false);
    showFrameConfig.streamTargetIp = streamJson.value("target_ip", "");
    showFrameConfig.streamTargetPort = streamJson.value("target_port", 5005);
    showFrameConfig.streamJpegQuality = streamJson.value("jpeg_quality", 50);

    ctx.threads.emplace_back(showWorker, &ctx);
}
