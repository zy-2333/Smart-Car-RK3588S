#include "task_shared.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>

#include "app/app_context.hpp"
#include "control/control.hpp"
#include "io/command_utils.hpp"
#include "io/comm_bridge.hpp"
#include "elements/elements.hpp"

#ifdef __linux__
#include <pthread.h>
#include <unistd.h>
#include <fstream>
#include <vector>
#endif

long long getTimestamp()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch())
        .count();
}

FpsCounter::FpsCounter(int deltaMs)
{
    this->deltaMs = deltaMs;
}
void FpsCounter::update()
{
    long long currTimestamp = getTimestamp();
    timestampPool.push(currTimestamp);
    while (currTimestamp - timestampPool.front() > deltaMs)
    {
        timestampPool.pop();
    }
}
int FpsCounter::get() const
{
    return timestampPool.size();
}

// ============================================================
// FpsControlledWriter 实现
// ============================================================
bool FpsControlledWriter::open(const std::string& filename, int fps, cv::Size size)
{
    saveFps = fps;
    writtenCount = 0;
    started = false;
    return writer.open(
        filename,
        cv::VideoWriter::fourcc('m', 'p', '4', 'v'),
        fps,
        size,
        true
    );
}

void FpsControlledWriter::write(const cv::Mat& frame)
{
    if (!started) {
        startTime = std::chrono::steady_clock::now();
        started = true;
    }

    auto now = std::chrono::steady_clock::now();
    double elapsedSec = std::chrono::duration<double>(now - startTime).count();
    int64_t targetCount = static_cast<int64_t>(elapsedSec * saveFps) + 1;

    // 帧不足：重复写入补帧；帧过剩：跳过（不写入）
    while (writtenCount < targetCount) {
        writer << frame;
        ++writtenCount;
    }
}

void FpsControlledWriter::release()
{
    writer.release();
    started = false;
    writtenCount = 0;
}

bool FpsControlledWriter::isOpened() const
{
    return writer.isOpened();
}

std::string getCurrentDateTime() {
    auto now = std::chrono::system_clock::now();
    std::time_t time = std::chrono::system_clock::to_time_t(now);

    char buf[64];
    std::strftime(buf, sizeof(buf), "%Y-%m-%d_%H-%M-%S", std::localtime(&time));

    return std::string(buf);
}
uint64_t frameId = 0;
void dispatchFrameToPipelines(AppContext* ctx, cv::Mat frame)
{
    // frame 按值传递，调用方 std::move 后零拷贝转移所有权。
    // 零拷贝分发：make_shared 一次分配，两个池共享同一图像数据（引用计数 +1），
    // 各池 worker 只读输入（letterbox/resize 输出到自身预分配缓冲）。

    // 检测池：仅 PP-YOLOE+（YOLOv8 任务已移除）
    const bool ppyoloeEnabled = ctx->ppyoloeDetectContext.ppyoloeDetectPool.isInitialized();
    const bool segEnabled = ctx->unetSegContext.unetSegPool.isInitialized();

    // 首帧打印分发状态
    {
        static bool dispatchLogged = false;
        if (!dispatchLogged) {
            dispatchLogged = true;
            std::cout << "[dispatch] 帧分发状态: PPYoloE=" << (ppyoloeEnabled ? "ON" : "OFF")
                      << " UNet=" << (segEnabled ? "ON" : "OFF") << std::endl;
        }
    }

    if (!ppyoloeEnabled && !segEnabled) return;

    ++frameId;

    // 同一 shared_ptr 分发给两个池：共享同一图像数据，消除每帧 900KB clone
    auto framePtr = std::make_shared<cv::Mat>(std::move(frame));
    if (ppyoloeEnabled) {
        ctx->ppyoloeDetectContext.ppyoloeDetectPool.put(frameId, framePtr);
    }
    if (segEnabled) {
        ctx->unetSegContext.unetSegPool.put(frameId, framePtr);
    }
}

std::vector<cv::Point2f> parsePerspectivePoints(
    const nlohmann::json& pointsJson,
    const std::vector<cv::Point2f>& fallback
)
{
    if (!pointsJson.is_array() || pointsJson.size() != 4) {
        return fallback;
    }

    std::vector<cv::Point2f> points;
    points.reserve(4);
    for (const auto& point : pointsJson)
    {
        if (!point.is_array() || point.size() != 2 || !point[0].is_number() || !point[1].is_number()) {
            return fallback;
        }
        points.emplace_back(point[0].get<float>(), point[1].get<float>());
    }

    return points;
}

FpsCounter controlFps;

std::deque<bool> recentRightDecisions;
int rightBalance = 0;

bool isRight()
{
    return rightBalance > 0;
}

void computeOutputAndSend(
    AppContext* ctx, 
    const cv::Size imageSize, 
    const std::vector<cv::Point2f>& imagePath, 
    float errorNearXThreshold,
    float speedFactor,
    float rotateKGain,
    double tsMs
)
{
    const double speed = control::getSpeed();
    double angle = 0.0;
    bool hasOutput = false;
    float errorNearX = 0.0f;

    if (speed >= -1.0 && !imagePath.empty()) {
        hasOutput = control::computeControlOutputByPath(imagePath, imageSize, speed, angle, errorNearX);
        const cv::Point2f& firstPoint = imagePath[imagePath.size() / 2];  // 取中间点作为参考，避免首尾噪点影响
        const cv::Point2f& lastPoint = imagePath.back();
        if (std::abs(firstPoint.x - lastPoint.x) > 1.0f) {
            const bool latestRight = (lastPoint.x > firstPoint.x) ? (lastPoint.y < firstPoint.y) : (lastPoint.y > firstPoint.y);
            latestRight ? ++rightBalance : --rightBalance;
            recentRightDecisions.push_back(latestRight);
            if (recentRightDecisions.size() > 10) {
                recentRightDecisions.front() ? --rightBalance : ++rightBalance;
                recentRightDecisions.pop_front();
            }
        }
    } else if (speed < 0.0) {
        hasOutput = true;
        angle = 0.0;
    }

    static bool lastRotateGainEnabled = false;
    static double rotateGainEndTs = 0;

    const bool rotateGainEnabled = rotateKGain != 0.0f 
        && (std::abs(errorNearX) > errorNearXThreshold 
            && !elements::car::noRoadInAvoidingCar() 
            && elements::people::canRotateKGain());
    float appliedSpeedFactor = 1.0f;
    if (rotateGainEnabled) {
        rotateGainEndTs = 0;  // 旋转增益持续中，重置结束时间戳
        appliedSpeedFactor = speedFactor;  // 旋转增益生效时降低速度
    } else if (lastRotateGainEnabled) {
        rotateGainEndTs = tsMs; // 旋转增益刚开始，记录结束时间戳
    }
    lastRotateGainEnabled = rotateGainEnabled;
    if (rotateGainEndTs > 0 && tsMs - rotateGainEndTs < 500.0) {
        // 逐渐恢复
        appliedSpeedFactor = speedFactor + (1.0f - speedFactor) * (tsMs - rotateGainEndTs) / 500.0f;
    }
    const double activeSpeed = speed * appliedSpeedFactor;

    if (hasOutput && isCommBridgeOpen()) {
        // 根据当前速度匹配的 rotateK 决定 autoRotate：rotateK==0 → 下位机自行旋转，非零 → 传入配置值
        const float currentRotateK = static_cast<float>(control::getRotateK());
        const bool autoRotate = (currentRotateK == 0.0f) && (!rotateGainEnabled);
        ctx->sendQueue.enqueue(makeAngleSpeedCommand(angle, activeSpeed,
            autoRotate,
            autoRotate ? 1.0f : currentRotateK + (rotateGainEnabled ? rotateKGain : 0.0f)));
    }
}

// ============================================================
// 设置当前线程的 CPU 亲和性与 nice 优先级（仅 Linux 生效）
//
// 【CPU 亲和性（绑核）】
// RK3588S 是 big.LITTLE 架构：4×A76(大核,CPU4-7) + 4×A55(小核,CPU0-3)。
// 默认情况下线程可能被调度到小核，导致关键路径（帧读取）延迟增大。
// 通过 pthread_setaffinity_np 将当前线程固定到大核集合，确保不跑小核。
//
// 【大核检测策略】
// 1. 读取 /sys/devices/system/cpu/cpuN/cpu_capacity：A76≈1024, A55≈402
// 2. 若无法读取（非 Linux / 权限不足），回退到硬编码 RK3588S 布局（CPU 4-7）
//
// 【nice 优先级】
// nice 值范围 [-20, 19]，负值 = 更高优先级（内核 CFS 调度器分配更多时间片）。
// 默认 -10，适度提高，不会抢占 RT 任务。
// nice() 在 NPTL 线程模型下是 per-thread 的，不影响其他线程。
// ============================================================
void setThreadPriority(int niceIncrement, bool pinToBigCore)
{
#ifdef __linux__
    // ---------- 1. CPU 亲和性：绑定到大核 ----------
    if (pinToBigCore) {
        cpu_set_t cpuset;
        CPU_ZERO(&cpuset);

        // 通过 cpu_capacity 自动检测大核（A76 capacity ≈ 1024, A55 ≈ 402）
        std::vector<int> bigCores;
        for (int i = 0; i < 8; ++i) {
            std::string path = "/sys/devices/system/cpu/cpu"
                             + std::to_string(i) + "/cpu_capacity";
            std::ifstream f(path);
            if (f.is_open()) {
                int capacity = 0;
                f >> capacity;
                // capacity > 500 作为大核判定阈值（A76 ≈ 1024，A55 ≈ 402）
                if (capacity > 500) {
                    bigCores.push_back(i);
                }
            }
        }

        if (!bigCores.empty()) {
            // 自动检测成功：绑定到所有检测到的大核
            for (int core : bigCores) {
                CPU_SET(core, &cpuset);
            }
        } else {
            // 回退：RK3588S 典型布局 CPU 4-7 = A76
            for (int i = 4; i < 8; ++i) {
                CPU_SET(i, &cpuset);
            }
        }

        pthread_setaffinity_np(pthread_self(), sizeof(cpuset), &cpuset);
    }

    // ---------- 2. nice 值：降低 nice = 提高 CFS 调度优先级 ----------
    if (niceIncrement != 0) {
        [[maybe_unused]] int ret = nice(niceIncrement);  // 可能因权限不足失败，静默忽略
    }
#else
    // Windows / 其他平台：无操作，避免编译错误
    (void)niceIncrement;
    (void)pinToBigCore;
#endif
}
