#include "control.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <vector>
#include <iostream>

#include <opencv2/core.hpp>

#include "utils/first_order_lpf.hpp"
#include "perception/sideline.hpp"

namespace control {

// ============================================================
// 内部状态（不暴露给外部）
// ============================================================

// 当前转向模式
static SteeringMode currentSteeringMode = SteeringMode::None;

// 当前基础速度（由 setSpeed 设置）
static double currentSpeed = 0.0;

// 当前近/远处采样高度比例（图像空间原始值，由 initFromConfig/updatePdParams 写入）
// computeControlOutputByPath 使用时乘以 imageSize.height 得到图像 Y 坐标
static double currentNearRate = 0.7;
static double currentFarRate = 0.4;

// 远处误差加权权重（由 updatePdParams 更新）
static double currentFarWeight = 0.3;

// PD 控制器内部状态
typedef struct
{
    double kp = 0.0;
    double kp2 = 0.0;   // 非线性项系数：kp2*err*|err|
    double kd = 0.0;
    double error = 0.0;
    double lastError = 0.0;
    double derivative = 0.0;
    bool hasLastTime = false;
    std::chrono::steady_clock::time_point lastTime;

    // 误差一阶低通滤波（默认 alpha=1.0 无滤波）
    FirstOrderLpf<double> errorFilter;
} SteeringPD;

SteeringPD steeringPD;

// 速度-PD 参数表
// 按 speed 升序存储，由 initFromConfig 填充
static std::vector<SpeedPD> speedPDTable;

// 记录当前激活的 speed_pd 条目索引，-1 表示使用默认 PD
static int activeSpeedPDIndex = -1;

// 当前生效的曲率补偿系数，由 updatePdParams 根据 speed_pd 匹配结果更新
static double g_curveCoeff = 0.0;

// ============================================================
// 平滑调速状态（setSpeed(double, int smoothMs) 触发）
// ============================================================
// 在 smoothMs 毫秒内从起始速度线性过渡到目标速度。
// getSpeed() 每帧自动推进插值；新的 setSpeed() 调用会覆盖当前过渡。
static bool s_speedSmoothActive = false;         // 平滑调速是否活跃
static double s_speedSmoothStartSpeed = 0.0;     // 平滑起始速度（调用时刻的 currentSpeed）
static double s_speedSmoothTargetSpeed = 0.0;    // 目标速度
static std::chrono::steady_clock::time_point s_speedSmoothStartTime;   // 起始时间点
static int s_speedSmoothDurationMs = 0;          // 过渡时长（毫秒）

// ============================================================
// 匿名命名空间：内部辅助函数
// ============================================================

namespace {

// 速度-PD 匹配（由 setSpeed 调用）
void updatePdParams(double speed)
{
    if (speedPDTable.empty()) {
        // 未配置 speed_pd，保持默认 PD 参数不变
        return;
    }

    // 速度未变化时跳过二分查找（setSpeed 每帧调用，但速度通常连续多帧不变）
    static double s_lastSpeed = std::numeric_limits<double>::quiet_NaN();
    if (speed == s_lastSpeed) return;
    s_lastSpeed = speed;

    // 最近匹配：找 |speed_threshold - speed| 最小的条目
    // 等距时选较低速度的参数（更保守，lower_bound 偏左）
    auto it = std::lower_bound(speedPDTable.begin(), speedPDTable.end(), speed,
                               [](const SpeedPD& entry, double val) {
                                   return entry.speed < val;
                               });

    int bestIndex = -1;
    if (it == speedPDTable.end()) {
        // 所有阈值都比当前速度小，取最大速度的条目
        bestIndex = static_cast<int>(speedPDTable.size()) - 1;
    } else if (it == speedPDTable.begin()) {
        // 所有阈值都比当前速度大，取最小速度的条目
        bestIndex = 0;
    } else {
        // 在 it-1 和 it 之间比较距离，选更近的
        auto prev = it - 1;
        double distLow = speed - prev->speed;
        double distHigh = it->speed - speed;
        // 等距时选较低速度（更保守）
        bestIndex = (distLow <= distHigh)
                        ? static_cast<int>(prev - speedPDTable.begin())
                        : static_cast<int>(it - speedPDTable.begin());
    }

    // 仅在条目切换时更新参数，避免每帧重置内部状态
    if (bestIndex != activeSpeedPDIndex) {
        activeSpeedPDIndex = bestIndex;
        const auto& entry = speedPDTable[bestIndex];
        // 只更新 kp/kp2/kd/nearRate/farRate/farWeight/curveCoeff，保留 lastError/derivative 等内部状态，避免微分跳变
        steeringPD.kp = entry.kp;
        steeringPD.kp2 = entry.kp2;
        steeringPD.kd = entry.kd;
        currentNearRate = entry.nearRate;
        currentFarRate = entry.farRate;
        currentFarWeight = std::clamp(entry.farWeight, 0.0, 1.0);
        g_curveCoeff = entry.curveCoeff;
        sideline::setCurveCoeff(static_cast<float>(g_curveCoeff));
    }
}

}  // namespace

// ============================================================
// 初始化：从 config.json "control" 段一次性解析全部参数
// ============================================================

void initFromConfig(const nlohmann::json& controlConfig)
{
    const std::string mode = controlConfig.value("mode", "");
    if (mode != "pd") {
        currentSteeringMode = SteeringMode::None;
        std::cout << "[INFO] Steering mode: NONE" << std::endl;
        return;
    }

    currentSteeringMode = SteeringMode::PD;
    const auto pd = controlConfig.value("pd", nlohmann::json::object());

    // ---- PD 状态（增益 + 采样率占位，由 setSpeed → speed_pd 匹配覆盖） ----
    steeringPD.kp = 0.0;
    steeringPD.kp2 = 0.0;
    steeringPD.kd = 0.0;
    steeringPD.error = 0.0;
    steeringPD.lastError = 0.0;
    steeringPD.derivative = 0.0;
    steeringPD.hasLastTime = false;
    steeringPD.lastTime = {};
    steeringPD.errorFilter.setAlpha(std::clamp(pd.value("error_filter_alpha", 1.0), 0.0, 1.0));
    steeringPD.errorFilter.reset();
    currentNearRate = 0.7;
    currentFarRate = 0.4;
    currentFarWeight = 0.3;

    std::cout << "[INFO] Steering mode: PD"
              << ", error_filter_alpha=" << steeringPD.errorFilter.getAlpha() << std::endl;

    // ---- Speed-PD 参数表 ----
    if (!controlConfig.contains("speed_pd")) return;
    const auto arr = controlConfig.value("speed_pd", nlohmann::json::array());
    std::vector<SpeedPD> entries;
    for (const auto& item : arr) {
        SpeedPD e;
        e.speed = item.value("speed", 0.0);
        e.kp = item.value("kp", 0.0);
        e.kp2 = item.value("kp2", 0.0);
        e.kd = item.value("kd", 0.0);
        e.nearRate = item.value("near_rate", 0.7);
        e.farRate = item.value("far_rate", 0.4);
        e.farWeight = item.value("far_weight", 0.0);
        e.curveCoeff = item.value("curve_coeff", 0.0);
        e.rotateK = item.value("rotate_k", 0.0);
        entries.push_back(e);
    }
    speedPDTable = std::move(entries);
    std::sort(speedPDTable.begin(), speedPDTable.end(),
              [](const SpeedPD& a, const SpeedPD& b) { return a.speed < b.speed; });
    activeSpeedPDIndex = -1;
    std::cout << "[INFO] Loaded " << speedPDTable.size() << " speed_pd entries" << std::endl;
}

// ============================================================
// PD 计算
// ============================================================

double computeSteeringPD(double error)
{
    const auto now = std::chrono::steady_clock::now();

    // 对误差输入做一阶低通滤波，抑制高频噪声
    double filteredError = steeringPD.errorFilter.filter(std::atan(error));

    steeringPD.error = filteredError;
    if (!steeringPD.hasLastTime)
    {
        steeringPD.derivative = 0.0;
        steeringPD.hasLastTime = true;
    }
    else
    {
        double dt = std::chrono::duration<double>(now - steeringPD.lastTime).count();
        dt = std::clamp(dt, 0.001, 0.1);
        steeringPD.derivative = (steeringPD.error - steeringPD.lastError) / dt;
    }
    steeringPD.lastError = steeringPD.error;
    steeringPD.lastTime = now;

    // 非线性 PD 公式：output = kp*err + kp2*err*|err| + kd*delta_err
    // kp2 项使大误差时响应更强，小误差时退化为线性 PD，兼顾快速响应与稳态精度
    double output = steeringPD.kp * steeringPD.error
                  + steeringPD.kp2 * steeringPD.error * std::abs(steeringPD.error)
                  + steeringPD.kd * steeringPD.derivative;

    // 钳位到 ±0.535 rad（约 ±30.6°）
    if (output >= 0.535) output = 0.535;
    else if (output <= -0.535) output = -0.535;

    return output;
}

// ============================================================
// 状态查询
// ============================================================

SteeringMode getSteeringMode()
{
    return currentSteeringMode;
}

double getNearRate()
{
    return currentNearRate;
}

double getFarRate()
{
    return currentFarRate;
}

double getRotateK()
{
    if (activeSpeedPDIndex >= 0 && activeSpeedPDIndex < static_cast<int>(speedPDTable.size())) {
        return speedPDTable[activeSpeedPDIndex].rotateK;
    }
    return 0.0;
}

// ============================================================
// 速度管理
// ============================================================

void setSpeed(double speed)
{
    // 外部主动设置速度 → 立即打断平滑调速
    if (s_speedSmoothActive) {
        s_speedSmoothActive = false;
    }
    currentSpeed = speed;
    updatePdParams(speed);
}

void setSpeed(double speed, int smoothMs)
{
    // 非正时长 → 退化瞬时设置
    if (smoothMs <= 0) {
        setSpeed(speed);
        return;
    }
    // 启动平滑过渡：从当前速度开始线性变化到目标速度
    s_speedSmoothActive = true;
    s_speedSmoothStartSpeed = currentSpeed;
    s_speedSmoothTargetSpeed = speed;
    s_speedSmoothStartTime = std::chrono::steady_clock::now();
    s_speedSmoothDurationMs = smoothMs;
}

double getSpeed()
{
    // 平滑调速活跃 → 每帧推进线性插值
    if (s_speedSmoothActive) {
        if (s_speedSmoothDurationMs <= 0 || s_speedSmoothTargetSpeed <= 0.0) {
            // 无效参数 → 直接完成
            s_speedSmoothActive = false;
            return currentSpeed;
        }

        const auto now = std::chrono::steady_clock::now();
        const double elapsedMs = std::chrono::duration<double, std::milli>(
            now - s_speedSmoothStartTime).count();

        if (elapsedMs >= static_cast<double>(s_speedSmoothDurationMs)) {
            // 过渡完成 → 快照到目标速度
            currentSpeed = s_speedSmoothTargetSpeed;
            updatePdParams(currentSpeed);
            s_speedSmoothActive = false;
        } else {
            // 线性插值：currentSpeed = start + t * (target - start)
            const double t = elapsedMs / static_cast<double>(s_speedSmoothDurationMs);
            currentSpeed = s_speedSmoothStartSpeed
                         + t * (s_speedSmoothTargetSpeed - s_speedSmoothStartSpeed);
            updatePdParams(currentSpeed);
        }
    }
    return currentSpeed;
}

// ============================================================
// 路径→转向输出（图像空间）
// ============================================================

bool computeControlOutputByPath(
    const std::vector<cv::Point2f>& imagePath,
    const cv::Size& imageSize,
    double speed,
    double& output,
    float& errorNear)
{
    if (imagePath.size() < 2 || imageSize.width <= 0 || imageSize.height <= 0
        || getSteeringMode() == SteeringMode::None)
    {
        return false;
    }

    // ============================================================
    // 图像空间路径采样：按高度比例取 X，路径点按 Y 递减排列（底→顶）
    // yTarget = targetRate * imageSize.height
    // yRef 超出范围时用端点外推
    // ============================================================
    auto samplePathAtY = [&](double targetRate) -> double {
        const double yTarget = imageSize.height * targetRate;
        const size_t n = imagePath.size();

        auto it = std::lower_bound(imagePath.begin(), imagePath.end(), yTarget,
            [](const cv::Point2f& p, double y) { return p.y > y; });

        double x = imageSize.width * 0.5;

        if (it == imagePath.begin()) {
            // yTarget 在所有点之下（图像底部外侧），取最近 2 点线性外推
            if (n >= 2) {
                const double dy = static_cast<double>(imagePath[1].y - imagePath[0].y);
                if (std::abs(dy) > 1e-6) {
                    x = imagePath[0].x + (yTarget - imagePath[0].y) / dy * (imagePath[1].x - imagePath[0].x);
                } else {
                    x = imagePath[0].x;
                }
            } else {
                x = imagePath[0].x;
            }
        } else if (it == imagePath.end()) {
            // yTarget 在所有点之上（图像顶部外侧），取最后 2 点线性外推
            if (n >= 2) {
                const double dy = static_cast<double>(imagePath[n - 1].y - imagePath[n - 2].y);
                if (std::abs(dy) > 1e-6) {
                    x = imagePath[n - 1].x + (yTarget - imagePath[n - 1].y) / dy * (imagePath[n - 1].x - imagePath[n - 2].x);
                } else {
                    x = imagePath[n - 1].x;
                }
            } else {
                x = imagePath[n - 1].x;
            }
        } else {
            // yTarget 在线段 *(it-1) → *it 范围内，两点线性插值取 x
            const cv::Point2f& p0 = *it;        // 上方（Y 较小）
            const cv::Point2f& p1 = *(it - 1);  // 下方（Y 较大）
            const double dy = static_cast<double>(p1.y - p0.y);
            if (std::abs(dy) > 1e-6) {
                x = p0.x + (yTarget - p0.y) / dy * (p1.x - p0.x);
            } else {
                x = (p0.x + p1.x) * 0.5;
            }
        }
        return x;
    };

    // ============================================================
    // 近处 + 远处双点采样（图像空间高度比例）
    // nearRate/farRate 比例高度采样横向偏差，farWeight 控制远处权重
    // farWeight==0 时跳过远处采样（省一次 lower_bound + 插值）
    // ============================================================
    const double xNear = samplePathAtY(getNearRate());
    errorNear = xNear - imageSize.width / 2.0;
    double error = errorNear;

    if (currentFarWeight > 0.0) {
        const double xFar = samplePathAtY(getFarRate());
        const double errorFar = xFar - imageSize.width / 2.0;
        error = (1.0 - currentFarWeight) * errorNear + currentFarWeight * errorFar;
    }

    output = computeSteeringPD(error / imageSize.height / (1 - getNearRate()));
    return true;
}

}  // namespace control
