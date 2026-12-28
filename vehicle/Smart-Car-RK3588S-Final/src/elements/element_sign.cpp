/**
 * @file element_sign.cpp
 * @brief 路牌识别元素实现（三阶段：停车等待 + 面积阈值渐进 + Stop 停车识别）
 *
 * 车辆接近路牌过程中，先停车等待固定延时，再蠕行接近，最后停车识别：
 *   Stage 1 慢速停车 (area >= slow_area)：setSpeed(0) 完全停车，等待 slowStopDelayMs
 *   Stage 2 慢速蠕行 (延时结束)：setSpeed(slowSpeed) 蠕行接近
 *   Stage 3 停车识别 (area >= stop_area)：停车 + 推送路牌 ROI → OCR+LLM 识别方向
 *            Stop 阶段面积保持车距（停走控制，参考行人 Stop 逻辑）：
 *              面积 < stop_area → 以 slowSpeed 前进逼近
 *              面积 > back_area  → 以 slowSpeed 倒车保持安全距离
 *              [stop_area, back_area] 安全窗口 → 完全停车
 *
 * 速度控制通过 control::setSpeed() 直接设置绝对值，非速度因子。
 * 识别完成后设置 roadDirection + 进入冷却期 → 恢复巡线。
 *
 * 实现思路（Phase 1 完成全部逻辑，Phase 2 无路径操作）：
 *   Phase 1 (update): 单状态机 switch 分发（SignStage）
 *     1. Idle：检测防抖确认路牌 → 进入 SlowStop
 *             （可配置 HSV 蓝色占比筛选：统计检测框内蓝色像素占比，
 *               占比 > 阈值才判定为路牌，过滤 YOLO 对非蓝物体的误检；
 *               仅 Idle 触发阶段生效，进入面积阶段后不再校验）
 *     2. 面积阶段（SlowStop/SlowCrawl）：停车等待 + 面积渐进调速
 *     3. Stop：停车识别 + 面积保持车距 + 推 ROI
 *     4. 识别完成 → Cooling（等待路牌消失防抖确认）
 *     5. Cooling 完成 → 左转直接结束 / 右转进入 RightHold 回左倒计时
 *     6. 结束（finishAndReset）：恢复金币 + 重置运行时
 *
 * 归属体系：体系B（检查点），控制速度 + 行驶方向。
 * 不参与避障优先级竞争（isActive 始终 false）。
 */

#include "elements.hpp"

#include <algorithm>
#include <cmath>

#include <opencv2/imgproc.hpp>  // cvtColor / inRange（HSV 蓝色占比筛选）

#include "control/control.hpp"
#include "decision_config.hpp"
#include "element_shared.hpp"
#include "utils/time_counter.hpp"

#include "perception/sideline.hpp"

namespace elements {
namespace sign {

// ============================================================
// 路牌阶段状态机 — 识别生命周期统一枚举
//
//   Idle → SlowStop → SlowCrawl/Stop（面积渐进）→ 识别完成 → Cooling → RightHold
//   Cooling：识别完成后的冷却期（等待路牌消失 + 防抖确认）
//   RightHold：右转冷却完成后，车保持右道行驶，等待底边路径 2→1 汇入检测
//              或超时兜底（rightingTimeoutFrames 帧）切回左道
// ============================================================
enum class SignStage {
    Idle,       // 未检测到路牌或面积 < slow_area，全速巡线
    SlowStop,   // 面积 >= slow_area，setSpeed(0) 停车等待 fixed delay
    SlowCrawl,  // 延时结束后 setSpeed(slowSpeed) 蠕行接近
    Stop,       // 面积 >= stop_area，停车 + 推送 ROI 做识别 + 面积保持车距
    Cooling,    // 识别完成，等待路牌消失 + 防抖确认（冷却期）
    RightHold  // 右转冷却完成，保持右道行驶，等待回左倒计时结束
};

/** @brief SignStage → 可读字符串 */
const char* stageName(SignStage s)
{
    switch (s) {
    case SignStage::Idle:       return "Idle";
    case SignStage::SlowStop:   return "SlowStop";
    case SignStage::SlowCrawl:  return "SlowCrawl";
    case SignStage::Stop:       return "Stop";
    case SignStage::Cooling:    return "Cooling";
    case SignStage::RightHold: return "RightHold";
    }
    return "?";
}

namespace {

// 路牌元素运行时状态
struct SignRuntime {
    // 检测防抖计数器（检测到路牌 → 连续确认 confirmFrames 帧 → confirmed=true）
    DebounceCounter detectDebounce;

    // 消失防抖计数器（路牌消失 → 连续确认帧后确认消失）
    // 复用场景：
    //   - Cooling 状态：冷却帧数 = cooldownFrames，等待路牌从视野消失后确认冷却完成
    //   - approach 面积阶段：检测丢失防抖，帧数 = confirmFrames，容忍 YOLO 短暂丢帧
    // 两场景阶段互斥且进入时均会重新 setState 重置，无状态残留
    DebounceCounter disappearDebounce;

    // 是否已确认路牌触发（基本检测防抖通过后置 true，识别完成后置 false）
    bool confirmed = false;

    // 右道保持超时兜底防抖（进入 RightHold 时 setState(true)，tick 到 rightingTimeoutFrames 时强制回左）
    DebounceCounter rightingTimeoutDebounce;

    // 岔路确认防抖（底边路径数量 >=2 连续确认 forkConfirmFrames 帧 → forkConfirmed=true）
    DebounceCounter forkDebounce;

    // 是否已确认进入岔路双路状态（数量 >=2 防抖确认后置 true，resetRuntime 自动清零）
    bool forkConfirmed = false;

    // 汇入确认防抖（fork 已确认 && 数量 ==1 连续确认 mergeConfirmFrames 帧 → 回左）
    DebounceCounter mergeDebounce;

    // 当前帧检测到的路牌（用于裁剪 ROI）
    detect::Detection currentSign;

    // 当前所处阶段（状态机状态，switch 分发驱动）
    SignStage currentStage = SignStage::Idle;

    // SlowStop 阶段开始的时刻（毫秒时间戳），用于固定延时判定
    long long slowStopStartMs = 0;

    // 交替策略持久状态（跨路牌，不受 resetRuntime() 清除）
    // 第一次路牌正常识别，后续直接取反向，跳过停车/减速/OCR
    bool alternateActive = false;
    int lastSignResult = 0;

    TimeCounter afterRightingCoolingCounter;
    TimeCounter durationMaxOneCounter;
};

SignRuntime g_sign;

// ============================================================
// 内部配置（config.json 总开关 + 全部调参，仅本元素 cpp 可见）
// ============================================================

struct Config {
    bool enable = false;
    bool enableAlternate = false;
    float scoreThreshold = 0.0f;
    int minArea = 1000;
    int slowArea = 3000;
    int stopArea = 8000;
    int backArea = 0;       // Stop 阶段后退阈值，loadConfig 钳位为 >= stopArea+1
    int confirmFrames = 3;
    int cooldownFrames = 40;
    int cooldownSpeed = 800;
    int rightingTimeoutFrames = 0;
    int forkConfirmFrames = 5;
    int mergeConfirmFrames = 5;
    int slowStopDelayMs = 1000;
    double slowSpeed = 0.0;
    bool coinPickupEnable = false;
    std::array<float, 2> coinPickupRange{0.2f, 0.8f};
    bool enableHsvBlue = false;                        // 总开关，false=兼容旧行为
    cv::Scalar hsvBlueLower = cv::Scalar(100, 100, 60);   // 蓝色 HSV 下界 [H,S,V]
    cv::Scalar hsvBlueUpper = cv::Scalar(130, 255, 255);  // 蓝色 HSV 上界 [H,S,V]
    double hsvBlueRatio = 0.25;                        // 蓝色像素占比阈值（0~1）
    float rightingMinSlope = 0.5f;   // 斜率绝对值阈值：|拟合斜率| < 此值视为横线剔除
    int rightingSlopeWindow = 10;    // 近端拟合最大取点数：稀疏取点的点数上限
    int rightingSlopeStep = 3;       // 等步长取点间隔：从首点起每隔 step-1 个点取 1 个
    int afterRightCoolingMs = 1000;   // 右转后冷却时长（毫秒），计时结束后回左道
    int durationMaxOneMs = 10000;     // 路牌防抖：此时长内最多一次路牌
};

Config g_config;  // 内部配置单例，仅 loadConfig 写入、元素内部只读

void resetRuntime()
{
    // 保留交替策略状态（跨路牌持久，不受重置影响）
    const bool altActive = g_sign.alternateActive;
    const int lastDir = g_sign.lastSignResult;

    // 重置全部运行时状态（currentStage 恢复 Idle，各防抖计数器清零）
    // 注：若之前在面积阶段控制了速度，恢复 baseSpeed 由调用方（finishAndReset）处理
    g_sign = SignRuntime{};

    g_sign.alternateActive = altActive;
    g_sign.lastSignResult = lastDir;
}

/**
 * @brief 根据面积计算目标阶段（纯函数，无副作用）
 *
 * 两阶段阈值从小到大依次判定，返回最高满足的阶段。
 *
 * @param area        检测框面积（px²）
 * @param cfg         路牌配置
 * @return 对应的 SignStage
 */
SignStage computeTargetStage(int area, const Config& cfg)
{
    if (area >= cfg.stopArea) return SignStage::Stop;
    if (area >= cfg.slowArea) return SignStage::SlowCrawl;
    return SignStage::Idle;
}

/**
 * @brief 阶段切换时直接设置速度 + 控制台输出（仅阶段变化时调用一次）
 *
 * @param stage  目标阶段
 * @param cfg    路牌配置
 * @param ctx    决策上下文（读取 baseSpeed）
 * @param area   当前检测框面积（仅用于日志）
 */
void applyStageSpeed(SignStage stage, const Config& cfg, DecisionContext& ctx, int area)
{
    // 幂等：目标阶段与当前阶段相同 → 不重复设置速度、不打印日志
    // 调用方无需显式判断旧状态，仅阶段真正变化时此处才执行
    if (stage == g_sign.currentStage) return;

    std::cout << "[sign] 阶段切换: " << stageName(g_sign.currentStage)
              << " → " << stageName(stage)
              << " (area=" << area
              << " slow=" << cfg.slowArea
              << " stop=" << cfg.stopArea << ")"
              << " speed=";
    switch (stage) {
    case SignStage::Stop:
        std::cout << "0";
        control::setSpeed(0.0);
        break;
    case SignStage::SlowStop:
        std::cout << "0(stop+" << cfg.slowStopDelayMs << "ms)";
        control::setSpeed(0.0);
        break;
    case SignStage::SlowCrawl:
        if (cfg.slowSpeed > 0.0) {
            std::cout << cfg.slowSpeed;
            control::setSpeed(cfg.slowSpeed);
        } else {
            std::cout << "0(slowSpeed=0)";
            control::setSpeed(0.0);  // slowSpeed=0 兼容旧行为：慢速即停车
        }
        break;
    case SignStage::Idle:
        std::cout << ctx.baseSpeed << "(base)";
        control::setSpeed(ctx.baseSpeed);
        break;
    case SignStage::Cooling:
    case SignStage::RightHold:
        // 不可达：applyStageSpeed 仅在面积阶段调用（computeTargetStage 不返回冷却/回左阶段）
        break;
    }
    std::cout << std::endl;
}

/**
 * @brief HSV 蓝色占比筛选：统计路牌框内蓝色像素占比，> 阈值才判定为路牌
 *
 * 蓝色路牌以蓝底为主，通过 HSV inRange 提取框内蓝色像素并计算占比，
 * 过滤 YOLO 对非蓝色物体（墙面/车身等）的误检。
 * 仅在 Idle 触发判定阶段由 update() 调用；进入面积阶段后不再校验，
 * 避免接近过程比例波动（反光/大块白字）导致流程中断。
 * 开关关闭时直接通过（兼容旧行为）；无图时严格不通过（无法验证）。
 *
 * @param d   检测结果（含检测框）
 * @param img 原始图像（BGR，与检测框同坐标系）
 * @param cfg 路牌配置
 * @return true=蓝色占比达标（或未启用筛选），false=蓝色占比不足/无法验证
 */
bool hsvBluePass(const detect::Detection& d, const cv::Mat& img, const Config& cfg)
{
    if (!cfg.enableHsvBlue) return true;  // 未启用 → 直接通过（兼容旧行为）
    if (img.empty()) return false;        // 无图无法验证蓝色占比 → 严格不通过

    // 检测框越界钳位，避免 ROI 越界访问
    const int x = std::max(0, d.box.x);
    const int y = std::max(0, d.box.y);
    const int w = std::min(d.box.width, img.cols - x);
    const int h = std::min(d.box.height, img.rows - y);
    if (w <= 0 || h <= 0) return false;   // 钳位后无有效区域 → 不通过

    // ROI → HSV → 蓝色 inRange → 统计蓝色像素占比
    cv::Mat hsv, blueMask;
    cv::cvtColor(img(cv::Rect(x, y, w, h)), hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, cfg.hsvBlueLower, cfg.hsvBlueUpper, blueMask);
    const double blueRatio = static_cast<double>(cv::countNonZero(blueMask)) / (w * h);
    std::cout << "[sign] HSV 蓝色占比筛选: area=" << (w * h)
              << " blue=" << cv::countNonZero(blueMask)
              << " ratio=" << blueRatio
              << " threshold=" << cfg.hsvBlueRatio
              << " → " << (blueRatio > cfg.hsvBlueRatio ? "通过" : "不通过")
              << std::endl;
    return blueRatio > cfg.hsvBlueRatio;
}

// ============================================================
// 状态机辅助与各状态处理函数
// ============================================================

/** @brief 是否处于面积阶段（识别过程中控制速度的阶段） */
bool isApproachStage(SignStage stage)
{
    return stage == SignStage::SlowStop
        || stage == SignStage::SlowCrawl
        || stage == SignStage::Stop;
}

/**
 * @brief 结束路牌流程：恢复金币 + 若仍在面积阶段恢复基础速度 + 重置运行时
 *
 * 供两类场景调用：
 *   1. 路牌流程自然结束（左转冷却完成 / 回左完成）
 *   2. sign 未启用（cfg.enable=false）时兜底清理
 *
 * 注：进入 Cooling 时已恢复过速度（enterCooling 内处理），
 *     此处仅在仍处于面积阶段（enable=false 异常路径）才再次恢复。
 */
void finishAndReset(DecisionContext& ctx)
{
    coin::setEnable(true);
    coin::resetOffsetRange();
    std::cout << "[sign] 路牌识别阶段结束，恢复金币拾取" << std::endl;

    if (isApproachStage(g_sign.currentStage)) {
        control::setSpeed(ctx.baseSpeed);
        g_sign.currentStage = SignStage::Idle;
        std::cout << "[sign] 路牌识别阶段结束，恢复基础速度 " << ctx.baseSpeed << std::endl;
    }
    resetRuntime();
}

/**
 * @brief 识别完成：设置行驶方向 + 清理识别状态 + 进入冷却期
 *
 * 进入 Cooling 状态前，若之前在面积阶段控制了速度，恢复 baseSpeed。
 */
void enterCooling(DecisionContext& ctx, const Config& cfg, bool currentlyDetected)
{
    // 根据 API 识别结果设置行驶方向
    if (ctx.signRecognitionResult == "Y") {
        ctx.sidelineDir = -1;
    } else {
        ctx.sidelineDir = 0;
    }
    std::cout << "[sign] 识别结果: API返回=" << ctx.signRecognitionResult
              << " → 方向=" << (ctx.sidelineDir == -1 ? "右" : "左")
              << std::endl;

    // 交替策略：记录首次路牌结果，后续路牌直接取反向
    if (cfg.enableAlternate && !g_sign.alternateActive) {
        g_sign.alternateActive = true;
        g_sign.lastSignResult = ctx.sidelineDir;
        std::cout << "[sign] 交替策略已激活，首次方向="
                  << (ctx.sidelineDir == -1 ? "右" : "左")
                  << "，后续路牌自动取反" << std::endl;
    }

    // 先清空队列中残留的同一路牌帧（必须在重置 done 之前）
    {
        cv::Mat stale;
        while (ctx.signImageQueue.try_dequeue(stale)) {
        }
    }

    // 清空识别共享状态（队列已空，识别线程不会再拿到残留帧）
    ctx.signRecognitionResult = "";
    ctx.signRecognitionDone.store(false, std::memory_order_release);

    // 进入冷却期（等待路牌从视野中消失 + 防抖确认消失）
    std::cout << "[sign] 识别完成，进入冷却期 (方向="
              << (ctx.sidelineDir == -1 ? "右" : "左")
              << " cooldown=" << cfg.cooldownFrames << "帧)" << std::endl;
    // 识别完成后恢复基础速度（冷却期间全速行驶）
    std::cout << "[sign] 阶段切换: " << stageName(g_sign.currentStage)
                << " → Cooling (speed=" << ctx.baseSpeed << " base)" << std::endl;
                
    g_sign.confirmed = false;
    g_sign.currentStage = SignStage::Cooling;
    // 当前帧若路牌仍在视野中，disappearDebounce 为 false，
    // 等路牌消失后触发 false→true 转换才启动冷却计数
    g_sign.disappearDebounce.setState(!currentlyDetected);

    control::setSpeed(cfg.cooldownSpeed, 1000);

    if (cfg.coinPickupEnable && g_sign.lastSignResult == 0) {
        coin::setEnable(true);
    } else {
        sideline::setOffsetRatio(0.75f);  // 回中线，避免金币偏移干扰
    }
}

/**
 * @brief Idle 状态：检测防抖确认 + 识别完成检查 + 首次进入面积阶段
 */
void handleIdle(const DecisionInput& input, DecisionContext& ctx,
                const Config& cfg, bool currentlyDetected, int currentArea)
{
    // ---- 1. 基本检测防抖：确认路牌触发 ----
    g_sign.detectDebounce.setState(currentlyDetected);
    if (g_sign.detectDebounce.tick(cfg.confirmFrames)) {

        // 交替策略：直接设置识别结果（模拟 OCR+LLM 完成），接入原有统一流程
        if (cfg.enableAlternate && g_sign.alternateActive) {
            if (g_config.durationMaxOneMs > 0 
                && g_sign.durationMaxOneCounter.elapsed(input.nowTimestampMs) < g_config.durationMaxOneMs) {
                std::cout << "单次时长内不重复触发" << std::endl;
                return;
            }
            const int targetDir = (g_sign.lastSignResult == -1) ? 0 : -1;
            g_sign.lastSignResult = targetDir;

            ctx.signRecognitionResult = (targetDir == -1)
                ? "Y" : "N";
            ctx.signRecognitionDone.store(true, std::memory_order_release);

            std::cout << "[sign] 交替策略: 跳过识别，方向="
                      << (targetDir == -1 ? "右" : "左")
                      << std::endl;

            if (!cfg.coinPickupEnable) {
                coin::setEnable(false);
            }
        } else {
            // 关闭金币拾取，避免路牌识别期间金币干扰巡线方向
            coin::setEnable(false);
            sideline::setOffsetRatio(0.85f);  // 回中线，避免金币偏移干扰
            std::cout << "[sign] 路牌识别阶段禁用金币拾取" << std::endl;
        }
        g_sign.durationMaxOneCounter.restart(input.nowTimestampMs);
        g_sign.confirmed = true;
        std::cout << "[sign] 路牌检测确认 (area=" << currentArea
                  << " min=" << cfg.minArea << ")" << std::endl;
    }

    // ---- 2. 识别完成（OCR+LLM 或交替策略）→ 进入冷却期 ----
    if (g_sign.confirmed && ctx.signRecognitionDone.load(std::memory_order_acquire)) {
        enterCooling(ctx, cfg, currentlyDetected);
        return;
    }

    // ---- 3. 已确认 + 有图 → 按面积首次进入面积阶段 ----
    // 从 Idle 首次进入慢速区时插入 SlowStop（停车等待 fixed delay）
    if (g_sign.confirmed && !input.originalImage.empty()) {
        const SignStage areaTarget = currentlyDetected
            ? computeTargetStage(currentArea, cfg)
            : SignStage::Idle;

        if (areaTarget >= SignStage::SlowCrawl) {
            applyStageSpeed(SignStage::SlowStop, cfg, ctx, currentArea);
            g_sign.currentStage = SignStage::SlowStop;
            g_sign.slowStopStartMs = input.nowTimestampMs;
            std::cout << "[sign] 进入 SlowStop，等待 " << cfg.slowStopDelayMs << "ms" << std::endl;
        }
        // 面积不足（areaTarget == Idle）→ 保持 Idle，全速巡线
    }
}

/**
 * @brief 面积阶段（SlowStop/SlowCrawl/Stop）统一处理
 *
 * 面积目标由 computeTargetStage 计算（只依赖当前面积，与旧状态无关），
 * 检测丢失时退回 Idle 恢复速度。
 * 唯一的状态特有行为：SlowStop 在固定延时未到前保持停车，
 * 即使面积已增大到更高阶段也不切换（确保 OCR 采样窗口）。
 * 面积达到 stop_area（进入或停留 Stop）时执行停车识别：
 *   面积保持车距（停走控制，参考行人 Stop 逻辑，面积代替距离）：
 *     面积 < stop_area → 以 slowSpeed 前进逼近
 *     面积 > back_area  → 以 slowSpeed 倒车保持安全距离
 *     [stop_area, back_area] 安全窗口 → 完全停车
 *   持续推送路牌 ROI 到识别队列，识别完成后进入冷却期。
 */
void handleApproach(const DecisionInput& input, DecisionContext& ctx,
                    const Config& cfg, bool currentlyDetected, int currentArea)
{
    // ---- 识别完成 → 进入冷却期 ----
    if (ctx.signRecognitionDone.load(std::memory_order_acquire)) {
        enterCooling(ctx, cfg, currentlyDetected);
        return;
    }

    if (input.originalImage.empty()) return;  // 无图 → 保持当前状态

    // ---- 面积目标阶段判定（检测丢失 → 消失防抖确认后才退回 Idle） ----
    const SignStage areaTarget = currentlyDetected
        ? computeTargetStage(currentArea, cfg)
        : SignStage::Idle;

    // ---- 检测丢失 → 消失防抖：连续 confirmFrames 帧未检测到才确认消失 ----
    if (!currentlyDetected) {
        // 标记消失状态（false→true 转换开始计数），连续未检测帧递增
        g_sign.disappearDebounce.setState(true);
        if (!g_sign.disappearDebounce.tick(cfg.confirmFrames)) {
            // 尚未确认消失 → 保持当前阶段（不清速度、不切换），容忍 YOLO 短暂丢帧
            return;
        }
        // 已确认消失 → 恢复基础速度回 Idle，直接结束本次处理
        // （此处显式 return，避免下方 Stop 分支因 currentStage==Stop 误拦截）
        applyStageSpeed(SignStage::Idle, cfg, ctx, currentArea);
        g_sign.currentStage = SignStage::Idle;
        return;
    } else {
        // 恢复检测 → 清除消失计数（下帧重新计数），避免闪烁累计
        g_sign.disappearDebounce.setState(false);
    }

    // ---- SlowStop 特有：固定延时未到前保持停车 ----
    // 即使面积已增大到更高阶段也不切换，确保 OCR 采样窗口
    if (g_sign.currentStage == SignStage::SlowStop
        && areaTarget != SignStage::Idle
        && input.nowTimestampMs - g_sign.slowStopStartMs < cfg.slowStopDelayMs) {
        return;
    }

    // ---- SlowStop 延时已到 → 打印延时完成日志 ----
    if (g_sign.currentStage == SignStage::SlowStop && areaTarget != SignStage::Idle) {
        std::cout << "[sign] SlowStop 延时完成 (" << cfg.slowStopDelayMs
                  << "ms)，进入 " << stageName(areaTarget) << std::endl;
    }

    // ---- Stop 阶段：停车识别 + 面积保持车距（停走控制） + 推 ROI ----
    // 面积达到 stop_area（进入或停留 Stop）时执行：
    //   首次进入（从 SlowCrawl 切来）→ 停车 + 阶段切换日志
    //   每帧按面积做停走控制（参考行人 Stop 保持车距逻辑，面积代替距离）：
    //     面积 < stop_area → 以 slowSpeed 前进逼近
    //     面积 > back_area  → 以 slowSpeed 倒车保持安全距离
    //     [stop_area, back_area] 安全窗口 → 完全停车
    //   持续推送路牌 ROI 到识别队列，识别完成后进入冷却期
    if (g_sign.currentStage == SignStage::Stop || areaTarget == SignStage::Stop) {
        // 首次进入 Stop（从 SlowCrawl 切来）→ 停车 + 阶段切换日志
        if (g_sign.currentStage != SignStage::Stop) {
            applyStageSpeed(SignStage::Stop, cfg, ctx, currentArea);
            g_sign.currentStage = SignStage::Stop;
        }

        // ---- 面积保持车距（停走控制，参考行人 Stop 阶段） ----
        if (currentArea < cfg.stopArea) {
            // 面积未达停车阈值 → 以 slowSpeed 缓慢前进逼近
            control::setSpeed(cfg.slowSpeed);
        } else if (currentArea > cfg.backArea) {
            // 面积超过后退阈值 → 以 slowSpeed 向后倒车（负速度保持安全距离）
            control::setSpeed(-cfg.slowSpeed);
        } else {
            // 处于 [stop_area, back_area] 安全窗口 → 完全停车
            control::setSpeed(0.0);
        }

        // ---- 持续推送路牌 ROI 做 OCR 识别 ----
        const cv::Rect& box = g_sign.currentSign.box;
        const int x = std::max(0, box.x);
        const int y = std::max(0, box.y);
        const int w = std::min(box.width, input.originalImage.cols - x);
        const int h = std::min(box.height, input.originalImage.rows - y);
        if (w > 0 && h > 0) {
            cv::Mat roi = input.originalImage(cv::Rect(x, y, w, h)).clone();
            ctx.signImageQueue.enqueue(std::move(roi));
        }
        return;
    }

    // ---- 通用切换：SlowCrawl 蠕行 / Idle 恢复基础速度 ----
    // applyStageSpeed 幂等，仅阶段变化时实际切换（含检测丢失退回 Idle）
    applyStageSpeed(areaTarget, cfg, ctx, currentArea);
    g_sign.currentStage = areaTarget;
}

/**
 * @brief Cooling 状态：等待路牌消失 + 防抖确认，冷却完成转入回左倒计时或结束
 *
 * @param nowMs 当前时间戳（右转时传给 car::onForkTurn 启动危险窗口计时）
 */
void handleCooling(DecisionContext& ctx, const Config& cfg, bool currentlyDetected,
                   long long nowMs)
{
    // 每帧推进消失防抖：路牌从视野消失后触发 false→true 转换，启动冷却计数
    g_sign.disappearDebounce.setState(!currentlyDetected);

    if (g_sign.disappearDebounce.tick(cfg.cooldownFrames)) {
        std::cout << "[sign] 冷却完成";
        control::setSpeed(ctx.baseSpeed, 1000);

        if (g_sign.lastSignResult == -1
            && cfg.rightingTimeoutFrames > 0) {
            if (cfg.coinPickupEnable) {
                coin::setEnable(true);
                coin::setOffsetRange(cfg.coinPickupRange[0], cfg.coinPickupRange[1]);  // 恢复金币拾取范围，避免路牌识别期间金币偏移干扰
                std::cout << "[sign] 识别完成后恢复金币拾取范围 (" << cfg.coinPickupRange[0] << "~" << cfg.coinPickupRange[1] << ")" << std::endl;
            }
            // 右转 → 启动右道保持（超时兜底），进入 RightHold 状态
            std::cout << "，启动右道保持超时兜底 " << cfg.rightingTimeoutFrames << "帧";
            g_sign.rightingTimeoutDebounce.setState(true);
            g_sign.currentStage = SignStage::RightHold;
            // 进入右转：重置车辆计数器到当前岔路后第一辆车下标 + 推进岔路计数
            // （抵消右转导致的部分车多走一次的计数错位）
            car::onForkTurn(true, nowMs);
            // 行人计数器同步重置：对齐慢速兜底列表(slow_fallback)索引
            people::onForkTurn(true, nowMs);
            g_sign.afterRightingCoolingCounter.restart();
            g_sign.afterRightingCoolingCounter.pause();
        } else {
            // 左转（或未配置回左的右转）→ 仅推进岔路计数（不重置），再结束路牌流程
            car::onForkTurn(false, nowMs);
            people::onForkTurn(false, nowMs);
            finishAndReset(ctx);
        }
        std::cout << std::endl;
    }
}

/**
 * @brief RightHold 状态：底边路径数量 2→1 汇入检测回左 + 超时兜底
 *
 * 右转识别完成、冷却结束后进入右道保持（RightHold），等待汇入主路后回左：
 *   1. fork 确认：底边路径数量连续 >=2 帧（forkConfirmFrames）→ 确认进入岔路双路
 *   2. merge 确认：fork 已确认 && 数量连续 ==1 帧（mergeConfirmFrames）→ 汇入主路 → 回左
 *   3. 超时兜底：若 2→1 汇入检测始终未触发，超过 rightingTimeoutFrames 帧强制回左
 *
 * 数量语义（sideline::getValidSeedPairCount，底边带有效种子对数）：
 *   - 道路在底边分流为两段（主路+匝道）→ >= 2
 *   - 汇入后只剩一条底边路径 → == 1
 *   - 丢线/无掩码 → 0（既非岔路也非汇入，不触发）
 *
 * 防抖：merge 计数期间数量回到 >=2 会清零重计，避免闪烁误判。
 *
 * @param nowMs 当前时间戳（合流完成时传给 car::onRightMergeEnd 记录合流时刻）
 */
void handleRightHold(DecisionContext& ctx, const Config& cfg, long long nowMs)
{
    if (!g_sign.afterRightingCoolingCounter.paused()) {
        if (g_sign.afterRightingCoolingCounter.elapsed() > cfg.afterRightCoolingMs) {
            g_sign.afterRightingCoolingCounter.pause();
            std::cout << "[sign] 右转后冷却完成，回左道" << std::endl;
            ctx.sidelineDir = 0;
            finishAndReset(ctx);
            return;
        }
        return;
    }
    const int pairCount = sideline::getValidSeedPairCount();

    // ---- 1. fork 确认：数量连续 >=2 帧 → 确认进入岔路双路 ----
    g_sign.forkDebounce.setState(pairCount >= 2);
    if (g_sign.forkDebounce.tick(cfg.forkConfirmFrames)) {
        g_sign.forkConfirmed = true;
        std::cout << "[sign] 底边路径数量 >=2 确认（进入岔路双路）" << std::endl;
    }

    // ---- 2. merge 确认：fork 已确认 && 数量连续 ==1 帧 → 汇入主路回左 ----
    const bool merged = g_sign.forkConfirmed && (pairCount == 1);
    g_sign.mergeDebounce.setState(merged);
    if (g_sign.mergeDebounce.tick(cfg.mergeConfirmFrames)) {
        g_sign.afterRightingCoolingCounter.resume();  // 开始右转后冷却计时
        ctx.sidelineDir = 0;
        std::cout << "[sign] 底边路径数量 2→1，已汇入主路，回左完成" << std::endl;
        car::onRightMergeEnd(nowMs);  // 记录合流完成时刻（右转合流危险窗口从此开始倒计时）
        return;
    }

    // ---- 3. 超时兜底：2→1 检测未触发时强制回左，防止卡在右道 ----
    if (cfg.rightingTimeoutFrames > 0
        && g_sign.rightingTimeoutDebounce.tick(cfg.rightingTimeoutFrames)) {
        g_sign.afterRightingCoolingCounter.resume();  // 开始右转后冷却计时
        std::cout << "[sign] 右道保持超时兜底（" << cfg.rightingTimeoutFrames
                  << "帧），强制回左" << std::endl;
        car::onRightMergeEnd(nowMs);  // 超时兜底视同合流结束，同样记录合流时刻
    }
}

}  // namespace

// ============================================================
// 配置加载
// ============================================================

void loadConfig(const nlohmann::json& signJson)
{
    g_config.enable = signJson.value("enable", g_config.enable);
    g_config.enableAlternate = signJson.value("enable_alternate", g_config.enableAlternate);
    g_config.scoreThreshold = signJson.value("score_threshold", g_config.scoreThreshold);
    g_config.minArea = signJson.value("min_area", g_config.minArea);
    g_config.slowArea = signJson.value("slow_area", g_config.slowArea);
    g_config.stopArea = signJson.value("stop_area", g_config.stopArea);
    g_config.backArea = signJson.value("back_area", g_config.backArea);
    // back_area 必须大于 stop_area，保证 [stop_area, back_area] 安全窗口至少 1px 宽
    g_config.backArea = std::max(g_config.backArea, g_config.stopArea + 1);
    g_config.confirmFrames = signJson.value("confirm_frames", g_config.confirmFrames);
    g_config.cooldownFrames = signJson.value("cooldown_frames", g_config.cooldownFrames);
    g_config.cooldownSpeed = signJson.value("cooldown_speed", g_config.cooldownSpeed);
    g_config.rightingTimeoutFrames = signJson.value("righting_timeout_frames", g_config.rightingTimeoutFrames);
    g_config.forkConfirmFrames = signJson.value("fork_confirm_frames", g_config.forkConfirmFrames);
    g_config.mergeConfirmFrames = signJson.value("merge_confirm_frames", g_config.mergeConfirmFrames);
    g_config.slowStopDelayMs = signJson.value("slow_stop_delay_ms", g_config.slowStopDelayMs);
    g_config.slowSpeed = signJson.value("slow_speed", g_config.slowSpeed);
    g_config.coinPickupEnable = signJson.value("coin_pickup_enable", g_config.coinPickupEnable);
    if (signJson.contains("coin_pickup_range") && signJson["coin_pickup_range"].is_array()) {
        const auto& arr = signJson["coin_pickup_range"];
        if (arr.size() == 2) {
            g_config.coinPickupRange[0] = arr[0].get<float>();
            g_config.coinPickupRange[1] = arr[1].get<float>();
        }
    }

    // ===== HSV 蓝色占比筛选（仅 Idle 触发判定阶段生效） =====
    g_config.enableHsvBlue = signJson.value("enable_hsv_blue", g_config.enableHsvBlue);
    // HSV 下界/上界为 [H,S,V] 三元组，解析风格参照 car 元素 remove_car_hsv_yellow_*
    if (signJson.contains("hsv_blue_lower") && signJson["hsv_blue_lower"].is_array()
        && signJson["hsv_blue_lower"].size() >= 3) {
        const auto& arr = signJson["hsv_blue_lower"];
        g_config.hsvBlueLower = cv::Scalar(arr[0], arr[1], arr[2]);
    }
    if (signJson.contains("hsv_blue_upper") && signJson["hsv_blue_upper"].is_array()
        && signJson["hsv_blue_upper"].size() >= 3) {
        const auto& arr = signJson["hsv_blue_upper"];
        g_config.hsvBlueUpper = cv::Scalar(arr[0], arr[1], arr[2]);
    }
    // 蓝色占比阈值钳位到 [0,1]，避免非法配置导致恒通过/恒失败
    g_config.hsvBlueRatio = std::clamp(
        signJson.value("hsv_blue_ratio", g_config.hsvBlueRatio), 0.0, 1.0);

    // ===== 右转期间中线横线过滤（RightHold 阶段生效） =====
    // righting_min_slope：斜率绝对值阈值，<=0 表示禁用过滤（兼容旧行为）
    g_config.rightingMinSlope = signJson.value("righting_min_slope", g_config.rightingMinSlope);
    // righting_slope_window：近端拟合最大取点数，最小钳位到 3 保证拟合至少 3 个点
    g_config.rightingSlopeWindow = std::max(3, signJson.value(
        "righting_slope_window", g_config.rightingSlopeWindow));
    // righting_slope_step：等步长取点间隔，最小钳位到 1（不稀疏，逐点取）
    g_config.rightingSlopeStep = std::max(1, signJson.value(
        "righting_slope_step", g_config.rightingSlopeStep));

    g_config.durationMaxOneMs = signJson.value("duration_max_one_ms", g_config.durationMaxOneMs);

    g_sign.durationMaxOneCounter.restart();
    g_sign.durationMaxOneCounter.pause();
}

// ============================================================
// 统一元素接口实现
// ============================================================

/**
 * @brief Phase 1：面积渐进判定 + 停车等待延时 + 直接调速 + Stop 推图识别 + 识别结果处理
 *
 * 处理流程：
 *   1. 冷却期：等待路牌消失 → 防抖确认消失 → 允许重新触发
 *   2. 已确认 + 识别完成 → 设置 roadDirection + 进入冷却期 + 恢复速度
 *   3. 查找 "sign" 检测结果 → 面积逐级判定 + 防抖确认
 *   4. Idle→SlowStop（停车等 slowStopDelayMs）→ 延时结束按面积进入 SlowCrawl
 *   5. 面积达 stop_area → Stop（停车识别 + 面积保持车距 + 推 ROI 到 signImageQueue）
 *
 * @param input 决策输入（含检测结果、原始图像）
 * @param ctx   决策上下文（含识别共享状态、roadDirection、baseSpeed）
 */
void update(const DecisionInput& input, DecisionContext& ctx)
{
    const auto& cfg = g_config;

    // 未启用：结束路牌流程（恢复金币 + 恢复速度 + 重置运行时）
    if (!cfg.enable) {
        finishAndReset(ctx);
        return;
    }

    // ---- 查找当前帧是否有满足条件的路牌 ----
    bool validDetected = false;
    bool detected = false;
    int currentArea = 0;

    detect::Detection maxSign;
    int maxArea = 0;
    // HSV 蓝色占比筛选：仅 Idle 触发判定阶段校验；
    // 进入面积阶段(SlowStop/SlowCrawl/Stop)后不再校验，避免接近过程比例波动中断流程
    const bool applyHsvBlue = cfg.enableHsvBlue
        && g_sign.currentStage == SignStage::Idle;
    for (const auto& d : input.detections) {
        const int area = d.box.width * d.box.height;
        if (d.class_name != "sign"
            || d.score < cfg.scoreThreshold
        ) {
            continue;
        }
        detected = true; // 进入要大于最小值，消失不用大于最小值，防止在阈值附近抖动
        if (area < cfg.minArea
            || area < maxArea) {
            continue;
        }
        // HSV 蓝色占比不足 → 忽略该候选框（仅 Idle 触发判定阶段生效）
        if (applyHsvBlue && !hsvBluePass(d, input.originalImage, cfg)) {
            continue;
        }
        maxSign = d;
        maxArea = area;
    }
    if (maxArea > 0) {
        currentArea = maxArea;
        validDetected = true;
        g_sign.currentSign = maxSign;
    }

    // ================================================================
    // 状态机分发：每帧按当前阶段执行对应处理
    //   Idle          → 检测防抖确认 + 识别完成检查 + 首次进面积阶段
    //   SlowStop / SlowCrawl / Stop → 面积渐进处理（SlowStop 含停车延时，Stop 含识别+保持车距）
    //   Cooling       → 等待路牌消失防抖，冷却完成转右道保持或结束
    //   RightHold     → 右道保持倒计时，结束切回左道
    // ================================================================
    switch (g_sign.currentStage) {
    case SignStage::Idle:
        handleIdle(input, ctx, cfg, validDetected, currentArea);
        break;
    case SignStage::SlowStop:
    case SignStage::SlowCrawl:
    case SignStage::Stop:
        handleApproach(input, ctx, cfg, validDetected, currentArea);
        break;
    case SignStage::Cooling:
        handleCooling(ctx, cfg, detected, input.nowTimestampMs);
        break;
    case SignStage::RightHold:
        handleRightHold(ctx, cfg, input.nowTimestampMs);
        break;
    }
}

/**
 * @brief 是否处于活跃避障状态（始终 false，不参与避障优先级竞争）
 */
bool isActive()
{
    return false;
}

bool isIdle()
{
    return g_sign.currentStage == SignStage::Idle;
}

/**
 * @brief 是否启用（统一元素接口 isEnabled）
 *
 * 读取内部配置的 config.json 总开关。
 *
 * @return true=启用
 */
bool isEnabled()
{
    return g_config.enable;
}

/**
 * @brief 最近检测距离（始终 0.0，不参与避障优先级竞争）
 */
double distancePx()
{
    return 0.0;
}

/**
 * @brief 是否处于右转后的右道保持阶段（RightHold 状态）
 *
 * 右转识别完成后冷却结束，车仍在右道行驶，等待底边路径数量 2→1 汇入检测
 * （或超时兜底）触发回左。
 * task_shared 据此强制直行角度（不向两侧转向），避免汇入前提前偏离。
 *
 * @return true 当前处于 RightHold（等待汇入回左中）
 */
bool isRighting()
{
    return g_sign.currentStage == SignStage::RightHold;
}

/**
 * @brief 右转期间（RightHold）过滤异常中线：剔除近端段斜率绝对值过小的横线干扰
 *
 * task_decision Phase 2 提取中线后、选路前调用，仅当 sign 处于 RightHold
 * （isRighting()）且已启用（enable 总开关 + righting_min_slope > 0）时生效。
 *
 * 过滤方法：
 *   对每条中线从近端（底边侧，点序近端→远端、首点最靠底边）起
 *   按等下标步长 righting_slope_step 稀疏取点，最多取 righting_slope_window
 *   个点做最小二乘线性拟合 y = kx + b，
 *   |k| < righting_min_slope 视为接近水平的横线干扰，从列表中剔除。
 *   稀疏取点：同样取点数覆盖更长近端段、抗局部抖动，方向估计更稳健。
 *   分母趋 0（近端段近似垂直、x 几乎不变）→ 斜率视为无穷大 → 正常纵向线保留。
 *
 * 回退机制：全部剔除后 centerLines 为空，task_decision 的
 * `!centerLines.empty()` 判断自然落空 → 走 handleNoRoadScenario 丢线处理。
 *
 * @param[in,out] centerLines IPM 空间中线列表（原地剔除不合格线）
 */
void filterRightingCenterlines(std::vector<std::vector<cv::Point2f>>& centerLines)
{
    // 未启用 / 阈值<=0（禁用）/ 非右转期间 → 不过滤，直接返回
    if (!g_config.enable || g_config.rightingMinSlope <= 0.0f || !isRighting()) return;
    if (centerLines.empty()) return;

    const int win = std::max(3, g_config.rightingSlopeWindow);
    const int step = std::max(1, g_config.rightingSlopeStep);
    const size_t before = centerLines.size();

    centerLines.erase(
        std::remove_if(centerLines.begin(), centerLines.end(),
            [win, step, threshold = g_config.rightingMinSlope](const std::vector<cv::Point2f>& line) {
                const int n = static_cast<int>(line.size());
                if (n < 2) return false;  // 点数不足的线由下游处理，此处不判

                // 近端段最小二乘拟合：从首点(底边侧)起等步长稀疏取点
                // for 首点 i=0 → 每次 i += step，最多取 win 个点
                double sumX = 0.0, sumY = 0.0, sumXY = 0.0, sumXX = 0.0;
                int k = 0;
                for (int i = 0; i < n && k < win; i += step) {
                    const double x = line[i].x, y = line[i].y;
                    sumX += x; sumY += y; sumXY += x * y; sumXX += x * x;
                    ++k;
                }
                // 最小二乘斜率 k = (n·Σxy - Σx·Σy) / (n·Σx² - (Σx)²)
                const double denom = k * sumXX - sumX * sumX;
                if (std::abs(denom) < 1e-6) return false;  // 近似垂直 → 有效纵向线

                const double slope = std::abs((k * sumXY - sumX * sumY) / denom);
                return slope < threshold;  // 斜率绝对值过小 → 接近水平的横线 → 剔除
            }),
        centerLines.end());

    if (centerLines.size() != before) {
        std::cout << "[sign] 右转期间中线斜率过滤: " << before << " → "
                  << centerLines.size() << " 条中线"
                  << (centerLines.empty() ? "（无有效中线，回退丢线处理）" : "") << std::endl;
    }
}

std::string debugText()
{
    char buf[128];
    std::snprintf(buf, sizeof(buf),
        "sign: stage=%s area=%d confirmed=%d",
        stageName(g_sign.currentStage),
        g_sign.currentSign.box.width * g_sign.currentSign.box.height,
        g_sign.confirmed ? 1 : 0);
    return std::string(buf);
}

}  // namespace sign
}  // namespace elements
