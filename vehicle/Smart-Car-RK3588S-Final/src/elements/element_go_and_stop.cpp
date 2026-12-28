/**
 * @file element_go_and_stop.cpp
 * @brief 起终点标牌 + 门检测与导航子流程实现
 *
 * 核心职责：
 *   - Phase 1 (update):     YOLO 检测 "go_and_stop" + "door" →
 *                           HSV 色相判定 GO/STOP + 标牌靠近判定 + 门检测与防抖
 *   - Phase 2 (navigateMarkClose):    有道路时的标牌靠近导航
 *   - Phase 2 (navigateWhenNoRoad):    无道路时的门导航 / 标牌靠近导航
 *
 * GO/STOP 区分：标牌框内平均 H（色相）在 STOP 范围内 → isStop=true。
 * 非红色标牌（GO）的 markCloseToBottom 不触发 In→Stop。
 */

#include "elements.hpp"

#include "app/app_context.hpp"
#include "control/control.hpp"
#include "decision_config.hpp"
#include "element_shared.hpp"
#include "io/command_utils.hpp"
#include "io/comm_bridge.hpp"
#include "tasks/task_shared.hpp"
#include "perception/sideline.hpp"

namespace elements {
namespace go_and_stop {
namespace {

// ============================================================================
// 运行时状态（从 DecisionContext 迁移至此）
// ============================================================================
struct Runtime {
    // ---- go_and_stop 标牌检测 ----
    cv::Point topMid;
    bool valid = false;
    long long timestamp = 0;
    cv::Rect box;

    // ---- door 无道路导航 ----
    cv::Point doorNavBottomMid;
    bool doorNavValid = false;
    cv::Rect doorNavBox;

    // ---- 圈数计数 ----
    int doorPassCount = 0;             // 门经过次数（宽门消失防抖后 +1）
    DebounceCounter doorPassDebounce;    // 门消失防抖（防止检测闪烁误计数）
    DebounceCounter doorAppearDebounce;  // 门出现防抖（防止单帧误检触发导航）
    bool firstPeopleDone = false;        // 首次行人避障已完成标记（设置后才开始记录门）
    // ---- GO/STOP HSV 判定 ----
    bool isStop = false;               // HSV 判定结果：true=STOP（红色标牌），false=GO
    DebounceCounter stopHsvDebounce;   // STOP HSV 防抖确认

    // ---- 标牌靠近判定（两阶段：远→近） ----
    bool markWasFar = false;           // 标牌曾在远处出现过（dist > markFarDistance）
    bool markCloseToBottom = false;    // 远→近 完成后设为 true，供 In→Stop 判定
};

Runtime g;

// ============================================================================
// 内部配置（config.json 总开关 + 全部调参，仅本元素 cpp 可见）
// ============================================================================

struct Config {
    bool enable = false;
    int timeoutMs = 500;
    int mergePoints = 12;
    int lapCount = 1;
    int stopHLower = 0;
    int stopHUpper = 10;
    int stopMinArea = 3000;
    int stopConfirmFrames = 3;
    int markFarDistance = 100;
    int markNearDistance = 20;
    double doorNavLeftOffsetRatio = 0.0;
    int doorMinWidth = 200;
    int doorPassDebounceFrames = 3;
    int doorAppearDebounceFrames = 3;
    int speedLap2 = 900;
    float scoreThreshold = 0.0f;
    bool firstLapKeepLeftEnable = false;
    float firstLapOffsetRatio = 0.0f;
    bool firstLapCoinPickupEnable = false;
};

Config g_config;  // 内部配置单例，仅 loadConfig 写入、元素内部只读

}  // namespace

// ============================================================
// 配置加载
// ============================================================

void loadConfig(const nlohmann::json& gasJson)
{
    g_config.enable = gasJson.value("enable", g_config.enable);
    g_config.timeoutMs = std::max(100, gasJson.value("timeout_ms", g_config.timeoutMs));
    g_config.mergePoints = std::max(2, gasJson.value("merge_points", g_config.mergePoints));
    g_config.lapCount = std::max(1, gasJson.value("lap_count", g_config.lapCount));
    g_config.stopHLower = std::clamp(gasJson.value("stop_h_lower", g_config.stopHLower), 0, 180);
    g_config.stopHUpper = std::clamp(gasJson.value("stop_h_upper", g_config.stopHUpper), 0, 180);
    g_config.stopMinArea = std::max(1, gasJson.value("stop_min_area", g_config.stopMinArea));
    g_config.stopConfirmFrames = std::max(1, gasJson.value(
        "stop_confirm_frames", g_config.stopConfirmFrames));
    g_config.markFarDistance = std::max(1, gasJson.value(
        "mark_far_distance", g_config.markFarDistance));
    g_config.markNearDistance = std::max(1, gasJson.value(
        "mark_near_distance", g_config.markNearDistance));
    g_config.doorNavLeftOffsetRatio = std::clamp(
        gasJson.value("door_nav_left_offset_ratio", g_config.doorNavLeftOffsetRatio),
        0.0, 0.5);
    g_config.doorMinWidth = std::max(1, gasJson.value(
        "door_min_width", g_config.doorMinWidth));
    g_config.doorPassDebounceFrames = std::max(1, gasJson.value(
        "door_pass_debounce_frames", g_config.doorPassDebounceFrames));
    g_config.doorAppearDebounceFrames = std::max(1, gasJson.value(
        "door_appear_debounce_frames", g_config.doorAppearDebounceFrames));
    g_config.speedLap2 = gasJson.value("speed_lap2", g_config.speedLap2);

    // ===== 置信度阈值（独立于 YOLO 全局 conf_threshold） =====
    g_config.scoreThreshold = gasJson.value("score_threshold", g_config.scoreThreshold);

    // ===== 第一圈靠左行驶 =====
    g_config.firstLapKeepLeftEnable = gasJson.value(
        "first_lap_keep_left_enable", g_config.firstLapKeepLeftEnable);
    g_config.firstLapOffsetRatio = gasJson.value(
        "first_lap_offset_ratio", g_config.firstLapOffsetRatio);

    g_config.firstLapCoinPickupEnable = gasJson.value(
        "first_lap_coin_pickup_enable", g_config.firstLapCoinPickupEnable);
}

// ============================================================
// Phase 1 子流程
// ============================================================

/**
 * @brief Phase 1：go_and_stop 标牌检测 + door 检测 + 停车条件判定
 *
 * 由 decisionWorker 在每帧 YOLO 检测结果到达时调用（独立于 pathCache 匹配）。
 * 仅做标牌/door 检测和停车条件判定，不区分 GO/STOP（由 RacePhase 状态机负责）。
 *
 * @param detections YOLO 检测结果
 * @param nowMs 当前时间戳（毫秒）
 * @param imgHeight 图像高度
 */
void update(const std::vector<detect::Detection>& detections,
            long long nowMs, int imgHeight,
            const cv::Mat& originalImage,
            DecisionContext& ctx)
{
    const auto& cfg = g_config;
    if (!cfg.enable) {
        static bool s_restored = false;
        if (!s_restored) {
            g = Runtime{};
            coin::setEnable(true);
            car::setEnable(true);
            people::setEnable(true);
            s_restored = true;
        }
        return;
    }


    // ---- go_and_stop 标牌检测（scoreThreshold 独立于 YOLO 全局 conf_threshold） ----
    bool foundGoAndStop = false;
    for (const auto& det : detections) {
        if (det.class_name != "go_and_stop") continue;
        if (det.score < cfg.scoreThreshold) continue;
        if (det.box.y < 160 || det.box.height > 320) continue;
        const int cx = det.box.x + det.box.width / 2;
        g.topMid = cv::Point(cx, det.box.y);
        g.valid = true;
        g.timestamp = nowMs;
        g.box = det.box;
        foundGoAndStop = true;
        break;
    }
    if (!foundGoAndStop && g.valid) {
        if (nowMs - g.timestamp > cfg.timeoutMs) {
            g.valid = false;
        }
    }

    // ---- HSV 判定 GO/STOP（圈数达标 + 面积达标 + 首次确认前执行，后续帧 isStop 锁定跳过） ----
    if (foundGoAndStop && !g.isStop && !originalImage.empty()
        && g.doorPassCount >= cfg.lapCount - 1) {
        const int boxArea = g.box.width * g.box.height;
        if (boxArea >= cfg.stopMinArea) {
            // 提取标牌框区域 → 转 HSV → 计算平均 H（色相）
            cv::Mat roi = originalImage(g.box);
            cv::Mat hsv;
            cv::cvtColor(roi, hsv, cv::COLOR_BGR2HSV);
            cv::Scalar avgHsv = cv::mean(hsv);
            double avgH = avgHsv[0];

            // 色相环绕判定：lower > upper 表示跨越 0 两端（如红色 160~10）
            bool isStopFrame;
            if (cfg.stopHLower > cfg.stopHUpper) {
                isStopFrame = (avgH >= cfg.stopHLower || avgH <= cfg.stopHUpper);
            } else {
                isStopFrame = (avgH >= cfg.stopHLower && avgH <= cfg.stopHUpper);
            }

            g.stopHsvDebounce.setState(isStopFrame);
            if (g.stopHsvDebounce.tick(cfg.stopConfirmFrames)) {
                g.isStop = true;
                std::cout << "[GoAndStop] HSV STOP 判定: avgH=" << avgH
                          << " area=" << boxArea << std::endl;
            }
        }
    }

    // ---- 标牌靠近判定（仅 STOP 标牌，必须经历 远→近 过程，防止启动时标牌已在脚底误触发） ----
    if (g.valid && g.isStop) {
        const int boxBottom = g.box.y + g.box.height;
        const int distToBottom = imgHeight - boxBottom;

        // 阶段1 远：标牌在远处出现过 → 标记可信任（非启动瞬间出现）
        if (distToBottom > cfg.markFarDistance) {
            g.markWasFar = true;
        }

        // 阶段2 近：曾远 + 现近 → 触发靠近标志
        if (g.markWasFar && distToBottom < cfg.markNearDistance && !g.markCloseToBottom) {
            g.markCloseToBottom = true;
        }

        // 标牌重新回到远处 → 清除靠近标志（允许再次靠近触发）
        if (distToBottom > cfg.markFarDistance && g.markCloseToBottom) {
            g.markCloseToBottom = false;
        }
    } else if (g.markCloseToBottom || g.markWasFar) {
        // STOP 标牌消失或非 STOP 标牌 → 清除靠近标志和远标记
        g.markCloseToBottom = false;
        g.markWasFar = false;
    }

    // ---- door 检测（无道路导航用，统一逻辑不区分 GO/STOP，scoreThreshold 过滤低置信度） ----
    // 三态门检测：出现防抖 → 有效导航 → 消失防抖 → 计数清零
    bool foundDoor = false;
    for (const auto& det : detections) {
        if (det.class_name != "door") continue;
        if (det.score < cfg.scoreThreshold) continue;
        if (det.box.width < cfg.doorMinWidth) continue;
        const int cx = det.box.x + det.box.width / 2;
        const int bottomY = det.box.y + det.box.height;
        g.doorNavBottomMid = cv::Point(cx, bottomY);
        g.doorNavBox = det.box;
        foundDoor = true;
        break;
    }
    // 第一圈靠左行驶：第一扇门通过前，无其他元素控制偏移时保持靠左。
    // 仅当偏移与目标值不同时才设置，避免每帧无谓调用。
    // 放在 door 检测之后，确保 doorPassCount 为最新值。
    if (cfg.firstLapKeepLeftEnable && g.doorPassCount == 0) {
        const float target = cfg.firstLapOffsetRatio;
        if (std::abs(sideline::getOffsetRatio() - target) > 0.001f) {
            sideline::setOffsetRatio(target);
        }
    }
    if (cfg.firstLapCoinPickupEnable && g.doorPassCount == 0) {
        coin::setEnable(true);
    }

    if (foundDoor && !g.doorNavValid) {
        // 门检测到但尚未确认 → 出现防抖计数，连续 N 帧后确认有效
        g.doorAppearDebounce.setState(true);
        if (g.doorAppearDebounce.tick(cfg.doorAppearDebounceFrames)) {
            g.doorNavValid = true;
            g.doorPassDebounce.setState(false);     // 复位消失防抖
            std::cout << "[GoAndStop] 门出现防抖确认，开始导航" << std::endl;
        }
    } else if (foundDoor && g.doorNavValid) {
        // 门已确认且持续可见 → 维持消失防抖复位状态
        g.doorPassDebounce.setState(false);
    } else if (!foundDoor && g.doorNavValid) {
        // 门已确认后消失 → 启动消失防抖计数，连续 N 帧后确认经过
        g.doorPassDebounce.setState(true);
        if (g.doorPassDebounce.tick(cfg.doorPassDebounceFrames)) {
            // 首次行人避障完成前不记录门，避免门前/门后发车不一致
            if (g.firstPeopleDone) {
                ++g.doorPassCount;
                std::cout << "[GoAndStop] 门经过 #" << g.doorPassCount
                          << " (需 >= " << (cfg.lapCount - 1) << " 才启用STOP)" << std::endl;
                // 第一扇门通过：开启金币，关闭行人/车辆避障
                if (g.doorPassCount == 1) {
                    coin::setEnable(true);
                    car::setEnable(false);
                    people::setEnable(false);
                    // 切换运行时基础速度到第二圈速度
                    ctx.baseSpeed = cfg.speedLap2;
                    control::setSpeed(ctx.baseSpeed);
                    std::cout << "[GoAndStop] 第一扇门通过，基础速度切换: "
                              << cfg.speedLap2 << std::endl;
                }
            }
            g.doorNavValid = false;
        }
    } else {
        // 门不可见且尚未确认 → 复位出现防抖（防止断续检测累加计数）
        g.doorAppearDebounce.setState(false);
    }
}

// ============================================================
// Phase 2 子流程（通过 AppContext* 访问 sendQueue / decisionContext / isRunning）
// ============================================================

/**
 * @brief Phase 2：标牌靠近导航
 *
 * 只负责导航路径生成和发送，不负责退出程序（退出由 RacePhase 状态机在 task_decision 中处理）。
 * 标牌可见 + markCloseToBottom → 向标牌上边中点导航
 */
void navigateMarkClose(AppContext* ctx, const cv::Size& imgSize,
                       std::vector<cv::Point2f>& outputImgPath,
                       bool& hasPath)
{
    hasPath = false;
    const auto& cfg = g_config;
    if (!cfg.enable) return;

    // 标牌靠近导航：标牌可见 + 靠近判定 → 向标牌上边中点导航
    if (g.markCloseToBottom && g.valid) {
        makeLinearPath({static_cast<float>(g.topMid.x), static_cast<float>(imgSize.height)},
                                       {static_cast<float>(g.topMid.x), static_cast<float>(g.topMid.y)}, cfg.mergePoints, outputImgPath);
        computeOutputAndSend(ctx, imgSize, outputImgPath);
        hasPath = true;
    }
}

/**
 * @brief 无道路时的门/标牌导航
 *
 * 优先级：门 → 标牌靠近
 */
bool navigateWhenNoRoad(AppContext* ctx, const cv::Size& imgSize,
                        std::vector<cv::Point2f>& outputImgPath)
{
    const auto& cfg = g_config;
    if (!cfg.enable) return false;

    // 门存在 → 向门底边中点导航（左偏移）
    if (g.doorNavValid) {
        const int doorCx = g.doorNavBottomMid.x;
        const int doorWidth = g.doorNavBox.width;
        const double leftOffset = doorWidth * cfg.doorNavLeftOffsetRatio;
        const int cx = static_cast<int>(doorCx - leftOffset);
        makeLinearPath({static_cast<float>(cx), static_cast<float>(imgSize.height)},
                                    {static_cast<float>(cx), static_cast<float>(g.doorNavBottomMid.y)}, cfg.mergePoints, outputImgPath);
        computeOutputAndSend(ctx, imgSize, outputImgPath);
        return true;
    }

    // 标牌靠近 → 向标牌中心导航
    if (g.valid && g.markCloseToBottom) {
        const int cx = g.box.x + g.box.width / 2;
        const int cy = g.box.y + g.box.height / 2;
        makeLinearPath({static_cast<float>(cx), static_cast<float>(imgSize.height)},
                                    {static_cast<float>(cx), static_cast<float>(cy)}, cfg.mergePoints, outputImgPath);
        computeOutputAndSend(ctx, imgSize, outputImgPath);
        return true;
    }

    return false;
}

// ============================================================
// 状态查询
// ============================================================

/**
 * @brief 是否启用（config.json 总开关）
 *
 * 读取内部配置单例。
 *
 * @return true=启用
 */
bool isEnabled()
{
    return g_config.enable;
}

bool isMarkValid() { return g.valid; }
bool isMarkCloseToBottom() { return g.markCloseToBottom; }
bool isDoorValid() { return g.doorNavValid; }
bool isStop() { return g.isStop; }

void reset() {
    // 保留 firstPeopleDone 标记（首次行人完成是全局一次性事件，不随 Start→In 重置）
    const bool savedFirstPeopleDone = g.firstPeopleDone;
    g = Runtime{};
    g.firstPeopleDone = savedFirstPeopleDone;
}

void notifyFirstPeopleDone()
{
    g.firstPeopleDone = true;
    std::cout << "[GoAndStop] 首次行人避障完成，开始记录门" << std::endl;
}

}  // namespace go_and_stop
}  // namespace elements
