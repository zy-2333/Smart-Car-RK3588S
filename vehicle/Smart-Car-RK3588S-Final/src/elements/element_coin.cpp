/**
 * @file element_coin.cpp
 * @brief 金币拾取元素实现（近处 IPM sideline offset）
 *
 * 近处金币（距道路中线 enter/exit 双阈值滞回，IPM 空间）：
 *   Phase 1 (update): 收集金币 → IPM 变换 → 带符号距离 → 弧长排序双金币跟踪偏向
 *                     （nearest_arc）→ EMA 总偏移平滑 → sideline::setOffsetRatio()
 *   Phase 2:          无路径操作（偏移已通过 sideline 在提取中线时生效）
 *   无状态机，零延迟。仅 hasCoin + 丢失防抖。
 *
 * 双阈值滞回：新金币须进入 enter 范围才开始/切换跟踪；已跟踪金币在 exit 范围内
 * 即保留（exit >= enter），缓解阈值边缘金币反复跳变导致的丢帧与重新获取。
 *
 * 坐标空间：在 IPM 空间操作（通过 sideline::setOffsetRatio）。
 *
 * 归属体系：避障体系（体系A），与检查点体系（体系B）正交独立。
 */

#include "decision_config.hpp"
#include "elements.hpp"
#include "element_shared.hpp"
#include "perception/sideline.hpp"
#include "control/control.hpp"
#include "utils/first_order_lpf.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>

namespace elements {
namespace coin {
namespace {

// ============================================================
// 1. 类型定义
// ============================================================

/** @brief 金币运行时状态（全局单例 g_coin） */
struct CoinRuntime {
    // ---- 全局开关 ----
    bool pickupEnabled = false;                    // 金币拾取已启用

    // ---- 近处字段 ----
    bool hasCoin = false;                          // 当前是否有有效近处金币目标
    std::vector<cv::Point2f> coinPositionsImage;   // Phase 1 收集的原图空间金币坐标
    DebounceCounter coinLostDebounce;              // 近处金币丢失防抖

    // ---- 近处策略二：双金币跟踪与偏向 ----
    cv::Point2f coinPointA;                // 当前跟踪的第一金币 IPM 坐标
    bool nearTracking = false;                     // 是否正在跟踪某枚金币（丢失防抖期间保留，用于 exit 阈值）
    FirstOrderLpf<float> coinAOffsetFilter{0.5f};       // 第一金币 Offset 平滑滤波器
    FirstOrderLpf<float> coinBOffsetFilter{0.5f};       // 第二金币 Offset 平滑滤波器
    FirstOrderLpf<float> outputOffsetFilter{0.5f};      // 输出 Offset 平滑滤波器
    float biasTargetOffset = 0.0f;                 // 偏向目标 Offset
    float lastCoinOffset = 0.0f;

    // ---- 近处减速 ----
    bool nearSlowedDown = false;                   // 是否已进入减速状态
    int nearSavedSpeed = 0;                        // 进入减速前保存的原速度
    int targetSlowdownSpeed = 0;                   // 当前目标减速速度（金币切换时按切换跨度查表更新）

    // 吃金币范围
    float offsetMin = -999.0f;
    float offsetMax = 999.0f;

    /** @brief 所有状态重置 */
    void resetAllState() {
        hasCoin = false;
        coinPositionsImage.clear();
        coinLostDebounce.close();

        coinPointA = cv::Point2f();
        nearTracking = false;
        coinAOffsetFilter.reset();
        coinBOffsetFilter.reset();
        outputOffsetFilter.reset();
        biasTargetOffset = 0.0f;
        targetSlowdownSpeed = 0;

        if (nearSlowedDown) {
            control::setSpeed(nearSavedSpeed);
            nearSlowedDown = false;
        }
    }
};

CoinRuntime g_coin;

// ============================================================
// 1.5 内部配置（config.json 总开关 + 全部调参，仅本元素 cpp 可见）
// ============================================================

struct Config {
    bool enable = false;
    std::string coordCalcMode = "offset";
    bool nearPickupEnable = true;
    double pickupRadius = 30.0;
    double offsetEmaAlpha = 0.7;
    float nearMatchMaxDist = 30.0f;
    float nearSwitchThreshold = 20.0f;
    bool nearSlowdownEnable = true;
    float nearSlowdownArc = 0.0f;

    struct SlowdownSpeedEntry {
        float deltaMin = 0.0f;
        int   speed    = 0;
    };
    std::vector<SlowdownSpeedEntry> nearSlowdownSpeedTable;

    int nearSlowdownRecoveryMs = 0;
    int exitFrames = 10;
    double nearBottomPx = 0.0;
    double nearRoadIpmEnter = 55.0;
    double nearRoadIpmExit = 65.0;
    bool enableIPMDebug = false;
    int extremeCoinX = 50;
};

Config g_config;  // 内部配置单例，仅 loadConfig 写入、元素内部只读

// ============================================================
// 2. 几何/数学工具函数（纯计算，无副作用）
// ============================================================

static float coinCoordBottomOffset = 0.0f;
/** @brief 获取金币检测框底边中点（底边 Y 故意超出框底取地面接触点） */
static inline std::pair<float, int> getCoinCenter(const detect::Detection& det)
{
    const float cx = det.box.x + det.box.width * 0.5f;
    const int bottomY = static_cast<int>(det.box.y + det.box.height * (1.0f + coinCoordBottomOffset));
    return {cx, bottomY};
}

/**
 * @brief 计算金币沿道路折线的弧长距离（从车端到投影点的累计弧长）
 *
 * 策略二 "nearest_arc" 用此替代图像 Y 距离，更精确反映沿道路的实际距离。
 * 弧长越小 = 金币越靠近车。
 */
static float arcLengthAlongRoad(
    const cv::Point2f& coin,
    const std::vector<cv::Point2f>& ipmRoad)
{
    if (ipmRoad.size() < 2) return std::numeric_limits<float>::max();

    float bestDistSq = std::numeric_limits<float>::max();
    float bestArcLen = 0.0f;
    float cumulativeArc = 0.0f;

    for (size_t i = 0; i + 1 < ipmRoad.size(); ++i) {
        const cv::Point2f& a = ipmRoad[i];
        const cv::Point2f& b = ipmRoad[i + 1];

        const float segX = b.x - a.x;
        const float segY = b.y - a.y;
        const float segLenSq = segX * segX + segY * segY;
        if (segLenSq < 1e-9f) continue;
        const float segLen = std::sqrt(segLenSq);

        const float dx = coin.x - a.x;
        const float dy = coin.y - a.y;
        const float t = std::clamp((dx * segX + dy * segY) / segLenSq, 0.0f, 1.0f);

        const float projX = a.x + t * segX;
        const float projY = a.y + t * segY;
        const float distX = coin.x - projX;
        const float distY = coin.y - projY;
        const float distSq = distX * distX + distY * distY;

        if (distSq < bestDistSq) {
            bestDistSq = distSq;
            bestArcLen = cumulativeArc + t * segLen;
        }

        cumulativeArc += segLen;
    }

    return bestArcLen;
}

/**
 * @brief 按切换跨度 maxDelta 查表得到目标减速速度
 *
 * 表按 delta_min 升序排列，取满足 maxDelta >= delta_min 中 delta_min 最大的一档。
 * 表为空或所有档位都不满足（maxDelta < 最小 delta_min）时返回 0（不减速）。
 */
static int lookupSlowdownSpeed(float maxDelta, const Config& cfg)
{
    int speed = 0;
    for (const auto& entry : cfg.nearSlowdownSpeedTable) {
        if (maxDelta < entry.deltaMin) break;   // 升序，后续档位 delta_min 更大，均不满足
        speed = entry.speed;
    }
    return speed;
}

// ============================================================
// 3. 检测辅助函数
// ============================================================

/** @brief 收集金币候选（原图空间），做越界过滤 + 距离过滤 */
static void collectCoinCandidates(
    const std::vector<detect::Detection>& detections,
    const cv::Size& imgSize,
    double maxDistPx,
    std::vector<cv::Point2f>& outCoins)
{
    outCoins.clear();
    for (const auto& det : detections) {
        if (det.class_name != "coin") continue;
        const auto [cx, bottomY] = getCoinCenter(det);
        if (bottomY <= 0) continue;
        if (
            det.box.y < imgSize.height / 3.0
            || det.box.width > imgSize.width / 3.0
            || det.box.height > imgSize.height / 3.0
        ) continue;
        if (det.box.x < g_config.extremeCoinX
            || det.box.x + det.box.width > imgSize.width - g_config.extremeCoinX) {
            continue;
        }
        if (maxDistPx > 0.0) {
            const double distToBottom = static_cast<double>(imgSize.height) - static_cast<double>(bottomY);
            if (distToBottom >= maxDistPx) continue;
        }
        outCoins.emplace_back(cx, static_cast<float>(bottomY));
    }
}

// ============================================================
// 4. 调试可视化
// ============================================================

/** @brief IPM 空间调试可视化（cv::imshow 弹窗） */
static void drawIPMDebug(
    const std::vector<cv::Point2f>& ipmRoad,
    const std::vector<cv::Point2f>& roadCoins,
    const std::vector<cv::Point2f>& allCoinsIPM,
    double deltaOffset,
    const cv::Size& imgSize,
    const cv::Mat& originalImage,
    const cv::Mat& perspectiveMatrix)
{
    // 背景：原图逆透视变换到 IPM 坐标系
    cv::Mat canvas;
    if (!originalImage.empty() && !perspectiveMatrix.empty()) {
        cv::warpPerspective(originalImage, canvas, perspectiveMatrix, imgSize,
                            cv::INTER_LINEAR, cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));
    } else {
        canvas = cv::Mat(imgSize, CV_8UC3, cv::Scalar(240, 240, 240));
    }

    // 网格（仅灰底时绘制，IPM 实景图上不绘网格以免干扰）
    const bool useGrayBg = (originalImage.empty() || perspectiveMatrix.empty());
    if (useGrayBg) {
        const int gridStep = 50;
        for (int x = gridStep; x < imgSize.width; x += gridStep)
            cv::line(canvas, cv::Point(x, 0), cv::Point(x, imgSize.height), cv::Scalar(220, 220, 220), 1);
        for (int y = gridStep; y < imgSize.height; y += gridStep)
            cv::line(canvas, cv::Point(0, y), cv::Point(imgSize.width, y), cv::Scalar(220, 220, 220), 1);
    }

    // 道路中线（绿色）
    if (ipmRoad.size() >= 2) {
        for (size_t i = 0; i + 1 < ipmRoad.size(); ++i)
            cv::line(canvas,
                cv::Point(static_cast<int>(ipmRoad[i].x), static_cast<int>(ipmRoad[i].y)),
                cv::Point(static_cast<int>(ipmRoad[i + 1].x), static_cast<int>(ipmRoad[i + 1].y)),
                cv::Scalar(0, 180, 0), 2);
    }

    // 偏移后中线（蓝色虚线）
    if (ipmRoad.size() >= 2) {
        std::vector<cv::Point2f> offsetRoad = ipmRoad;
        sideline::applyOffsetPx(offsetRoad, ipmRoad, static_cast<float>(deltaOffset));
        for (size_t i = 0; i + 1 < offsetRoad.size(); ++i) {
            if (i % 4 < 2)
                cv::line(canvas,
                    cv::Point(static_cast<int>(offsetRoad[i].x), static_cast<int>(offsetRoad[i].y)),
                    cv::Point(static_cast<int>(offsetRoad[i + 1].x), static_cast<int>(offsetRoad[i + 1].y)),
                    cv::Scalar(200, 100, 0), 2);
        }
    }

    // 路外金币（红色叉）
    for (const auto& c : allCoinsIPM) {
        bool inRoad = false;
        for (const auto& rc : roadCoins)
            if (std::abs(c.x - rc.x) < 1e-4f && std::abs(c.y - rc.y) < 1e-4f) { inRoad = true; break; }
        if (!inRoad)
            cv::drawMarker(canvas, cv::Point(static_cast<int>(c.x), static_cast<int>(c.y)),
                           cv::Scalar(0, 0, 255), cv::MARKER_TILTED_CROSS, 8, 2);
    }

    // 路内金币（黄色圆 + 序号）
    for (size_t i = 0; i < roadCoins.size(); ++i) {
        const cv::Point pt(static_cast<int>(roadCoins[i].x), static_cast<int>(roadCoins[i].y));
        cv::circle(canvas, pt, 6, cv::Scalar(0, 220, 220), cv::FILLED);
        cv::circle(canvas, pt, 6, cv::Scalar(0, 160, 160), 1);
        cv::putText(canvas, std::to_string(i), cv::Point(pt.x + 8, pt.y + 4),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, cv::Scalar(255, 255, 255), 1);
    }

    // 车辆位置（蓝色三角）
    const cv::Point carPos(imgSize.width / 2, imgSize.height - 10);
    const cv::Point triPts[] = {
        cv::Point(carPos.x, carPos.y - 12),
        cv::Point(carPos.x - 8, carPos.y + 4),
        cv::Point(carPos.x + 8, carPos.y + 4)
    };
    cv::fillConvexPoly(canvas, triPts, 3, cv::Scalar(200, 80, 0));

    // 图例
    const cv::Scalar legendTextColor = useGrayBg ? cv::Scalar(40, 40, 40) : cv::Scalar(220, 220, 220);
    int legendY = imgSize.height - 120;
    auto legendItem = [&](const cv::Scalar& color, const std::string& text) {
        cv::line(canvas, cv::Point(10, legendY), cv::Point(40, legendY), color, 2);
        cv::putText(canvas, text, cv::Point(46, legendY + 5),
                    cv::FONT_HERSHEY_SIMPLEX, 0.4, legendTextColor, 1);
        legendY += 18;
    };
    cv::putText(canvas, "IPM Debug View (raw coords)",
                cv::Point(10, 18), cv::FONT_HERSHEY_SIMPLEX, 0.5, legendTextColor, 1);
    legendItem(cv::Scalar(0, 180, 0), "Road midline");
    legendItem(cv::Scalar(200, 100, 0), "Offset midline (dashed)");
    legendItem(cv::Scalar(0, 220, 220), "Coins in road");
    legendItem(cv::Scalar(0, 0, 255), "Coins out of road");
    legendItem(cv::Scalar(200, 80, 0), "Car position");

    cv::imshow("IPM Coin Debug", canvas);
    cv::waitKey(1);
}

// ============================================================
// 5. 跟踪判定与丢失处理辅助函数
// ============================================================

/**
 * @brief 判断某枚 IPM 金币是否为当前正在跟踪的目标（coinA）
 *
 * 条件：处于跟踪状态（nearTracking）且与上帧 coinA 的 IPM 距离 < nearMatchMaxDist。
 * 用途：1) IPM 路内过滤时跟踪中金币用 exit 阈值、新金币用 enter 阈值；
 *       2) coinA 匹配判定（继续跟踪 vs 切换新金币）。
 */
static bool isTrackedCoin(const cv::Point2f& coinIPM, float matchDistSq)
{
    if (!g_coin.nearTracking) return false;
    const float dx = coinIPM.x - g_coin.coinPointA.x;
    const float dy = coinIPM.y - g_coin.coinPointA.y;
    return (dx * dx + dy * dy) < matchDistSq;
}

/**
 * @brief 无有效近处金币时的丢失处理（丢失防抖 + 状态复位）
 *
 * 防抖期间保留跟踪状态（nearTracking / coinPointA / 平滑滤波器），
 * 使阈值边缘暂时越界（仍在 exit 范围内）的金币回落后能无缝恢复跟踪，不触发重新获取。
 * 防抖确认丢失后才复位偏移与跟踪状态，后续新金币按 enter 阈值重新获取。
 */
static void handleCoinLost(const Config& cfg, const DecisionInput& input)
{
    g_coin.coinLostDebounce.setState(true);
    if (g_coin.coinLostDebounce.tick(cfg.exitFrames)) {
        // 确认丢失 → 复位偏移与跟踪状态
        if (people::canCoinRecover()) {
            std::cout << "[coin] 变线：近处金币丢失，恢复" << std::endl;
            sideline::setOffsetRatio(0.5f, cfg.nearSlowdownRecoveryMs);
        }
        g_coin.nearTracking = false;
        g_coin.coinPointA = cv::Point2f();
        g_coin.biasTargetOffset = 0.0f;
        g_coin.coinAOffsetFilter.reset();
        g_coin.coinBOffsetFilter.reset();
    }
    g_coin.hasCoin = false;

    // 金币消失（吃完/丢失）→ 恢复保存的原速度。
    // 修复：若仍处于减速状态，须恢复速度，否则 nearSlowedDown 残留 true，
    //       速度停在目标减速速度。
    if (g_coin.nearSlowedDown) {
        g_coin.nearSlowedDown = false;
        if (!people::isDangerous() && !people::isGo()) {
            control::setSpeed(g_coin.nearSavedSpeed, cfg.nearSlowdownRecoveryMs);
        }
    }
}

}  // namespace

// ============================================================
// 6. 配置加载
// ============================================================

void loadConfig(const nlohmann::json& coinJson)
{
    g_config.enable = coinJson.value("enable", g_config.enable);
    g_config.exitFrames = coinJson.value("exit_frames", g_config.exitFrames);
    // 近处双阈值（enter=开始/切换跟踪判定，exit=取消跟踪判定，exit >= enter 构成滞回）
    g_config.nearRoadIpmEnter = coinJson.value("near_road_ipm_enter", g_config.nearRoadIpmEnter);
    g_config.nearRoadIpmExit = coinJson.value("near_road_ipm_exit", g_config.nearRoadIpmExit);
    g_config.enableIPMDebug = coinJson.value("enable_ipm_debug", g_config.enableIPMDebug);

    g_config.coordCalcMode = coinJson.value("coord_calc_mode", g_config.coordCalcMode);
    if (g_config.coordCalcMode == "offset") {
        coinCoordBottomOffset = 1.0f;
    } else {
        coinCoordBottomOffset = 0.0f;
    }

    // 近处
    g_config.nearPickupEnable = coinJson.value("near_pickup_enable", g_config.nearPickupEnable);
    g_config.nearBottomPx = coinJson.value("near_bottom_px", g_config.nearBottomPx);
    g_config.pickupRadius = coinJson.value("pickup_radius", g_config.pickupRadius);
    g_config.offsetEmaAlpha = coinJson.value("offset_ema_alpha", g_config.offsetEmaAlpha);
    g_coin.outputOffsetFilter.setAlpha(g_config.offsetEmaAlpha);
    g_config.nearMatchMaxDist = coinJson.value("near_match_max_dist", g_config.nearMatchMaxDist);
    g_config.nearSwitchThreshold = coinJson.value("near_switch_threshold", g_config.nearSwitchThreshold);
    g_config.nearSlowdownEnable = coinJson.value("near_slowdown_enable", g_config.nearSlowdownEnable);
    g_config.nearSlowdownArc = coinJson.value("near_slowdown_arc", g_config.nearSlowdownArc);
    // 减速速度阈值表：delta_min -> speed 分档（按 delta_min 升序，末档 delta_min 应为 0 兜底）
    g_config.nearSlowdownSpeedTable.clear();
    for (const auto& item : coinJson.value("near_slowdown_speed_table", nlohmann::json::array())) {
        g_config.nearSlowdownSpeedTable.push_back({
            item.value("delta_min", 0.0f),
            item.value("speed", 0)
        });
    }
    g_config.nearSlowdownRecoveryMs = coinJson.value("near_slowdown_recovery_ms", g_config.nearSlowdownRecoveryMs);
    g_config.extremeCoinX = coinJson.value("extreme_coin_x", g_config.extremeCoinX);
}

// ============================================================
// 7. Phase 1：检测驱动状态更新
// ============================================================

void update(const DecisionInput& input, DecisionContext& ctx)
{
    const auto& cfg = g_config;
    const cv::Size imgSize = input.originalImage.size();

    // 双层开关检查
    if (!cfg.enable || !g_coin.pickupEnabled
        || imgSize.width <= 0 || imgSize.height <= 0
        || car::isAvoid()
        || !people::canPickCoins()
    ) {
        // 被外部禁用时（如 sign 路牌识别），先清除减速标记，
        // 避免 resetAllState 内部调用 setSpeed 覆盖 sign 的停车速度
        g_coin.nearSlowedDown = false;
        g_coin.resetAllState();
        return;
    }

    // 收集金币候选（原图空间）
    std::vector<cv::Point2f> coinCandidates;
    coinCandidates.reserve(16);
    collectCoinCandidates(input.detections, imgSize, cfg.nearBottomPx, coinCandidates);

    // 获取 IPM 道路数据（优先复用 Phase 2 缓存）
    bool hasRoad = (input.srcPath.size() >= 2);
    std::vector<cv::Point2f> ipmRoadFallback;
    std::vector<cv::Point2f> coinsIPM;
    if (hasRoad) {
        if (!input.srcPathIPM.empty()) {
            ipmRoadFallback = input.srcPathIPM;
        } else {
            ipmRoadFallback = input.srcPath;
            cv::perspectiveTransform(ipmRoadFallback, ipmRoadFallback, *ctx.perspectiveMatrix);
        }
        if (!coinCandidates.empty()) {
            coinsIPM = coinCandidates;
            cv::perspectiveTransform(coinsIPM, coinsIPM, *ctx.perspectiveMatrix);
            if (cfg.coordCalcMode == "deep") {
                static const cv::Point2f imgBottomCenter(static_cast<float>(imgSize.width) * 0.5f, static_cast<float>(imgSize.height));
                for (auto& c : coinsIPM) {
                    c = imgBottomCenter + (c - imgBottomCenter) * (0.15f - 0.04065257909627079f) / 0.15f;
                }
            }
        }
    }
    const auto& ipmRoad = ipmRoadFallback;

    // ================================================================
    // 近处金币子系统
    // ================================================================
    if (!cfg.nearPickupEnable) { g_coin.hasCoin = false; g_coin.nearTracking = false; return; }

    // 无候选金币 / 无道路中线 → 丢失防抖（跟踪状态在防抖确认前保留）
    if (coinCandidates.empty() || !hasRoad) {
        handleCoinLost(cfg, input);
        return;
    }

    // IPM 距离过滤（enter/exit 双阈值滞回）
    //   非跟踪新金币：须进入 enter 范围才纳入 → 作为候选开始/切换跟踪
    //   当前跟踪目标：在 exit 范围内即保留 → 防阈值边缘跳变误丢
    const float roadWidth = sideline::getRoadWidth();
    const float center = roadWidth * 0.5f;
    const float matchDistSq = static_cast<float>(cfg.nearMatchMaxDist)
                            * static_cast<float>(cfg.nearMatchMaxDist);

    std::vector<float> coinsOffset;
    std::vector<cv::Point2f> coinsPos;
    coinsOffset.reserve(coinsIPM.size());
    coinsPos.reserve(coinsIPM.size());

    for (const auto& c : coinsIPM) {
        const float offset = input.sidelineOffset + signedDistanceToPolyline(c, ipmRoad);
        const bool tracked = isTrackedCoin(c, matchDistSq);   // 是否为当前跟踪目标
        const float half = tracked ? static_cast<float>(cfg.nearRoadIpmExit)
                                   : static_cast<float>(cfg.nearRoadIpmEnter);
        const float leftBound = std::max(center - half, g_coin.offsetMin);
        const float rightBound = std::min(center + half, g_coin.offsetMax);
        if (offset <= leftBound || offset >= rightBound) continue;
        coinsPos.push_back(c);
        coinsOffset.push_back(offset);
    }

    // 路内金币为空 → 丢失防抖（跟踪状态在防抖确认前保留）
    if (coinsPos.empty()) {
        handleCoinLost(cfg, input);
        return;
    }

    g_coin.coinLostDebounce.setState(false);

    // 计算 rawOffset（nearest_arc：双金币跟踪 + 偏向，沿道路弧长距离）
    const float R = static_cast<float>(cfg.pickupRadius);
    // 道路中线参照（无参照金币时的兜底目标）：offset 空间 0=左边缘、roadWidth=右边缘、中线=roadWidth/2
    const float centerlineOffset = center;

    // Step 1: 弧长排序取前两个
    std::vector<std::pair<float, int>> arcIndexed;
    arcIndexed.reserve(coinsPos.size());
    for (size_t i = 0; i < coinsPos.size(); ++i)
        arcIndexed.emplace_back(arcLengthAlongRoad(coinsPos[i], ipmRoad), static_cast<int>(i));
    std::sort(arcIndexed.begin(), arcIndexed.end(),
        [](const auto& a, const auto& b) { return a.first < b.first; });

    const int idxA = arcIndexed[0].second;
    const int idxB = (arcIndexed.size() >= 2) ? arcIndexed[1].second : -1;
    const float offsetA = coinsOffset[idxA];
    const cv::Point2f& pointA = coinsPos[idxA];
    const float arcA = arcIndexed[0].first;

    // Step 2: 匹配当前跟踪金币；切换时按切换跨度查表更新目标减速速度
    const bool matched = isTrackedCoin(pointA, matchDistSq);
    if (!matched) {
        // 金币切换（含首枚金币：从当前路径切换到金币）：
        //   delta1 = |当前coinA - 上一个参照|：有历史跟踪目标用其平滑偏移，
        //            首枚金币以当前偏移 input.sidelineOffset 为参照
        //   delta2 = |当前coinA - 下一个参照|：有第二枚金币用其偏移，
        //            无第二枚以道路中线 center 为参照
        //   切换跨度 = 两 delta 绝对值最大者，查表得到目标减速速度
        const float prevRef = g_coin.coinAOffsetFilter.hasState()
                              ? g_coin.coinAOffsetFilter.state() : input.sidelineOffset;
        const float nextRef = (idxB >= 0) ? coinsOffset[idxB] : centerlineOffset;
        const float maxDelta = std::max(std::abs(offsetA - prevRef),
                                        std::abs(offsetA - nextRef));
        g_coin.targetSlowdownSpeed = lookupSlowdownSpeed(maxDelta, cfg);

        g_coin.lastCoinOffset = prevRef;   // 供后续偏向计算判断目标横向跳变
        g_coin.coinAOffsetFilter.reset();
    } else {
        // 跟踪期间持续更新 B 金币位置
        if (idxB >= 0)
            g_coin.coinBOffsetFilter.filter(coinsOffset[idxB]);
        else {
            g_coin.coinBOffsetFilter.reset();
        }
    }

    // Step 3: 近处减速（触发条件沿用距离判断：最近金币弧长 < 阈值）
    // 目标速度来自金币切换时查表得到的 targetSlowdownSpeed
    const bool slowDownAllowed = cfg.nearSlowdownEnable
                                 && cfg.nearSlowdownArc > 0.0f
                                 && g_coin.targetSlowdownSpeed > 0;
    if (slowDownAllowed && arcA < cfg.nearSlowdownArc) {
        // 进入/保持减速：保存当前速度，降低速度吃金币
        if (!g_coin.nearSlowedDown) {
            g_coin.nearSavedSpeed = ctx.baseSpeed;
            g_coin.nearSlowedDown = true;

            if (!people::isDangerous() && !people::isGo()) {
                control::setSpeed(g_coin.targetSlowdownSpeed);
            }
        }
    } else if (g_coin.nearSlowedDown) {
        // 退出减速范围 / 减速被禁用 → 平滑恢复到保存速度
        g_coin.nearSlowedDown = false;
        if (!people::isDangerous() && !people::isGo()) {
            control::setSpeed(g_coin.nearSavedSpeed, cfg.nearSlowdownRecoveryMs);
        }
    }

    // Step 4: 偏向计算
    const float delta = std::abs(offsetA - g_coin.lastCoinOffset);
    if (g_coin.coinAOffsetFilter.hasState() && delta > cfg.nearSwitchThreshold) {
        // 路线变化量大，则路线偏向远处，转向更猛
        g_coin.biasTargetOffset = g_coin.lastCoinOffset > offsetA ? offsetA - R : offsetA + R;
        g_coin.coinBOffsetFilter.reset();
    } else if (idxB >= 0) {
        // 路线变化小，则偏向下一个金币
        g_coin.biasTargetOffset = g_coin.coinBOffsetFilter.filter(coinsOffset[idxB]);
    } else {
        // 没有下一个金币以中线作为下一个偏向目标
        g_coin.coinBOffsetFilter.reset();
        g_coin.biasTargetOffset = centerlineOffset;
    }

    g_coin.coinPointA = pointA;
    g_coin.nearTracking = true;   // 本帧确认有有效跟踪目标（后续帧按 exit 阈值保留）

    // Step 5: 平滑滤波
    g_coin.coinAOffsetFilter.filter(offsetA);

    // Step 6: 偏向 + 拾取约束
    float rawOffset = std::clamp(g_coin.biasTargetOffset, offsetA - R, offsetA + R);
    if (roadWidth > 0.0f) {
        const float newOffset = g_coin.outputOffsetFilter.filter(rawOffset);
        const float humanComputedOffsetRatio = people::computeOffsetRatio(input, newOffset / roadWidth);
        sideline::setOffsetRatio(humanComputedOffsetRatio);
    }

    g_coin.hasCoin = true;

    if (cfg.enableIPMDebug)
        drawIPMDebug(ipmRoad, coinsPos, coinsIPM, (rawOffset - input.sidelineOffset), imgSize,
                     input.originalImage,
                     ctx.perspectiveMatrix ? *ctx.perspectiveMatrix : cv::Mat());
}

// ============================================================
// 8. 公共接口
// ============================================================

bool isActive()
{
    return g_coin.hasCoin;
}

/**
 * @brief 是否启用（统一元素接口 isEnabled）
 *
 * 读取内部配置的 config.json 总开关，供调度层判定。
 *
 * @return true=启用
 */
bool isEnabled()
{
    return g_config.enable;
}

bool isTracking()
{
    return g_coin.nearTracking;
}

double distancePx() { return 0.0; }

// -- 状态管理 --
void setEnable(bool enable)
{
    if (g_coin.pickupEnabled != enable) {
        g_coin.pickupEnabled = enable;
        std::cout << "[coin] 金币拾取 " << (enable ? "启用" : "禁用") << std::endl;
    }
}

void setOffsetRange(float minOffsetRatio, float maxOffsetRatio)
{
    g_coin.offsetMin = minOffsetRatio * sideline::getRoadWidth();
    g_coin.offsetMax = maxOffsetRatio * sideline::getRoadWidth();
}
void resetOffsetRange()
{
    g_coin.offsetMin = -999.0f;
    g_coin.offsetMax = 999.0f;
}

std::string debugText()
{
    char buf[128];
    std::snprintf(buf, sizeof(buf), "Tracking: %s, A: %.2f, BiasTarget: %.2f, Range: [%.2f, %.2f]",
                  g_coin.nearTracking ? "True" : "False",
                  g_coin.coinAOffsetFilter.hasState() ? g_coin.coinAOffsetFilter.state() : 0.0f,
                  g_coin.biasTargetOffset,
                  g_coin.offsetMin,
                  g_coin.offsetMax);
    return std::string(buf);
}

bool shouldMakeLine(long long ts)
{
    return coin::isTracking() && car::isIdle() && people::isIdle() && sign::isIdle() && car::isAfterAvoidWindow(ts);
}

bool makeLine(std::vector<cv::Point2f>& outputImgPath, const DecisionContext& ctx)
{
    if (!g_coin.hasCoin || !g_coin.nearTracking) return false;

    const std::vector<cv::Point2f> coinsIPM = {g_coin.coinPointA};
    std::vector<cv::Point2f> coinsImg;
    cv::perspectiveTransform(coinsIPM, coinsImg, *ctx.perspectiveMatrixInv);

    makeLinearPath(coinsImg[0], cv::Point2f(coinsImg[0].x, 639), 10, outputImgPath);

    return true;
}

}  // namespace coin
}  // namespace elements
