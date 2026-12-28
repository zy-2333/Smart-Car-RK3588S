/**
 * @brief 行人避障模块（五阶段状态机）
 *
 * Idle → Prepare → Danger → Stop → Go → Idle
 *
 *   Idle:    正常巡线（base_speed），无行人或距离 > prepare_distance_px
 *   Prepare: 切左线准备，不改变速度。行人进入 prepare_distance_px 时触发
 *   Danger:  方向判定 + 避障决策。需避让时以 danger_speed 蠕行接近
 *   Stop:    保持车距。距离 > stop_distance_px 时以 stop_speed 前进逼近，
 *            距离 < back_distance_px 时以 stop_speed 后退，安全窗口内完全停车
 *   Go:      准备越过行人，速度 = go_speed。不管是否看到行人
 *            消失确认后，需在 Go 停留超过最小时长(go_min_duration_ms)，
 *            才启动平滑切回中线回到 Idle（防止行人短暂离开视野导致过早回中）
 *
 * 防抖机制：
 *   - 行人出现：appearDebounce 连续 N 帧确认后才进入 Prepare/Danger
 *   - 行人消失：disappearDebounce 连续 N 帧确认后才进入 Idle（Go→Idle 平滑回中）
 *   - 双防抖器互斥，保证状态切换稳定
 *
 * 约束：
 *   - 禁止 Idle→Go 直达（必须经过 Prepare→Danger 统一评估）
 *   - 禁止 Stop→Idle 直达（必须经过 Go 完整链条）
 *   - Danger 消失也走 Danger→Go→Idle
 *   - 所有出现/消失均经防抖确认
 */

#include "elements.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

#include "control/control.hpp"
#include "decision_config.hpp"
#include "element_shared.hpp"
#include "perception/sideline.hpp"
#include "utils/time_counter.hpp"

namespace elements {
namespace people {
namespace {

// ============================================================================
// 五阶段状态机枚举
// ============================================================================
enum class Phase { Idle, Prepare, Danger, Stop, Go };

/**
 * @brief 阶段名称转字符串（调试用）
 */
const char* phaseName(Phase p)
{
    switch (p) {
        case Phase::Idle:    return "Idle";
        case Phase::Prepare: return "Prepare";
        case Phase::Danger:  return "Danger";
        case Phase::Stop:    return "Stop";
        case Phase::Go:      return "Go";
    }
    return "?";
}

// ============================================================================
// 运行时状态（全局单例，跨帧保持，仅在 decisionWorker 线程中访问）
// ============================================================================

enum class PeopleSide {
    None, Left, Right, Center
};

struct PeopleRuntime {
    // ---- 运行时开关 ----
    bool avoidanceEnabled = true;          // 避障运行时开关（第一扇门后 setEnable(false) 关闭）

    // ---- 当前阶段 ----
    Phase phase = Phase::Idle;

    // ---- 原始检测状态（每帧计算，未经防抖）----
    bool rawHasPerson = false;           // 原始 hasPerson（检测到行人且距离 <= prepareDistancePx）
    bool rawPersonBlocking = false;      // 原始阻挡判定（行人在路径上 或 在左侧）

    // ---- 防抖确认状态（互斥，由防抖器 tick 返回 true 时设置）----
    bool appearConfirmed = false;        // 行人出现已确认
    bool disappearConfirmed = false;     // 行人消失已确认
    bool disappearWaited = false;

    // ---- 行人检测数据 ----
    bool detected = false;
    cv::Rect currentBox;
    cv::Rect lastBox;                    // 最近一次检测框（用于 IoU 跨帧匹配）
    long long lastDecisionTimestampMs = 0; // 上一帧决策时间戳（nowTimestampMs，计算帧间隔用，动态匹配距离依赖）
    bool isSamePerson = false;           // 当前帧检测的行人是否与上一帧为同一人
    double lastDistancePx = 9999.0;      // 最近一次检测到的行人距离（像素）
    double personToPathDistPx = 0.0;     // 行人到底部采样中线的带符号距离（正=右侧，负=左侧）
    double prevPersonToPathDistPx = 0.0; // 上一帧 personToPathDistPx，用于 Stop 阶段判定行走方向

    PeopleSide side = PeopleSide::None;          // 行人相对路径位置（左/右/中）
    PeopleSide disappearSide = PeopleSide::None;   // 行人消失时的相对路径位置（左/右/中）

    // ---- 严格模式（唯一模式）：本次遭遇是否已见过行人阻挡 ----
    bool wasBlocked = false;    // 严格模式（唯一模式）下，Danger/Stop 阶段至少一次 personBlocking=true 后才允许 →Go

    // ---- Prepare 结束时锁定的偏移比例，后续 Danger/Stop/Go 阶段不再变动 ----
    float evadeOffset = 0.1f;            // 默认偏左，Prepare 阶段动态跟随车辆，离开时锁定

    // ---- 防抖器 ----
    // appearDebounce: 初始 false（未检测到行人），检测到时 false→true 开始计数
    DebounceCounter appearDebounce{false};
    // disappearDebounce: 初始 true（未检测到行人），防止程序启动时误触发
    DebounceCounter disappearDebounce{true};

    // ---- Danger/Stop 阶段 blocking 防抖（双向：blocking↔非blocking 均需稳定 N 帧确认） ----
    DebounceCounter blockInDangerDebounce{false};
    DebounceCounter noBlockInDangerDebounce{true};
    bool blockConfirmed = false;

    // ---- Stop 阶段穿越+反向行走防抖 ----
    DebounceCounter stopCrossDebounce{false};

    // ---- 速度去重（防止每帧重复调用 control::setSpeed）----
    double currentSetSpeed = -1.0;

    // ---- Go 阶段最小时长 ----
    // 进入 Go 的时间戳（ms），用于判定是否已停留超过最小时长才允许切回 Idle
    long long goEnterTimestampMs = 0;

    long long restopTimestampMs = 0;   // Danger阶段行人消失后，若在此时长内又出现新行人，停止的最小时长，防止频繁停车

    int count = 0;

    // ---- 金币偏移窗口过滤（dangerous 期间防金币抖动） ----
    // 收集 dangerous 期间金币设置的偏移样本（时间戳ms, 偏移比例），
    // 用于判定窗口内跨度与平均值，防止金币抖动频繁触发阻挡重置。
    std::vector<std::pair<long long, float>> coinOffsetWindow;

    double disappearDistancePx = 9999.0; // 行人消失时的距离（用于 Stop 阶段判定行走方向）

    TimeCounter disappearWaitedCounter; // 行人消失后等待计时器（用于 Stop 阶段判定行走方向）

    bool disappearBacking = false;
    bool disappearBackWaiting = false;
    TimeCounter changeLineDisappearDangerCounter;
    TimeCounter changeLineDisappearBackCounter;
    TimeCounter changeLineDisappearBackWaitCounter;
    TimeCounter goBeforeChangeLineCounter;

    // ---- 慢速行人判定 ----
    TimeCounter slowOnPathCounter;  // 连续在路径上(personOnPath)计时器，离开路径清零
    bool isSlowPerson = false;      // 本次遭遇是否已判定为慢速行人（锁定至本次遭遇结束）

    // ---- 岔路计数 ----
    // 下一个岔路在 forkPersonIndices 中的序号（从 0 开始）。
    // sign 每次经过岔路（onForkTurn：左转 false / 右转 true）都 +1 推进，
    // 保证岔路序号与列表索引一一对应；仅右转时用
    // forkPersonIndices[forkIndex] 重置 count，左转不重置。
    int forkIndex = 0;

    TimeCounter dangerAppearMinCounter;

};

PeopleRuntime g_rt;

// ============================================================================
// 内部配置（config.json 总开关 + 全部调参，仅本元素 cpp 可见）
// ============================================================================

struct Config {
    bool enable = false;
    float fuckDistancePx = 100.0;          // 极近距离，行人距离<此值(px)时，直接冲
    double prepareDistancePx = 280.0;
    double dangerDistancePx  = 220.0;
    double stopDistancePx    = 55.0;
    double blockRatio = 1.0;
    float blockResetDeltaOffset = 0.2f;
    float sideBlockPathOffset = 0.2f;
    double ignoreRatio = 2.0;
    double ignoreDistancePx = 150.0;
    double crossRatioOtherSide = 0.5;
    double crossRatioEvadeSide = 1.0;
    int appearDebounceFrames = 3;
    int disappearDebounceFrames = 5;
    // 跨帧匹配距离（随帧间隔与行人距离动态插值，见 calcMatchDistance）：
    // 帧间隔 40ms 基准下，行人距离 240px / 0px 时的匹配距离端点，之间线性插值；
    // 帧间隔 0ms 时匹配距离 0，按帧间隔线性插值；超出锚点范围继续线性外推。
    double matchDistAt240Px = 100.0;  // 帧间隔40ms、行人距离240px时的匹配距离
    double matchDistAt0Px   = 150.0;  // 帧间隔40ms、行人距离0px时的匹配距离
    int matchTrueMs = 1000;           // go后此时长内行人放宽匹配
    double matchTrueDistancePx = 200; // go后此距离内行人直接
    float scoreThreshold = 0.0f;
    int returnToCenterMs = 300;
    int dangerSpeed = 60;
    int goSpeed = 60;
    int disappearGoSpeed = 1200;
    int goMinDurationMs = 800;   // Go 阶段最小时长(ms)，超过后才能因行人消失切回 Idle
    int goSpeedDownMs = 500;
    float goCoinPickupDelta = 0.2f; // Go 阶段金币拾取钳位到躲避时的路线附近，防止大幅转向
    int restopMinMs = 500; // Danger阶段行人消失后，若在此时长内又出现新行人，停止的最小时长，防止频繁停车
    int disappearStopWaitedMaxMs = 3000; // Danger阶段行人消失后，若在此时长内又出现新行人，且上次停车已等待过，则直接进入Go。防止频繁停车。
    double frontDistancePx = 195.0; // Stop阶段保持车距窗口上界：行人距离>此值时以stop_speed前进逼近，距离<=此值且>=back_distance_px时停车。应<=danger_distance_px。推荐40~80
    double backDistancePx = 30.0;
    int stopSpeed = 0;
    std::string dangerDisappearGoDir = "none"; // left/right/none/both
    double dangerDisappearGoDistance = 200.0;
    float disappearGoOffsetRatio = 0.1f;
    int stopCrossDebounceFrames = 5;
    int blockInDangerDebounceFrames = 3;
    float evadeOffsetRatio = 0.1f;
    int coinOffsetWindowMs = 500;    // 金币偏移窗口时长(ms)：收集该时间窗内的金币偏移样本
    float coinOffsetMaxSpan = 0.1f;  // 窗口内偏移跨度上限：跨度超过此值视为抖动，拒绝应用
    bool debugLog         = false;
    int  debugLogInterval = 1;
    int changeLineDisappearDangerMs = 1500;
    int changeLineDisappearBackMs = 500;
    int changeLineDisappearBackWaitMs = 1000;
    int goBeforeChangeLineMinMs = 500;
    int slowPersonOnPathMs = 300;
    bool slowEnable = true;
    bool slowFallbackEnable = false;  // 慢速兜底开关：开启且未出列表范围时本次快速/慢速直接读列表
    std::vector<int> slowFallback;    // 慢速兜底列表：0=快速，1=慢速；索引=第 count-1 次避障
    std::vector<int> forkPersonIndices;
    int dangerAppearMinMs = 500;
};

Config g_config;  // 内部配置单例，仅 loadConfig 写入、元素内部只读
// 慢速方案配置单例：加载时先用普通参数完整初始化，
// 再被 slow_params 中"包含的参数"覆盖（未包含的参数沿用普通方案）
Config g_slowConfig;

// ============================================================================
// 内部辅助函数
// ============================================================================

/**
 * @brief 从 JSON 对象按 key 加载参数到指定配置（未包含的 key 保持 cfg 原值）
 *
 * 普通方案与慢速方案共用本函数：
 *   - 普通方案：传入完整 people 配置对象，加载全部参数；
 *   - 慢速方案：传入 slow_params 子对象，仅覆盖其中包含的参数（不全量配置），
 *     未包含的参数保持 cfg 原值（即普通方案的参数值）。
 * 每个方案独立完成 back_distance 对 stop_distance 的钳制。
 *
 * @param cfg 目标配置（未配置的 key 保持原值）
 * @param j   JSON 配置对象
 */
void applyParams(Config& cfg, const nlohmann::json& j)
{
    // ===== 距离阈值（三层嵌套：prepare > danger > stop）=====
    cfg.fuckDistancePx = j.value(
        "fuck_distance_px", cfg.fuckDistancePx);
    cfg.prepareDistancePx = j.value(
        "prepare_distance_px", cfg.prepareDistancePx);
    cfg.dangerDistancePx = j.value(
        "danger_distance_px", cfg.dangerDistancePx);
    cfg.stopDistancePx = j.value(
        "stop_distance_px", cfg.stopDistancePx);

    // ===== 行人阻挡判定 =====
    cfg.blockRatio = j.value("block_ratio", cfg.blockRatio);
    cfg.blockResetDeltaOffset = j.value(
        "block_reset_delta_offset", cfg.blockResetDeltaOffset);
    cfg.sideBlockPathOffset = j.value(
        "side_block_path_offset", cfg.sideBlockPathOffset);
    cfg.ignoreRatio = j.value("ignore_ratio", cfg.ignoreRatio);
    cfg.ignoreDistancePx = j.value(
        "ignore_distance_px", cfg.ignoreDistancePx);

    // ===== 金币偏移窗口过滤（dangerous 期间防金币抖动） =====
    // 窗口时长至少 1ms，避免窗口恒空导致过滤失效
    cfg.coinOffsetWindowMs = std::max(1,
        j.value("coin_offset_window_ms", cfg.coinOffsetWindowMs));
    cfg.coinOffsetMaxSpan = j.value(
        "coin_offset_max_span", cfg.coinOffsetMaxSpan);

    // ===== 防抖确认 =====
    cfg.appearDebounceFrames = j.value(
        "appear_debounce_frames", cfg.appearDebounceFrames);
    cfg.disappearDebounceFrames = j.value(
        "disappear_debounce_frames", cfg.disappearDebounceFrames);

    // ===== 行人跨帧匹配（动态插值端点，随帧间隔与行人距离变化） =====
    cfg.matchDistAt240Px = j.value(
        "match_dist_at_240px", cfg.matchDistAt240Px);
    cfg.matchDistAt0Px = j.value(
        "match_dist_at_0px", cfg.matchDistAt0Px);

    // ===== 行人置信度阈值（独立于 YOLO 全局 conf_threshold） =====
    cfg.scoreThreshold = j.value(
        "score_threshold", cfg.scoreThreshold);

    // ===== 切回中线平滑过渡 =====
    // 消失确认后调用 sideline::setOffsetRatio(0.5f, returnToCenterMs) 平滑回中
    cfg.returnToCenterMs = j.value(
        "return_to_center_ms", cfg.returnToCenterMs);

    // ===== 速度配置 =====
    cfg.dangerSpeed = j.value("danger_speed", cfg.dangerSpeed);
    cfg.goSpeed     = j.value("go_speed",     cfg.goSpeed);
    cfg.disappearGoSpeed = j.value(
        "disappear_go_speed", cfg.disappearGoSpeed);

    // ===== Go 阶段最小时长 =====
    cfg.goMinDurationMs = j.value(
        "go_min_duration_ms", cfg.goMinDurationMs);

    cfg.goCoinPickupDelta = j.value(
        "go_coin_pickup_delta", cfg.goCoinPickupDelta);

    cfg.restopMinMs = j.value(
        "restop_min_ms", cfg.restopMinMs);

    cfg.disappearStopWaitedMaxMs = j.value(
        "disappear_stop_waited_max_ms", cfg.disappearStopWaitedMaxMs);

    // ===== Stop 阶段保持车距（停走控制） =====
    cfg.backDistancePx = j.value(
        "back_distance_px", cfg.backDistancePx);
    cfg.frontDistancePx = j.value(
        "front_distance_px", cfg.frontDistancePx);
    cfg.stopSpeed = j.value(
        "stop_speed", cfg.stopSpeed);
    // back_distance 必须小于 stop_distance，保证 [back, stop] 安全窗口至少 1px 宽
    cfg.frontDistancePx = std::min(
        cfg.frontDistancePx,
        std::max(0.0, cfg.stopDistancePx - 1.0));
    cfg.backDistancePx = std::min(
        cfg.backDistancePx,
        std::max(0.0, cfg.stopDistancePx - 1.0));

    // ===== Danger 消失直通 Go 开关（严格模式专属） =====
    cfg.dangerDisappearGoDir = j.value(
        "danger_disappear_go_dir", cfg.dangerDisappearGoDir);
    cfg.dangerDisappearGoDistance = j.value(
        "danger_disappear_go_distance", cfg.dangerDisappearGoDistance);
    cfg.disappearGoOffsetRatio = j.value(
        "disappear_go_offset_ratio", cfg.disappearGoOffsetRatio);

    // ===== Stop 阶段穿越+反向行走判定 =====
    cfg.crossRatioOtherSide = j.value(
        "cross_ratio_other_side", cfg.crossRatioOtherSide);
    cfg.crossRatioEvadeSide = j.value(
        "cross_ratio_evade_side", cfg.crossRatioEvadeSide);
    cfg.stopCrossDebounceFrames = j.value(
        "stop_cross_debounce_frames", cfg.stopCrossDebounceFrames);

    // ===== Danger/Stop 阶段 blocking 防抖 =====
    cfg.blockInDangerDebounceFrames = j.value(
        "block_in_danger_debounce_frames", cfg.blockInDangerDebounceFrames);

    // ===== 避障偏移比例 =====
    // 默认偏左避让：offset = evadeOffsetRatio（贴近左边缘）
    cfg.evadeOffsetRatio = j.value("evade_offset_ratio",
        cfg.evadeOffsetRatio);

    // ===== 慢速行人判定阈值 =====
    // 至少 1ms，避免阈值恒为 0 导致启动即判定
    cfg.slowPersonOnPathMs = std::max(1,
        j.value("slow_person_on_path_ms", cfg.slowPersonOnPathMs));

    cfg.changeLineDisappearDangerMs = j.value("change_line_disappear_danger_ms",
        cfg.changeLineDisappearDangerMs);
    cfg.changeLineDisappearBackMs = j.value("change_line_disappear_back_ms",
        cfg.changeLineDisappearBackMs);
    cfg.changeLineDisappearBackWaitMs = j.value("change_line_disappear_back_wait_ms",
        cfg.changeLineDisappearBackWaitMs);

    cfg.dangerAppearMinMs = j.value("danger_appear_min_ms",
        cfg.dangerAppearMinMs);
}

/**
 * @brief 设置基础速度（仅在速度值变化时调用 control::setSpeed）
 *
 * control::setSpeed() 内部会触发 updatePdParams() 做 PD 参数匹配，
 * 每帧重复调用会浪费资源，因此仅在速度实际变化时才调用。
 *
 * @param speed 目标速度
 */
void setSpeedIfChanged(double speed)
{
    if (speed != g_rt.currentSetSpeed) {
        control::setSpeed(speed);
        g_rt.currentSetSpeed = speed;
    }
}

/**
 * @brief 计算锁定车当前位置的目标偏移比例（抑制摆头）
 *
 * 看到行人后不再简单锁定当前 offset 比例（道路弯曲/移动时固定比例仍会摆头），
 * 而是将 PD 参考点（图像中心线 nearRate 高度处）变换到 IPM 空间，
 * 计算该点到当前道路中线的带符号距离，叠加当前偏移得到"参考点在道路 offset 空间的坐标"，
 * 使中线通过车当前位置，抑制摆头。结果钳位到道路区域 [0, 1]。
 *
 * @param input    决策输入（含 srcPathIPM / sidelineOffset / originalImage）
 * @param ctx      决策上下文（含 perspectiveMatrix）
 * @param fallback 计算失败时回退的偏移比例（无道路/无透视矩阵时）
 * @return 目标偏移比例（∈ [0, 1]）
 */
float computeHoldOffsetRatio(const DecisionInput& input,
                             const DecisionContext& ctx,
                             float fallback)
{
    // 需要 IPM 道路中线（>=2 点）和正向透视矩阵，缺一无法计算 → 回退原锁定逻辑
    if (input.srcPathIPM.size() < 2
        || ctx.perspectiveMatrix == nullptr
        || ctx.perspectiveMatrix->empty()) {
        return fallback;
    }

    const cv::Size imgSize = input.originalImage.size();
    if (imgSize.width <= 0 || imgSize.height <= 0) {
        return fallback;
    }

    // 参考点：图像中心线上 nearRate 高度处（PD 近处采样点对准的目标位置）
    const float refRatio = static_cast<float>(control::getNearRate());
    const std::vector<cv::Point2f> refImg{ cv::Point2f(
        static_cast<float>(imgSize.width) * 0.5f,
        static_cast<float>(imgSize.height) * refRatio) };

    // 正向透视变换：原图 → 标准 IPM 坐标（与 srcPathIPM 同空间）
    std::vector<cv::Point2f> refIPM;
    cv::perspectiveTransform(refImg, refIPM, *ctx.perspectiveMatrix);

    // 参考点到当前道路中线的带符号距离（正=右，负=左）
    const float d = signedDistanceToPolyline(refIPM[0], input.srcPathIPM);

    // 目标偏移（offset 空间：0=左边缘，road_width=右边缘），钳位到道路区域内
    const float roadWidth = sideline::getRoadWidth();
    if (roadWidth < 1e-6f) {
        return fallback;
    }
    const float targetOffsetPx = input.sidelineOffset + d;
    return std::clamp(targetOffsetPx / roadWidth, 0.0f, 1.0f);
}

// ============================================================================
// 行人跨帧匹配距离 —— 随帧间隔与行人距离动态线性插值
// ============================================================================
// 背景：单一固定匹配阈值无法适配不同帧率与不同距离：
//   - 帧间隔越大（帧率越低），行人两帧间位移越大，匹配距离应越大；
//   - 行人越近（透视放大），两帧间位移越大，匹配距离应越大。
// 规则（两次线性插值，超出锚点范围继续线性外推）：
//   ① 行人距离维度（帧间隔 40ms 基准）：
//      distance=0px   → matchDistAt0Px
//      distance=240px → matchDistAt240Px
//      之间线性插值，>240px 继续外推
//   ② 帧间隔维度：
//      interval=0ms   → 0（同一时刻位置应完全重合）
//      interval=40ms  → ①的结果
//      之间线性插值，>40ms 继续外推

// 插值锚点（40ms 对应 25 帧/秒）
constexpr double kMatchFrameIntervalMs = 40.0;    // 帧间隔锚点(ms)
constexpr double kMatchDistanceAnchorPx = 240.0;  // 行人距离锚点(px)

/**
 * @brief 计算动态跨帧匹配距离（像素）
 *
 * 匹配距离随帧间隔与行人距离线性插值（含外推）：
 *   帧间隔 0ms → 0；行人距离 0px ↔ 240px 之间线性；两维度相乘合成。
 *
 * @param cfg 行人配置（含两个距离端点）
 * @param frameIntervalMs 相邻检测帧时间间隔(ms)
 * @param personDistancePx 当前行人距离(px，= 图像高度 - 行人底部Y)
 * @return 匹配像素距离上限
 */
double calcMatchDistance(const Config& cfg, double frameIntervalMs, double personDistancePx)
{
    // ① 按行人距离线性插值（帧间隔 40ms 基准）：
    //    距离 0px → matchDistAt0Px，距离 240px → matchDistAt240Px，超出继续外推
    const double matchAt40ms = cfg.matchDistAt0Px
        + (cfg.matchDistAt240Px - cfg.matchDistAt0Px)
            * (personDistancePx / kMatchDistanceAnchorPx);
    // ② 按帧间隔线性插值：0ms → 0，40ms → ①的结果，超出继续外推
    return std::clamp(matchAt40ms * (frameIntervalMs / kMatchFrameIntervalMs), 50.0, 9999.0);
}

/**
 * @brief 从检测结果中查找最近的行人
 *
 * 策略：始终选取底部 Y 坐标最大的行人（距离车身最近）。
 * 身份判定由调用方在计算动态匹配距离后另行调用 isSamePersonMatch。
 *
 * @param detections 当前帧所有检测结果
 * @param scoreThreshold 行人置信度阈值，score 低于此值的检测直接忽略
 * @param outPerson 输出最近的行人检测框
 * @return 是否找到行人
 */
bool findNearestPerson(
    const std::vector<detect::Detection>& detections,
    double scoreThreshold,
    detect::Detection& outPerson)
{
    // 单次遍历：过滤 people 类别 + 置信度阈值，同时选出底部 Y 坐标最大的行人（距离车身最近）。
    // scoreThreshold 独立于 YOLO 全局 conf_threshold。
    // 相比先收集 vector 再二次遍历，省去每帧堆分配与第二次 O(n) 扫描（行人数量少，一次遍历足够）
    const detect::Detection* nearest = nullptr;
    int maxBottomY = -1;
    for (const auto& d : detections) {
        if (d.class_name != "people" || d.score < scoreThreshold) {
            continue;
        }
        const int bottomY = d.box.y + d.box.height;
        if (nearest == nullptr || bottomY > maxBottomY) {
            maxBottomY = bottomY;
            nearest = &d;
        }
    }

    if (nearest == nullptr) {
        return false;
    }

    outPerson = *nearest;
    return true;
}

/**
 * @brief 判定行人是否与上一帧为同一人
 *
 * 与上一帧检测框 currentBox 中心点距离比对（身份判定时 currentBox 尚未更新，
 * 仍保存上一帧的检测框）：
 *   两帧之间行人中心点距离 <= matchDistancePx → 同一行人
 *   中心点 = (box.x + box.width/2, box.y + box.height/2)
 *
 * @param person 当前帧最近行人检测框
 * @param matchDistancePx 匹配像素距离上限（由 calcMatchDistance 按帧间隔与行人距离动态计算）
 * @param ts 当前时间戳
 * @return 是否与上一帧为同一行人
 */
bool isSamePersonMatch(const detect::Detection& person, double matchDistancePx, long long ts)
{
    if (g_rt.phase == Phase::Go 
        && ts - g_rt.lastDecisionTimestampMs < g_config.matchTrueMs
        && 640 - person.box.y - person.box.height <= g_config.matchTrueDistancePx) {
        // Go 后 matchTrueMs 内，放宽匹配距离
        return true;
    }
    if (g_rt.currentBox.width > 0 && g_rt.currentBox.height > 0) {
        const cv::Point2f lastCenter(
            g_rt.currentBox.x + g_rt.currentBox.width * 0.5f,
            g_rt.currentBox.y + g_rt.currentBox.height * 0.5f);
        const cv::Point2f currCenter(
            person.box.x + person.box.width * 0.5f,
            person.box.y + person.box.height * 0.5f);
        const double dist = cv::norm(currCenter - lastCenter);
        return dist <= matchDistancePx;
    }
    return false;
}

/**
 * @brief 在行人底部 Y 坐标附近采样道路中线的 X 坐标
 *
 * 优先在行人底部精确采样；若该 Y 处无中线点，则在 [bottomY ± boxHeight/2] 范围搜索。
 *
 * @param pathXLookup 中线 X 坐标查找表
 * @param imageHeight 图像高度
 * @param personBottomY 行人底部 Y 坐标
 * @param boxHeight 行人检测框高度（用于确定搜索范围）
 * @param outCenterlineX 输出的中线 X 坐标
 * @return 是否采样成功
 */
bool sampleCenterline(
    const std::vector<float>& pathXLookup,
    int imageHeight,
    double personBottomY,
    double boxHeight,
    float& outCenterlineX)
{
    const int baseY = std::clamp(static_cast<int>(personBottomY), 0, imageHeight - 1);

    // 优先在行人底部精确采样
    if (samplePathXAtY(pathXLookup, baseY, outCenterlineX)) {
        return true;
    }

    // 搜索附近有效采样点
    const int searchRange = std::max(1, static_cast<int>(boxHeight) / 2);
    for (int delta = 1; delta <= searchRange; ++delta) {
        int y = baseY - delta;
        if (y >= 0 && samplePathXAtY(pathXLookup, y, outCenterlineX)) {
            return true;
        }
        y = baseY + delta;
        if (y < imageHeight && samplePathXAtY(pathXLookup, y, outCenterlineX)) {
            return true;
        }
    }

    return false;
}

/**
 * @brief 计算最近的可行人距离（无道路丢线场景专用）
 *
 * 与 findNearestPerson 不同：不做跨帧身份匹配，仅按内部 scoreThreshold 过滤，
 * 供 noRoadSpeed 在无道路中线时直接使用。
 *
 * @param detections 当前帧所有检测结果
 * @param imgHeight  图像高度
 * @return 最近行人距离（像素，距离 = 图像高度 - 行人底部 Y），无行人时返回 9999.0
 */
double nearestPersonDistNoRoad(
    const std::vector<detect::Detection>& detections,
    int imgHeight)
{
    double minDist = 9999.0;
    for (const auto& d : detections) {
        if (d.class_name != "people") continue;
        if (d.score < g_config.scoreThreshold) continue;
        const int bottomY = d.box.y + d.box.height;
        const double dist = std::max(0.0,
            static_cast<double>(imgHeight) - bottomY);
        if (dist < minDist) minDist = dist;
    }
    return minDist;
}

}  // anonymous namespace

// ============================================================================
// 对外接口
// ============================================================================

/**
 * @brief 加载行人策略配置（停车等待 + 绕行）
 *
 * 从 config.json 的 tasks.decision.elements.people 块读取配置，
 * 写入本元素内部配置单例。
 *
 * @param peopleJson 配置 JSON 对象
 */
void loadConfig(const nlohmann::json& peopleJson)
{
    g_config.enable = peopleJson.value("enable", g_config.enable);

    // ===== 普通方案：从 people 块读取全部参数 =====
    applyParams(g_config, peopleJson);

    // ===== 慢速方案参数表 =====
    // 初始化时先用普通参数完整初始化慢速方案，再按 slow_params 中"包含的参数"
    // 覆盖慢速方案（不全量配置，仅配置需要覆盖的参数，与普通参数同名 key）。
    // 未包含的参数沿用普通方案的参数值。
    // 开关 slow_params.enable（默认 true）：false=完全关闭慢速功能。
    // 未配置 slow_params 时 g_slowConfig 与 g_config 完全一致，切换无实际差异。
    g_config.slowEnable = true;
    g_slowConfig = g_config;
    if (peopleJson.contains("slow_params") && peopleJson["slow_params"].is_object()) {
        g_config.slowEnable = peopleJson["slow_params"].value(
            "enable", g_config.slowEnable);
        applyParams(g_slowConfig, peopleJson["slow_params"]);
    }

    // ===== 慢速兜底列表 =====
    // slow_fallback_enable 开启时，第 i 次避障（count=i）且 (count-1) 在列表范围内：
    //   本次快速/慢速不自动判定，开始避让时直接读 slow_fallback[count-1]
    //   （0=快速，1=慢速）；列表用尽后回退自动判定。
    // 空列表视为配置非法 → 禁用兜底并告警（fast fail）。
    g_config.slowFallbackEnable = peopleJson.value(
        "slow_fallback_enable", g_config.slowFallbackEnable);
    g_config.slowFallback.clear();
    if (peopleJson.contains("slow_fallback") && peopleJson["slow_fallback"].is_array()) {
        for (const auto& v : peopleJson["slow_fallback"]) {
            if (v.is_number_integer()) g_config.slowFallback.push_back(v.get<int>());
        }
    }
    if (g_config.slowFallback.empty()) {
        g_config.slowFallbackEnable = false;
        std::cerr << "[WARN] people slow_fallback 列表为空，慢速兜底已禁用，回退自动判定"
                  << '\n';
    }

    // ===== 岔路位置列表 =====
    // 存储每个岔路后第一个行人的避障序号 count 值（1-based）；sign 每次经过岔路
    // （onForkTurn）都会推进 forkIndex 计数，仅右转（进入 RightHold）时将
    // count 重置到当前岔路对应的值，抵消右转导致的部分行人多走一次造成的计数错位。
    g_config.forkPersonIndices.clear();
    if (peopleJson.contains("fork_person_indices") && peopleJson["fork_person_indices"].is_array()) {
        for (const auto& v : peopleJson["fork_person_indices"]) {
            if (v.is_number_integer()) g_config.forkPersonIndices.push_back(v.get<int>());
        }
    }

    // 慢速计时器初始化：清零并暂停，避免程序启动到首帧的累计时间误判
    // loadConfig 无感知输入，改用内部取时显式传入（统一走重载版本）
    g_rt.slowOnPathCounter.restart(TimeCounter::nowMs());
    g_rt.slowOnPathCounter.pause(TimeCounter::nowMs());
}

/**
 * @brief 行人避障更新（统一元素接口 update）
 *
 * 每帧由 Phase 1 检测驱动调用一次。
 * 五阶段状态机：Idle → Prepare → Danger → Stop → Go → Idle
 *
 * @param input 决策输入（含检测结果、道路中线、原始图像、时间戳）
 * @param ctx 决策上下文
 */
void update(const DecisionInput& input, DecisionContext& ctx)
{
    const cv::Size imageSize = input.originalImage.size();
    // 检测/判定部分使用普通参数（baseCfg），保证慢速判定与防抖逻辑稳定；
    // 状态机转换与阶段行为在慢速判定后改用动态参数表（见下方 cfg 定义）
    const auto& baseCfg = g_config;

    // ---- 输入验证（双层开关：cfg.enable + avoidanceEnabled 运行时开关） ----
    if (!baseCfg.enable || !g_rt.avoidanceEnabled
        || input.srcPath.size() < 2
        || imageSize.width <= 0 || imageSize.height <= 0) {
        g_rt.phase = Phase::Idle;
        g_rt.lastDistancePx = 9999.0;
        g_rt.appearConfirmed = false;
        g_rt.disappearConfirmed = false;
        g_rt.disappearWaited = false;
        g_rt.appearDebounce.close();
        g_rt.blockInDangerDebounce.close();
        g_rt.blockConfirmed = false;
        // 重置慢速判定（本次行人结束）
        g_rt.slowOnPathCounter.restart(input.nowTimestampMs);
        g_rt.slowOnPathCounter.pause(input.nowTimestampMs);
        g_rt.isSlowPerson = false;
        return;
    }
    const float currentOffsetRatio = sideline::getOffsetRatio();

    // ---- 中线 X 坐标查找表：直接使用 Phase 2 预计算缓存 ----
    const auto& pathXLookup = input.pathXLookup;

    // ---- 计算帧间隔（复用 snapshot.timestamp_ms，即相邻两次决策调用的时间差） ----
    // 首帧（lastDecisionTimestampMs==0，时间戳为开机以来毫秒数不会为0）无上一帧可比对：
    // 帧间隔按 0ms 处理（匹配距离 0，身份判定恒 false），仅记录时间戳供后续帧使用
    double frameIntervalMs = 0.0;
    if (g_rt.lastDecisionTimestampMs > 0) {
        frameIntervalMs = std::max(0.0,
            static_cast<double>(input.nowTimestampMs - g_rt.lastDecisionTimestampMs));
    }
    g_rt.lastDecisionTimestampMs = input.nowTimestampMs;

    // ---- 查找最近行人 + 计算距离 ----
    detect::Detection personDet;
    const bool detected = findNearestPerson(input.detections,
        baseCfg.scoreThreshold, personDet);

    g_rt.detected = detected;
    
    double personDistancePx = 9999.0;
    if (detected) {
        const double personBottomY = personDet.box.y + personDet.box.height;
        personDistancePx = std::max(0.0,
            static_cast<double>(imageSize.height) - personBottomY);
        // 动态匹配距离：随帧间隔与行人距离线性插值（帧间隔越大 / 行人越近 → 越宽松），
        // 再与上一帧检测框中心点比对判定是否为同一行人
        g_rt.isSamePerson = isSamePersonMatch(personDet,
            calcMatchDistance(baseCfg, frameIntervalMs, personDistancePx),
            input.nowTimestampMs
        );
    } else {
        g_rt.isSamePerson = false;
    }

    // ================================================================
    // 原始检测状态（未防抖，每帧重新计算）
    // ================================================================

    // rawHasPerson: 检测到行人 且 距离 <= 准备距离（最外层阈值）
    const bool rawHasPerson = detected && (personDistancePx <= baseCfg.prepareDistancePx);

    // ---- 计算行人阻挡判定 ----
    // 阻挡方向跟随躲避偏移：偏左避让时阻挡在左侧，偏右避让时阻挡在右侧
    bool rawPersonBlocking = false;
    float centerlineX = 0.0f;
    bool centerlineValid = false;

    if (rawHasPerson) {

        // 更新跟踪信息
        g_rt.lastBox = g_rt.currentBox;
        g_rt.currentBox = personDet.box;
        g_rt.lastDistancePx = personDistancePx;
        g_rt.disappearDistancePx = personDistancePx;

        const double personCenterX = personDet.box.x + personDet.box.width * 0.5;
        const double personBottomY = personDet.box.y + personDet.box.height;

        // 采样中线 + 计算行人到中线的横向距离
        centerlineValid = sampleCenterline(
            pathXLookup, imageSize.height, personBottomY, personDet.box.height, centerlineX);

        if (centerlineValid) {
            // 保存上一帧偏移，用于 Stop 阶段判定行人行走方向
            g_rt.prevPersonToPathDistPx = g_rt.personToPathDistPx;
            g_rt.personToPathDistPx = personCenterX - centerlineX;
            // 根据行人相对于路径的位置设置侧边
            if (std::abs(g_rt.personToPathDistPx) <= baseCfg.blockRatio * personDet.box.height) {
                g_rt.side = PeopleSide::Center;
                g_rt.disappearSide = PeopleSide::Center;
            } else if (g_rt.personToPathDistPx < 0) {
                g_rt.side = PeopleSide::Left;
                g_rt.disappearSide = PeopleSide::Left;
            } else {
                g_rt.side = PeopleSide::Right;
                g_rt.disappearSide = PeopleSide::Right;
            }
        }
        // 在图像边缘更优先直接判定消失侧
        if (personCenterX - imageSize.width * 0.5 > 160) {
            g_rt.disappearSide = PeopleSide::Right;
        } else if (personCenterX - imageSize.width * 0.5 < -160) {
            g_rt.disappearSide = PeopleSide::Left;
        }

        // 行人阻挡判定（不需要额外的距离条件，距离由阶段阈值控制）
        const bool personOnPath = centerlineValid
            && g_rt.side == PeopleSide::Center;
        // 阻挡侧跟随躲避方向：偏左(offset<0.5)→阻挡在左，偏右(offset>0.5)→阻挡在右
        const bool personOnEvadeSide = centerlineValid 
            && (std::abs(currentOffsetRatio - 0.5f) > baseCfg.sideBlockPathOffset) 
            && (currentOffsetRatio < 0.5f
                ? g_rt.side == PeopleSide::Left 
                : g_rt.side == PeopleSide::Right);  // 偏右避让 → 右侧是阻挡

        rawPersonBlocking = personOnPath || personOnEvadeSide;

        // ---- 慢速兜底列表范围内判定 ----
        // 当前避障序号(count，1-based)处于 slow_fallback 列表范围内时，
        // 本次快速/慢速由列表值强制决定（开始避让时已查表设置 isSlowPerson），
        // 自动判定（连续在路径时长）需跳过，避免列表指定"快速"被自动判定覆盖。
        const bool inSlowFallback = g_config.slowFallbackEnable
            && (g_rt.count - 1) >= 0
            && (g_rt.count - 1) < static_cast<int>(g_config.slowFallback.size());

        // ---- 慢速行人判定：连续在路径上时长 >= 阈值 → 判定为慢速行人 ----
        // 行人在路径上(center侧)持续计时，离开路径清零重新计时；
        // 判定一次后本次行人遭遇锁定（isSlowPerson），即使行人离开路径也保持慢速参数，
        // 直到本次行人结束（回到 Idle）或新行人出现才重置。
        // 开关 g_config.slowEnable=false 或处于兜底列表范围内（inSlowFallback）时不
        // 做自动判定（isSlowPerson 由兜底查表决定）。
        if (personOnPath) {
            g_rt.slowOnPathCounter.resume(input.nowTimestampMs);   // 在路径上 → 持续计时
            if (g_config.slowEnable && !inSlowFallback && !g_rt.isSlowPerson
                && g_rt.slowOnPathCounter.elapsed(input.nowTimestampMs) >= baseCfg.slowPersonOnPathMs) {
                g_rt.isSlowPerson = true;
                std::cout << "[people] 慢速行人判定：连续在路径上，本次遭遇切换慢速参数表" << '\n';
            }
        } else {
            g_rt.slowOnPathCounter.restart(input.nowTimestampMs);  // 离开路径 → 清零重新计时
            g_rt.slowOnPathCounter.pause(input.nowTimestampMs);
        }
    } else {
        // 无行人或太远 → 清除检测数据
        g_rt.lastDistancePx = 9999.0;
        // g_rt.lastBox = cv::Rect();
        g_rt.blockConfirmed = false;
        g_rt.wasBlocked = false;
        g_rt.blockInDangerDebounce.close();
        g_rt.noBlockInDangerDebounce.close();
        // 无行人 → 停止慢速计时（不清除 isSlowPerson，本次遭遇锁定由结束点负责重置）
        g_rt.slowOnPathCounter.restart(input.nowTimestampMs);
        g_rt.slowOnPathCounter.pause(input.nowTimestampMs);
    }
    
    g_rt.rawHasPerson = rawHasPerson;
    g_rt.rawPersonBlocking = rawPersonBlocking;

    // ---- blocking 双向防抖：blocking↔非blocking 均需稳定 N 帧后才确认 ----
    g_rt.blockInDangerDebounce.setState(rawPersonBlocking);
    if (g_rt.blockInDangerDebounce.tick(baseCfg.blockInDangerDebounceFrames)) {
        g_rt.blockConfirmed = rawPersonBlocking;
    }
    g_rt.noBlockInDangerDebounce.setState(!rawPersonBlocking);
    if (g_rt.noBlockInDangerDebounce.tick(baseCfg.blockInDangerDebounceFrames)) {
        g_rt.blockConfirmed = rawPersonBlocking;
    }

    // ================================================================
    // 双防抖器更新 + 确认标志
    // ================================================================

    // 行人出现防抖
    g_rt.appearDebounce.setState(rawHasPerson);
    if (g_rt.appearDebounce.tick(baseCfg.appearDebounceFrames)) {
        g_rt.appearConfirmed = true;
        g_rt.disappearConfirmed = false;
        
        g_rt.disappearWaited = false;
        g_rt.disappearBacking = false;
        g_rt.disappearBackWaiting = false;
    }

    // 行人消失防抖
    g_rt.disappearDebounce.setState(!(detected && g_rt.isSamePerson));
    if (g_rt.disappearDebounce.tick(baseCfg.disappearDebounceFrames)) {
        std::cout << "[people] 行人消失确认，原因：" << (detected ? "新行人出现" : "未检测到行人") << "\n";
        g_rt.disappearConfirmed = true;
        g_rt.appearConfirmed = false;
    }

    // ================================================================
    // 慢速行人切换：本次遭遇判定为慢速后，状态机转换与阶段行为使用慢速参数表。
    // 检测/判定部分（上方）仍使用普通参数 baseCfg，保证判定逻辑稳定。
    // ================================================================
    const Config& cfg = g_rt.isSlowPerson ? g_slowConfig : g_config;

    // 上一次的偏移
    static float lastOffsetRatio;

    // ================================================================
    // 六阶段状态机转换
    // ================================================================
    // 基于确认标志（appearConfirmed / disappearConfirmed）和
    // personBlocking 判定，执行阶段切换。
    //
    // 转换规则汇总：
    //   Idle ──(appearConfirmed)──> Prepare（距离 > danger） / Danger（距离 <= danger）
    //   Prepare ──(appearConfirmed && distance<=danger)──> Danger
    //   Prepare ──(disappearConfirmed)──> Idle
    //   Danger ──(!personBlocking)──> Go
    //   Danger ──(personBlocking && distance<=stop)──> Stop
    //   Stop ──(!personBlocking || disappearConfirmed)──> Go
    //   Go ──(!isSamePerson)──> Prepare / Danger（新行人：不管阻挡，重置标志重新评估，不受时长限制）
    //   Go ──(personBlocking)──> Danger（同一行人重新阻挡，不受时长限制）
    //   Go ──(disappearConfirmed 且停留>最小时长)──> Idle（平滑回中后）
    // ================================================================

    const Phase prevPhase = g_rt.phase;

    // 进入 Go 阶段：记录进入时间戳，供 Go 最小时长判定。
    // 所有进入 Go 的路径（Danger/Stop 各分支）统一经此 lambda 转换。
    auto enterGo = [&]() {
        g_rt.phase = Phase::Go;
        g_rt.goEnterTimestampMs = input.nowTimestampMs;
        g_rt.restopTimestampMs = 0;
        // 统一设置 Go 阶段速度（进入 Go 的所有路径共用）。
        if (g_rt.disappearConfirmed && car::isIdle()) {
            control::setSpeed(static_cast<double>(cfg.disappearGoSpeed));
        } else {
            control::setSpeed(static_cast<double>(cfg.goSpeed));
        }
        if (!car::isAvoid()) {
            float targetGoOffsetRatio = sideline::getOffsetRatio();
            // if (g_rt.disappearSide == PeopleSide::Left) {
            //     targetGoOffsetRatio = 1.0f - cfg.disappearGoOffsetRatio;
            // } else if (g_rt.disappearSide == PeopleSide::Right) {
            //     targetGoOffsetRatio = cfg.disappearGoOffsetRatio;
            // }
            // std::cout << "[people] 变线：进入 Go 阶段，锁定偏移比例 " << targetGoOffsetRatio
            //           << "（disappearSide=" << static_cast<int>(g_rt.disappearSide) << "）\n";
            // sideline::setOffsetRatio(targetGoOffsetRatio);
            if (g_rt.disappearConfirmed) {
                coin::setOffsetRange(
                    targetGoOffsetRatio - cfg.goCoinPickupDelta,
                    targetGoOffsetRatio + cfg.goCoinPickupDelta);
            }
        }
        g_rt.goBeforeChangeLineCounter.restart(input.nowTimestampMs);
    };
    bool isRestop = false;
    if (g_rt.restopTimestampMs > 0 && input.nowTimestampMs - g_rt.restopTimestampMs < cfg.restopMinMs) {
        // Danger阶段行人消失后，若在此时长内又出现新行人，停止的最小时长，防止频繁停车
        isRestop = true;
    }
    const bool canDisappearGo = (g_rt.disappearSide == PeopleSide::Left && cfg.dangerDisappearGoDir == "left")
        || (g_rt.disappearSide == PeopleSide::Right && cfg.dangerDisappearGoDir == "right")
        || (cfg.dangerDisappearGoDir == "both");

    // 慢速兜底查表：开始避让（进入 Prepare/Danger 或新行人出现）时立刻调用，
    // 当前避障序号(count-1)在 slow_fallback 列表范围内时，本次快速/慢速直接读列表
    // （0=快速，1=慢速；慢速还需 slowEnable 总开关允许），锁定至本次遭遇结束；
    // 超出列表长度时不设置 isSlowPerson（保持 false），回退自动判定（连续在路径时长）。
    auto applySlowFallback = [&]() {
        if (g_config.slowFallbackEnable
            && (g_rt.count - 1) >= 0
            && (g_rt.count - 1) < static_cast<int>(g_config.slowFallback.size())) {
            g_rt.isSlowPerson = g_config.slowEnable
                && (g_config.slowFallback[g_rt.count - 1] == 1);
            std::cout << "[people] 慢速兜底列表[" << (g_rt.count - 1) << "]="
                      << g_config.slowFallback[g_rt.count - 1]
                      << " → " << (g_rt.isSlowPerson ? "慢速" : "快速") << '\n';
        }
    };

    switch (g_rt.phase) {

        case Phase::Idle:
            if (g_rt.appearConfirmed && car::canAvoidPeople()) {
                ++g_rt.count;
                std::cout << "[people] 第 " << g_rt.count << " 次行人避障\n";
                // 慢速兜底查表：开始避让时立刻查表决定本次快速/慢速
                applySlowFallback();
                if (personDistancePx <= cfg.fuckDistancePx) {
                    // 极近距离，直接冲
                    std::cout << "[people] 极近距离，直接冲，进入 Go\n";
                    enterGo();
                } else if (personDistancePx <= cfg.dangerDistancePx) {
                    g_rt.phase = Phase::Danger;
                } else {
                    g_rt.phase = Phase::Prepare;
                }
            }
            break;

        case Phase::Prepare:
            if (g_rt.disappearConfirmed) {
                // 行人走远 → 恢复正常巡线
                g_rt.phase = Phase::Idle;
                // 本次行人结束，重置慢速判定
                g_rt.slowOnPathCounter.restart(input.nowTimestampMs);
                g_rt.slowOnPathCounter.pause(input.nowTimestampMs);
                g_rt.isSlowPerson = false;
            } else if (g_rt.appearConfirmed
                       && personDistancePx <= cfg.dangerDistancePx) {
                g_rt.phase = Phase::Danger;
            }
            // 否则保持 Prepare（切左线观察，不改变速度）
            break;

        case Phase::Danger:
            if (g_rt.disappearConfirmed && g_rt.disappearSide == PeopleSide::Right && g_rt.dangerAppearMinCounter.elapsed(input.nowTimestampMs) < cfg.dangerAppearMinMs) {
                // Danger 阶段行人消失且已停留最小时长 → 进入 Go
                std::cout << "[people] Danger 阶段行人出现时长小于最小值，进入 Go\n";
                --g_rt.count;  // 计数回退
                enterGo();
            }
            if (!g_rt.disappearWaited) {
                if (g_rt.disappearConfirmed) {
                    if (g_rt.lastDistancePx <= cfg.dangerDisappearGoDistance && canDisappearGo) {
                        if (g_rt.disappearBacking) {
                            if (g_rt.appearConfirmed) {
                                g_rt.disappearBacking = false;
                            }
                        } else if (g_rt.disappearBackWaiting) {
                            if (g_rt.appearConfirmed) {
                                g_rt.disappearBackWaiting = false;
                            }
                        } else if (g_rt.changeLineDisappearDangerCounter.elapsed(input.nowTimestampMs) < cfg.changeLineDisappearDangerMs) {
                            g_rt.disappearBacking = true;
                            g_rt.changeLineDisappearBackCounter.restart(input.nowTimestampMs);
                            std::cout << "[people] 甩头消失，后退\n";
                        } else if (!g_rt.disappearWaited) {
                            // 行人消失且距离 <= dangerDisappearGoDistance → 直接冲
                            std::cout << "[people] Danger 期间消失且距离 <= dangerDisappearGoDistance，直接冲，进入 Go\n";
                            enterGo();
                        }
                    } else {
                        g_rt.disappearWaited = true;
                        g_rt.disappearWaitedCounter.restart(input.nowTimestampMs);
                        // 行人消失但距离 > dangerDisappearGoDistance → 进入 Go（不管是否阻挡）
                        std::cout << "[people] Danger 期间消失但距离 > dangerDisappearGoDistance，停下\n";
                    }
                }
            } 
            if (personDistancePx <= cfg.stopDistancePx) {
                // 行人阻挡 且 距离 <= 停车距离 → 完全停止
                g_rt.phase = Phase::Stop;
            }
            break;

        case Phase::Stop:
            // ---- ignore_ratio 快速直通：在忽略距离内 + 行人距离路径足够远，直接进入 Go ----
            if (centerlineValid
                && personDistancePx <= cfg.ignoreDistancePx
                && (((currentOffsetRatio < 0.5f) ? (g_rt.personToPathDistPx) : (-g_rt.personToPathDistPx)) > cfg.ignoreRatio * personDet.box.height)) {
                enterGo();
                std::cout << "[people] stop 期间 ignore_ratio 快速直通，进入Go\n";
                break;
            }

            // ---- Stop 阶段穿越+反向行走判定 ----
            // 双路径判定，持续监控行人是否已安全让开，防抖确认后直接进入 Go。
            // 此处仍在 Stop 分支内，无需额外判断 phase。
            // 路径1（行人在避让对侧）：按原逻辑，行人在对侧且正在远离避让方向 → 可通行
            // 路径2（行人在避让同侧）：新增逻辑，行人需向远离中线的方向行走 +
            //                         最后一帧到中线的距离 > block_ratio * 框高 → 可通行
            if (centerlineValid
                && (personDistancePx <= cfg.ignoreDistancePx)) {

                // 行人在避让方向的对侧（偏左避让→右侧，偏右避让→左侧）
                const bool onOtherSide = (std::abs(currentOffsetRatio - 0.5f) > cfg.sideBlockPathOffset)
                    && (currentOffsetRatio < 0.5f
                        ? g_rt.side == PeopleSide::Right
                        : g_rt.side == PeopleSide::Left);

                bool safeToPass = false;

                const bool movingAwayFromPath = std::abs(g_rt.personToPathDistPx) > std::abs(g_rt.prevPersonToPathDistPx);
                const double crossRatio = onOtherSide ? cfg.crossRatioOtherSide : cfg.crossRatioEvadeSide;
                const bool clearOfPath = std::abs(g_rt.personToPathDistPx) > crossRatio * personDet.box.height;
                safeToPass = movingAwayFromPath && clearOfPath;

                g_rt.stopCrossDebounce.setState(safeToPass);
                if (g_rt.stopCrossDebounce.tick(cfg.stopCrossDebounceFrames)) {
                    if (!isRestop) enterGo();
                    std::cout << "[people] Stop 阶段行人穿越+反向行走防抖确认，直接进入 Go" << '\n';
                    break;  // 已进入 Go，跳过后续严格模式判定
                }
            }

            // 不信任消失信号，必须经历 blocking→非blocking 才走
            if (std::abs(currentOffsetRatio - lastOffsetRatio) > cfg.blockResetDeltaOffset) {
                // Stop 阶段切线偏移发生变化 → 之前的阻挡判断不可信，重置严格模式标志
                g_rt.blockConfirmed = false;
                g_rt.blockInDangerDebounce.close();
                g_rt.noBlockInDangerDebounce.close();
                g_rt.wasBlocked = false;
                std::cout << "[people] Stop 阶段切线偏移变化超过阈值，重置严格模式标志" << '\n';
            }
            lastOffsetRatio = currentOffsetRatio;
            if (g_rt.blockConfirmed) {
                // 行人阻挡（防抖确认）→ 记录已见过 blocking
                if (!g_rt.wasBlocked) {
                    std::cout << "[people] Stop 阶段严格模式：行人阻挡确认，记录已见过 blocking" << '\n';
                }
                g_rt.wasBlocked = true;
            } else if (g_rt.wasBlocked && rawHasPerson) {
                // 经历过 blocking 后行人让开 → 进入通过阶段
                if (!isRestop) {
                    std::cout << "[people] Stop 阶段严格模式：经历过阻挡后行人让开，进入 Go" << '\n';
                    enterGo();
                }
            }
            // 否则保持 Stop（从未 blocking → 停车等待）
            if (!g_rt.disappearWaited) {
                if (g_rt.disappearConfirmed) {
                    if (g_rt.disappearDistancePx <= cfg.dangerDisappearGoDistance && canDisappearGo) {
                        if (g_rt.disappearBacking) {
                            if (g_rt.appearConfirmed) {
                                g_rt.disappearBacking = false;
                            }
                        } else if (g_rt.disappearBackWaiting) {
                            if (g_rt.appearConfirmed) {
                                g_rt.disappearBackWaiting = false;
                            }
                        } else if (g_rt.changeLineDisappearDangerCounter.elapsed(input.nowTimestampMs) < cfg.changeLineDisappearDangerMs) {
                                g_rt.disappearBacking = true;
                            g_rt.changeLineDisappearBackCounter.restart(input.nowTimestampMs);
                            std::cout << "[people] 甩头消失，后退\n";
                        } else if (!isRestop) {
                            enterGo();
                            std::cout << "[people] Stop 期间消失且距离 <= dangerDisappearGoDistance，直接冲，进入 Go" << '\n';
                        }
                    } else {
                        // 行人消失但距离 > dangerDisappearGoDistance → 进入 Go（不管是否阻挡）
                        g_rt.disappearWaited = true;
                        g_rt.disappearWaitedCounter.restart(input.nowTimestampMs);
                        std::cout << "[people] Stop 期间消失但距离 > dangerDisappearGoDistance，停下\n";
                        control::setSpeed(0.0);
                    }
                }
            }
            break;

        case Phase::Go:
            if (!g_rt.isSamePerson && g_rt.rawHasPerson) {
                // 新行人出现 → 不管是否阻挡，重置严格模式标志，
                // 根据距离重新进入 Prepare 或 Danger，走完整状态机链条
                g_rt.appearConfirmed = true;
                g_rt.disappearConfirmed = false;
                if (personDistancePx <= cfg.dangerDistancePx) {
                    g_rt.phase = Phase::Danger;
                } else {
                    g_rt.phase = Phase::Prepare;
                }
                ++g_rt.count;
                std::cout << "[people] Go 阶段新行人出现，重置严格模式标志，重新进入 Prepare/Danger" << '\n';
                g_rt.restopTimestampMs = input.nowTimestampMs;
                // 新行人 → 重新进行慢速判定
                g_rt.slowOnPathCounter.restart(input.nowTimestampMs);
                g_rt.slowOnPathCounter.pause(input.nowTimestampMs);
                g_rt.isSlowPerson = false;
                // 慢速兜底查表：新行人视为新一次避障，开始避让时立刻查表
                applySlowFallback();
            } else if (g_rt.isSlowPerson
                       ? (g_rt.rawPersonBlocking && g_rt.side == PeopleSide::Center)
                       : (g_rt.rawPersonBlocking)) {
                // 同一行人重新阻挡 → 退回 Danger
                std::cout << "[people] Go 阶段同一行人重新阻挡，退回 Danger" << '\n';
                g_rt.phase = Phase::Danger;
                g_rt.restopTimestampMs = input.nowTimestampMs;
            } else if (g_rt.disappearConfirmed) {
                // 行人消失确认 → 需满足 Go 最小时长后才平滑回中回到 Idle。
                // 未达时长时保持 Go（继续以 go_speed 沿避让线通过），
                // disappearConfirmed 持续为 true，时长达标后自动触发切回。
                // 不影响上方新行人分支（Go→Prepare/Danger）的优先切换。
                if (input.nowTimestampMs - g_rt.goEnterTimestampMs > cfg.goMinDurationMs) {
                    g_rt.phase = Phase::Idle;
                    // 本次行人结束，重置慢速判定
                    g_rt.slowOnPathCounter.restart(input.nowTimestampMs);
                    g_rt.slowOnPathCounter.pause(input.nowTimestampMs);
                    g_rt.isSlowPerson = false;
                    if (!car::isActive()) {
                        std::cout << "[people] 变线：Go 阶段切回 Idle，恢复 base_speed" << '\n';
                        sideline::setOffsetRatio(0.5f, cfg.returnToCenterMs);
                        control::setSpeed(ctx.baseSpeed, cfg.returnToCenterMs);
                    }
                    coin::resetOffsetRange();
                    // ---- 首次行人避障完成通知 ----
                    static bool s_firstPeopleNotified = false;
                    if (!s_firstPeopleNotified) {
                        s_firstPeopleNotified = true;
                        go_and_stop::notifyFirstPeopleDone();
                    }
                    std::cout << "[people] Go 阶段行人消失确认且停留超过最小时长，切回 Idle" << '\n';
                }
            }
            // 否则保持 Go（通过中）
            break;
    }

    // ================================================================
    // 各阶段行为：切左线 / 速度设置 / 停车
    // ================================================================

    // 仅在阶段首次进入时设置速度，避免每帧重复调用 control::setSpeed()
    const bool phaseChanged = (g_rt.phase != prevPhase);

    if (phaseChanged && cfg.debugLog) {
        std::cout << "[people] " << phaseName(prevPhase)
                  << " → " << phaseName(g_rt.phase)
                  << " (dist=" << personDistancePx
                  << " block=" << (g_rt.blockConfirmed ? "Y" : "N")
                  << " (raw=" << (g_rt.rawPersonBlocking ? "Y" : "N") << ")"
                  << " appear=" << (g_rt.appearConfirmed ? "Y" : "N")
                  << " disappear=" << (g_rt.disappearConfirmed ? "Y" : "N")
                  << ")" << '\n';
    }

    switch (g_rt.phase) {

        case Phase::Idle:
            // 恢复正常巡线：回中 + base_speed
            if (phaseChanged) {
                // sideline::setOffsetRatio(0.5f, cfg.returnToCenterMs);
                setSpeedIfChanged(ctx.baseSpeed);
            }
            break;

        case Phase::Prepare:
            // 不调用 control::setSpeed() —— 保持进入前的速度
            // 但需要更新 currentSetSpeed 以允许后续阶段正常设速
            if (phaseChanged) {
                g_rt.currentSetSpeed = control::getSpeed();
                g_rt.side = PeopleSide::None;
                sideline::setOffsetRatio(currentOffsetRatio);
            }
            break;

        case Phase::Danger:
            if (phaseChanged) {
                g_rt.appearConfirmed = true;  // 保持 appearConfirmed，避免 Stop→Go→Prepare/Danger 频繁切换
                g_rt.disappearConfirmed = false;  // 重置消失确认，避免 Stop
                g_rt.appearDebounce.close();
                g_rt.disappearDebounce.close();

                g_rt.dangerAppearMinCounter.restart(input.nowTimestampMs);

                sideline::setOffsetRatio(currentOffsetRatio);
            }
            if (g_rt.disappearBacking) {
                if (g_rt.changeLineDisappearBackCounter.elapsed(input.nowTimestampMs) > cfg.changeLineDisappearBackMs) {
                    g_rt.disappearBacking = false;
                    g_rt.disappearBackWaiting = true;
                    g_rt.changeLineDisappearBackWaitCounter.restart(input.nowTimestampMs);
                }
                control::setSpeed(-static_cast<double>(cfg.stopSpeed));
            } else if (g_rt.disappearBackWaiting) {
                if (g_rt.changeLineDisappearBackWaitCounter.elapsed(input.nowTimestampMs) > cfg.changeLineDisappearBackWaitMs) {
                    g_rt.disappearBackWaiting = false;
                }
                control::setSpeed(0.0);
            } else if (g_rt.disappearWaited) {
                if (g_rt.disappearWaitedCounter.elapsed(input.nowTimestampMs) > cfg.disappearStopWaitedMaxMs) {
                    // Danger 阶段行人消失后，等待超过最大时长 → 直接进入 Go
                    enterGo();
                    --g_rt.count;  // 计数回退
                    std::cout << "[people] Danger 阶段行人消失后等待超过最大时长，直接进入 Go" << '\n';
                } else {
                    control::setSpeed(0.0);
                }
            } else {
                control::setSpeed(static_cast<double>(cfg.dangerSpeed));
            }
            break;

        case Phase::Stop:
            if (phaseChanged) {
                // 进入 Stop 时不重置 wasBlockingInDanger，
                // 由 Danger 阶段继承（已见过 blocking）或 Stop 阶段自行累积
                // 重置穿越防抖器和 blocking 防抖器，确保干净状态开始判定
                g_rt.stopCrossDebounce.close();
                g_rt.blockInDangerDebounce.close();
                g_rt.noBlockInDangerDebounce.close();
                g_rt.blockConfirmed = false;
                g_rt.wasBlocked = false;
                lastOffsetRatio = currentOffsetRatio;
                
                sideline::setOffsetRatio(currentOffsetRatio);

                g_rt.appearConfirmed = true;  // 保持 appearConfirmed，避免 Stop→Go→Prepare/Danger 频繁切换
                g_rt.disappearConfirmed = false;  // 重置消失确认，避免 Stop
                g_rt.appearDebounce.close();
                g_rt.disappearDebounce.close();
                
                std::cout << "[people] Stop 阶段进入，重置穿越防抖器和阻挡防抖器" << '\n';
            }
            if (g_rt.disappearWaited) {
                if (g_rt.disappearWaitedCounter.elapsed(input.nowTimestampMs) > cfg.disappearStopWaitedMaxMs) {
                    // Stop 阶段行人消失后，等待超过最大时长 → 直接进入 Go
                    enterGo();
                    --g_rt.count;  // 计数回退
                    std::cout << "[people] Stop 阶段行人消失后等待超过最大时长，直接进入 Go" << '\n';
                } else {
                    control::setSpeed(0.0);
                }
            } else if (g_rt.disappearBacking) {
                if (g_rt.changeLineDisappearBackCounter.elapsed(input.nowTimestampMs) > cfg.changeLineDisappearBackMs) {
                    g_rt.disappearBacking = false;
                    g_rt.disappearBackWaiting = true;
                    g_rt.changeLineDisappearBackWaitCounter.restart(input.nowTimestampMs);
                }
                control::setSpeed(-static_cast<double>(cfg.stopSpeed));
            } else if (g_rt.disappearBackWaiting) {
                if (g_rt.changeLineDisappearBackWaitCounter.elapsed(input.nowTimestampMs) > cfg.changeLineDisappearBackWaitMs) {
                    g_rt.disappearBackWaiting = false;
                }
                control::setSpeed(0.0);
            } else {
                if (personDistancePx > cfg.frontDistancePx) {
                    // 行人距离 > 停车距离 → 以 stop_speed 缓慢向前逼近
                    control::setSpeed(static_cast<double>(cfg.stopSpeed));
                } else if (personDistancePx < cfg.backDistancePx) {
                    // 行人距离 < 后退距离 → 以 stop_speed 向后退（负速度保持安全车距）
                    control::setSpeed(-static_cast<double>(cfg.stopSpeed));
                } else {
                    // 处于 [back_distance, stop_distance] 安全窗口 → 完全停止
                    control::setSpeed(0.0);
                }
            }
            break;

        case Phase::Go:
        if (input.nowTimestampMs - g_rt.goEnterTimestampMs > cfg.goSpeedDownMs) {
                // Go 阶段最小时长未达标 → 继续以 go_speed 沿避让线通过
                control::setSpeed(static_cast<double>(ctx.baseSpeed));
            }
            break;
    }
}

/**
 * @brief 是否处于行人避障活跃状态（统一元素接口 isActive）
 *
 * 停车等待策略：Danger / Stop / Go → true
 * 绕行策略：      Avoid / Return → true
 * Prepare 阶段仅观察，不参与竞争（isActive=false）。
 * Idle 阶段不参与竞争。
 *
 * @return true 处于活跃避障状态
 */
bool isActive()
{
    return g_rt.appearConfirmed
        || g_rt.phase != Phase::Idle;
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

/**
 * @brief 无道路中线时的行人速度决策（丢线回中分支）
 *
 * 无道路时本模块状态机不工作（update 因 srcPath 不足直接重置），
 * 由 task_decision 丢线回中调用，按最近行人距离三档决策：
 *   - 行人进入 stop 距离 → 返回 0（停车等待）
 *   - 行人进入 danger 距离 → 返回蠕行速度（dangerSpeed）
 *   - 无危险行人 → 返回 -1（调用方保持 noRoadSpeed 回中）
 * 距离语义与 update 一致：距离 = 图像高度 - 行人底部 Y，
 * 低置信度行人用内部 scoreThreshold 过滤。
 *
 * @param detections 最新 YOLO 检测结果
 * @param imgHeight  图像高度
 * @return 建议速度：0 / 蠕行速度；无危险行人返回 -1
 */
int noRoadSpeed(const std::vector<detect::Detection>& detections,
                int imgHeight)
{
    if (!g_config.enable) return -1;
    // 慢速行人判定生效时（本次遭遇已锁定），丢线回中场景也跟随慢速参数表
    const Config& cfg = g_rt.isSlowPerson ? g_slowConfig : g_config;
    const double dist = nearestPersonDistNoRoad(detections, imgHeight);
    if (dist <= cfg.stopDistancePx) {
        return 0;                       // 停车等待
    }
    if (dist <= cfg.dangerDistancePx) {
        return cfg.dangerSpeed;         // 蠕行逼近
    }
    return -1;                          // 无危险行人 → 回中
}

/**
 * @brief 是否检测到危险距离内的行人（供其他元素安全检查）
 *
 * 停车等待策略：Danger / Stop / Go → true
 * 绕行策略：      Avoid → true（Return 阶段正在回道路，不视为危险期）
 *
 * @return true 行人处于危险距离内
 */
bool isDangerous()
{
    return g_rt.phase == Phase::Danger || g_rt.phase == Phase::Stop;
}

bool canPickCoins()
{
    return true;
}

bool canRotateKGain()
{
    return g_rt.phase == Phase::Idle;
}
bool canCoinRecover()
{
    return !isDangerous() && g_rt.phase != Phase::Go;
}

bool isGo()
{
    return g_rt.phase == Phase::Go;
}

bool isIdle()
{
    return g_rt.phase == Phase::Idle;
}

/**
 * @brief 最近一次检测到的行人距离（像素），用于多元素优先级竞争
 *
 * 绕行策略活跃时返回绕行运行时记录的距离，
 * 否则返回停车等待策略的距离。
 *
 * @return 距离值，未检测过时返回初始值 9999.0
 */
double distancePx()
{
    return g_rt.lastDistancePx;
}

void setEnable(bool enable)
{
    if (g_rt.avoidanceEnabled != enable) {
        g_rt.avoidanceEnabled = enable;
        std::cout << "[people] 避障 " << (enable ? "启用" : "禁用") << '\n';
    }
}

std::string debugText()
{
    char buf[128];
    snprintf(buf, sizeof(buf), "%s(%d)%s D=%.1f B=%s Ap=%s Dsp=%s C=(%d,%d)L=(%d,%d)",
        phaseName(g_rt.phase),
        g_rt.count,
        g_rt.isSlowPerson ? "S" : "",  // S=慢速行人（已切换慢速参数表）
        g_rt.lastDistancePx,
        g_rt.blockConfirmed ? "Y" : "N",
        g_rt.appearConfirmed ? "Y" : "N",
        g_rt.disappearConfirmed ? "Y" : "N",
        g_rt.currentBox.x, g_rt.currentBox.y,
        g_rt.lastBox.x, g_rt.lastBox.y
    );
    return std::string(buf);
}

/**
 * @brief sign 经过岔路（冷却完成）时的岔路计数器处理
 *
 * 赛道存在岔路，岔路可能左转也可能右转：
 *   - 右转后部分行人会多走一次，导致 count 虚增、与 slow_fallback 兜底慢速
 *     预期错位，需把 count 重置到当前岔路后第一个行人的避障序号
 *     （forkPersonIndices[forkIndex]），使岔路后行人的兜底慢速从该序号重新对齐。
 *   - 左转无"多走一次"错位，只计数不重置。
 * 无论左转右转，经过一个岔路都会把 forkIndex +1，保证岔路序号与列表索引
 * 一一对应，后续右转重置时能取到正确的岔路下标。
 * 路牌停车识别期间无行人避障（count 不会在重置后立即变化），故直接赋值即正确。
 *
 * 调用时机：sign 识别完成、冷却完成瞬间（每辆车仅一次）：右转进入 RightHold 前
 * 传 true，左转结束路牌流程前传 false。
 * 岔路计数（count 重置 / forkIndex 推进）仅在列表有效范围内生效（fast fail）。
 *
 * @param isRightTurn true=右转（重置计数器 + 推进计数），false=左转（仅推进计数）
 * @param nowMs       当前时间戳（暂未使用，保留接口一致）
 */
void onForkTurn(bool isRightTurn, long long nowMs)
{
    // 岔路列表有效：非空且 forkIndex 未越界（空列表/越界时计数不生效）
    const bool forkListValid = !g_config.forkPersonIndices.empty()
        && g_rt.forkIndex < static_cast<int>(g_config.forkPersonIndices.size());

    if (isRightTurn) {
        // 右转：重置行人计数器到当前岔路后第一个行人的避障序号
        if (forkListValid) {
            g_rt.count = g_config.forkPersonIndices[g_rt.forkIndex];
            std::cout << "[people] 右转岔路，行人计数器重置到第 "
                      << g_rt.count << " 次避障" << '\n';
        }
    } else {
        // 左转：仅推进岔路计数（不重置）
        std::cout << "[people] 左转岔路，岔路计数推进" << '\n';
    }
    if (forkListValid) ++g_rt.forkIndex;
}

/**
 * @brief 行人危险期金币偏移过滤（防金币抖动频繁触发阻挡重置）
 *
 * 背景：行人 Danger/Stop（dangerous）期间，金币仍会每帧调用
 * sideline::setOffsetRatio 覆盖偏移。若金币偏移抖动，Stop 阶段
 * "偏移变化超过 block_reset_delta_offset → 重置阻挡状态"
 * （见 update 中 Stop 分支）会被反复触发，阻挡确认无法收敛。
 *
 * 策略（仅 dangerous 期间生效）：
 *   1. 收集过去 coinOffsetWindowMs 时间窗内金币设置的偏移样本；
 *   2. 仅当窗口内偏移跨度（max-min）小于 coinOffsetMaxSpan（偏移稳定），
 *      且窗口内平均值与原道路偏移（input.sidelineOffset / roadWidth）之差
 *      的绝对值大于 block_reset_delta_offset（确属明显偏离，而非中线附近
 *      噪声）时，才允许将偏移设置为此平均值，并重置窗口重新累积；
 *   3. 否则返回原道路偏移比例（不允许金币覆盖），保证道路偏移逐帧稳定，
 *      避免频繁触发行人阻挡重置。
 * 非 dangerous 期间不做过滤，原样透传金币偏移。
 *
 * @param input       决策输入（含原道路偏移 sidelineOffset，单位像素）
 * @param offsetRatio 金币计算出的目标偏移比例（newOffset / roadWidth）
 * @return 实际应用的道路偏移比例
 */
float computeOffsetRatio(const DecisionInput& input, float offsetRatio)
{
    // 非危险期（Idle/Prepare/Go）：金币偏移直接透传，并清空窗口避免样本残留
    if (!isDangerous() && !isGo()) {
        g_rt.coinOffsetWindow.clear();
        return offsetRatio;
    }

    // 原道路偏移比例：sidelineOffset 为像素偏移，归一化到 [0,1]
    const float roadWidth = sideline::getRoadWidth();
    if (roadWidth < 1e-6f) {
        return offsetRatio;
    }
    const float originalRatio = input.sidelineOffset / roadWidth;

    if (isGo() && g_rt.goBeforeChangeLineCounter.elapsed(input.nowTimestampMs) < g_config.goBeforeChangeLineMinMs) {
        // Go 阶段刚进入时，不允许金币偏移
        return originalRatio;
    }

    // ---- 收集本帧金币偏移样本（时间戳 + 偏移比例） ----
    g_rt.coinOffsetWindow.emplace_back(input.nowTimestampMs, offsetRatio);

    // ---- 裁剪窗口：剔除年龄超过窗口时长的过期样本 ----
    // 样本按时间序追加，过期样本恒在头部，一次循环找到边界后整段删除
    const long long windowMs = g_config.coinOffsetWindowMs;
    auto it = g_rt.coinOffsetWindow.begin();
    while (it != g_rt.coinOffsetWindow.end()
           && input.nowTimestampMs - it->first > windowMs) {
        ++it;
    }
    g_rt.coinOffsetWindow.erase(g_rt.coinOffsetWindow.begin(), it);

    // ---- 统计窗口内样本的跨度与平均值 ----
    float minRatio = offsetRatio, maxRatio = offsetRatio;
    double sum = 0.0;
    for (const auto& s : g_rt.coinOffsetWindow) {
        minRatio = std::min(minRatio, s.second);
        maxRatio = std::max(maxRatio, s.second);
        sum += s.second;
    }
    const float avgRatio = static_cast<float>(sum / g_rt.coinOffsetWindow.size());

    // ---- 判定：跨度 < coinOffsetMaxSpan 且 平均值偏离原道路 > block_reset_delta_offset ----
    if (maxRatio - minRatio < g_config.coinOffsetMaxSpan
        && std::abs(avgRatio - originalRatio) > g_config.blockResetDeltaOffset) {
        // 窗口内偏移稳定且明显偏离原道路 → 采用平均值，并重置窗口
        g_rt.coinOffsetWindow.clear();

        g_rt.changeLineDisappearDangerCounter.restart(input.nowTimestampMs);

        std::cout << "[people] dangerous 期间金币偏移稳定且明显偏离原道路，采用平均值 "
                  << avgRatio << "，重置窗口" << '\n';

        return avgRatio;
    }

    // 偏移抖动或贴近原道路 → 不允许金币覆盖，返回原道路偏移，保持偏移稳定
    return originalRatio;
}

}  // namespace people
}  // namespace elements
