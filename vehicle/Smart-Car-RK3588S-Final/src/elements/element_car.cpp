/**
 * @brief 车辆避障元素（始终巡左边线，通过偏移量绕行）
 *
 * 功能：检测 YOLO 输出的 "car" 类别。
 * 四阶段状态机 Idle → Prepare → AvoidStart → AvoidIn：
 *   - Idle：       正常巡线，等待车辆进入 prepare 距离（出现防抖确认）
 *   - Prepare：    进入 prepare 距离，以 prepare_speed 降速观察，
 *                  每帧判定躲避方向并投票（左/右），offset 尚未偏移
 *   - AvoidStart： 进入 avoidStart 距离，按 Prepare 期间票数多的一侧锁定绕行方向
 *                  （offset=evadeOffsetRatio / 1-evadeOffsetRatio），用 avoid_start_speed；
 *                  达到 avoidIn 距离或车辆消失确认后切 AvoidIn
 *   - AvoidIn：    进入 avoidIn 距离或 Start 消失确认后，用 avoid_in_speed 绕行；
 *                  满 avoidMinDurationMs 后开始消失防抖，确认车辆通过后回中
 * 车辆消失后启动消失防抖计数器，防抖结束后确认车辆已通过，线性过渡回中线并计数。
 *
 * isActive 返回 AvoidStart/AvoidIn 阶段状态（供调度层判定无障碍加速与互斥）。
 * 路径偏移全部经 sideline::setOffsetRatio 在本元素 update 内生效，Phase 2 无路径改写。
 *
 * 调参说明见 Config 结构体注释。
 */

#include "elements.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

#include <opencv2/imgproc.hpp>   // inRange / morphologyEx（removeCarFromRoadMask）

#include "control/control.hpp"
#include "decision_config.hpp"
#include "element_shared.hpp"
#include "perception/sideline.hpp"
#include "utils/time_counter.hpp"

namespace elements {
namespace car {
namespace {

// ============================================================================
// 四阶段状态机枚举
// ============================================================================

/**
 * @brief 车辆避障阶段
 *
 * Idle:       正常巡线，等待车辆进入 prepare 距离（出现防抖中）
 * Prepare:    观察中，每帧判定躲避方向并投票，offset 未偏移
 * AvoidStart: 避障 Start 过程，按票数多的一侧锁定绕行方向，等待进入 In
 * AvoidIn:    避障 In 过程，保持绕行，满最短持续时间后开始消失防抖
 */
enum class Phase { Idle, Prepare, AvoidStart, AvoidIn };

const char* phaseName(Phase p)
{
    switch (p) {
        case Phase::Idle:       return "Idle";
        case Phase::Prepare:    return "Prepare";
        case Phase::AvoidStart: return "AvoidStart";
        case Phase::AvoidIn:    return "AvoidIn";
    }
    return "?";
}

// ============================================================================
// 运行时状态（全局单例，跨帧保持，仅在 decisionWorker 线程中访问）
// ============================================================================

struct CarRuntime {
    // ---- 当前阶段 ----
    Phase phase = Phase::Idle;

    // ---- 躲避最短持续时间 ----
    // 进入 AvoidIn 后 restart，满 avoidMinDurationMs 才允许开始消失防抖；
    // AvoidIn 中丢线暂停，路径恢复后继续。
    TimeCounter avoidMinDurationCounter;

    // ---- Prepare 阶段躲避方向投票 ----
    // Prepare 期间每帧判定躲避方向（偏左 +1 / 偏右 -1）并累计净票数，
    // 进入 AvoidStart 时按净票数符号决定绕行方向（≥0 偏左，否则偏右）
    int voteBalance = 0;                   // 净票数：偏左 +1 / 偏右 -1

    // ---- Idle 档速度标志 ----
    // Idle 内视野看到车时设置 detected_speed 并置位本标志；
    // 车辆消失且无行人危险时恢复 base_speed 并清除，避免车速滞留 detected_speed
    bool idleCarSpeedApplied = false;

    bool avoidanceEnabled = true;      // 避障运行时开关（第一扇门后 setEnable(false) 关闭）
    double lastDistancePx = 9999.0;  // 最近一次检测到的车辆距离（像素）

    // ---- 障碍车出现防抖 ----
    // 连续检测到车辆 N 帧后才判定为真正出现，防止 YOLO 单帧误检。
    // 默认 state=false，适用于检测确认场景（首次检测到时触发 false→true 转换）。
    DebounceCounter appearDebounce;          // 出现防抖器

    // ---- 障碍车消失防抖 ----
    // 车辆消失后等待 N 帧确认，期间 offset 保持避障偏移
    // 初始 state=true：程序启动时未检测到车辆，无 false→true 转换，
    // 避免启动即开始消失防抖计数。
    // 复用于 Prepare 阶段的车离开确认、AvoidStart 的消失进入 In 确认
    // 与 AvoidIn 的通过确认（各阶段互斥）。
    DebounceCounter disappearDebounce{true};       // 消失防抖器

    // 出现防抖期间暂存的车辆检测信息，防抖完成后用于判定车辆在道路哪一侧
    detect::Detection pendingCar;

    // 避障时的偏移比例，用于切回中线过渡（0.1 或 0.9 → 0.5）
    float evadeOffsetRatio = 0.1f;

    cv::Mat determineImage; 

    int carCounter = 0;

    // ---- 岔路计数 ----
    // 下一个岔路在 forkCarIndices 中的序号（从 0 开始）。
    // sign 每次经过岔路（onForkTurn：左转 false / 右转 true）都 +1 推进，
    // 保证岔路序号与列表索引一一对应；仅右转时用
    // forkCarIndices[forkIndex] 重置 carCounter，左转不重置。
    int forkIndex = 0;

    // ---- 右转合流危险期 ----
    // 右转（进入 RightHold）至合流完成（merge 回左）期间，及合流完成后
    // afterRightDangerousMs 窗口内的车辆，躲避最短持续时间延长为
    // afterRightAvoidMinMs。rightTurnStartMs 记录右转时刻（-1=未右转），
    // mergeEndMs 记录合流完成时刻（-1=合流未完成）。
    long long rightTurnStartMs = -1;  // 右转（进入 RightHold）时刻；-1=未处于右转危险期
    long long mergeEndMs = -1;        // 合流完成（回左）时刻；-1=合流未完成

    // 当前躲避车辆实际使用的最短持续时间（进入 AvoidIn 时按窗口状态确定），
    // 窗口内为 afterRightAvoidMinMs，否则为配置 avoidMinDurationMs。
    // 进入时一次性确定，避免窗口状态变化导致计时目标抖动。
    int avoidMinMs = -1;

    // 最近一次车辆躲避完成（AvoidIn 消失防抖确认通过回 Idle）时刻，
    // 作为金币拾取路径启用窗口（coinAfterAvoidMs）的起点；-1=从未完成躲避。
    long long lastAvoidEndMs = -1;
};

CarRuntime g_car;

void resetRuntime()
{
    g_car = CarRuntime{};
}

// ============================================================================
// 内部配置（config.json 总开关 + 全部调参，仅本元素 cpp 可见）
// ============================================================================

struct Config {
    bool enable = false;
    int switchSmoothMs = 750;
    double prepareDistancePx = 245.0;   // 外层准备距离，进入 Prepare（观察+投票）
    double avoidStartDistancePxLeft = 200.0;   // Start 过程距离（中层），进入后锁定方向绕行
    double avoidStartDistancePxRight = 200.0;   // Start 过程距离（中层），进入后锁定方向绕行
    double avoidInDistancePx = 150.0;      // In 过程距离（内层），达到后进入 AvoidIn 阶段
    int appearDebounceFrames = 3;
    int disappearDebounceFrames = 10;
    int returnToCenterMs = 300;
    int passedCarHoldFrames = 20;
    float evadeOffsetRatioLeft = 0.1f;
    float evadeOffsetRatioRight = 0.9f;
    int detectedSpeed = 1000;           // Idle 档：视野内看到车时用
    int prepareSpeed = 800;             // Prepare 档：观察投票阶段用
    int avoidStartSpeed = 600;             // AvoidStart 阶段速度
    int avoidInSpeed = 500;                // AvoidIn 阶段速度
    int noRoadInCarDurationMs = 1200;  // 期间内丢线用小转角
    int avoidMinDurationMs = 0;        // 进入 AvoidIn 后必须持续至少此时长才允许判断消失退出
    bool enableRemoveCarFromMask = true;
    cv::Scalar hsvCarYellowLower = cv::Scalar(15, 80, 80);
    cv::Scalar hsvCarYellowUpper = cv::Scalar(35, 255, 255);
    int removeCarOpenSize = 3;
    int removeCarCloseSize = 15;            // 黄色掩码闭运算核大小（连接车窗等黄色断裂处）
    double removeCarMinYellowArea = 200.0;  // 最大黄色区域最小面积，低于则跳过车体补全
    float boxEnlargeFactor = 1.5f;   // 检测框扩大倍数（中心不变），框内道路像素质心代表车附近道路区域中心
    int switchRightAfter = 1;        // 几辆车后，左障碍车巡右线绕行
    float fillBoxEnlargeFactor = 2.0f;   // 填充用检测框扩大倍数（中心不变，≥1.0）
    bool dirFallbackEnable = false;   // 方向兜底开关：开启且未出列表范围时躲车方向直接读列表
    std::vector<int> dirFallback;     // 方向兜底列表：0=向左避让，1=向右避让；索引=已通过车辆数
    std::vector<int> forkCarIndices;  // 岔路位置列表：每个岔路后第一辆车的下标（carCounter 值）
    int afterRightDangerousMs = 0;  // 合流后危险期窗口(ms)：合流完成后此窗口内的车躲避时间延长；0=合流后无窗口
    int afterRightAvoidStartDistancePx = 220;
    int afterRightAvoidMinMs = 0;   // 合流危险期最短躲避(ms)：窗口内车辆用此值替代 avoidMinDurationMs；0=不延长（用默认）
    int coinAfterAvoidMs = 0;  // 躲避完成后启用金币拾取路径的窗口(ms)；0=不启用该限制（保持原行为）
    int noRoadReverseAfterAvoidMs = 0;  // 丢线回中反方向窗口(ms)；0=不启用该修正（保持现有 isRight 逻辑）
};

Config g_config;  // 内部配置单例，仅 loadConfig 写入、元素内部只读

}  // anonymous namespace

// ============================================================================
// 配置加载
// ============================================================================

/**
 * @brief 加载车辆避障配置
 *
 * 从 config.json 的 tasks.decision.elements.car 块读取配置。
 * 需要的字段：
 *   - enable:                        总开关
 *   - prepare_distance_px:           准备距离阈值（像素）
 *   - avoid_distance_px:             避障距离阈值（像素）
 *   - disappear_debounce_frames:   消失防抖帧数
 */
void loadConfig(const nlohmann::json& carJson)
{
    g_config.enable = carJson.value("enable", g_config.enable);
    g_config.switchSmoothMs = carJson.value("switch_smooth_ms", g_config.switchSmoothMs);

    // ===== 距离阈值（三层嵌套：prepare > avoidStart > avoidIn）=====
    // prepare_distance_px：外层准备距离，进入后降速观察并投票
    // avoid_start_distance_px：中层避障距离，进入 AvoidStart 后锁定方向绕行
    // avoid_in_distance_px：内层避障距离，达到后进入 AvoidIn
    g_config.prepareDistancePx = carJson.value("prepare_distance_px", g_config.prepareDistancePx);
    g_config.avoidStartDistancePxLeft = carJson.value("avoid_start_distance_px_left",
        g_config.avoidStartDistancePxLeft);
    g_config.avoidStartDistancePxRight = carJson.value("avoid_start_distance_px_right",
        g_config.avoidStartDistancePxRight);
    g_config.avoidInDistancePx = carJson.value("avoid_in_distance_px",
        g_config.avoidInDistancePx);
    // avoidStart 必须小于 prepare，avoidIn 必须小于 avoidStart，保证各层窗口至少 1px 宽
    g_config.avoidStartDistancePxLeft = std::min(
        g_config.avoidStartDistancePxLeft,
        std::max(0.0, g_config.prepareDistancePx - 1.0));
    g_config.avoidStartDistancePxRight = std::min(
        g_config.avoidStartDistancePxRight,
        std::max(0.0, g_config.prepareDistancePx - 1.0));
    g_config.avoidInDistancePx = std::min(
        g_config.avoidInDistancePx,
        std::max(0.0, g_config.prepareDistancePx - 1.0));

    // ===== 障碍车出现防抖 =====
    // 连续检测到车辆 N 帧后才判定为真正出现
    // 调参：值越大越稳定（防误检），但反应越慢，推荐 2~5
    g_config.appearDebounceFrames = carJson.value("appear_debounce_frames",
        g_config.appearDebounceFrames);

    // ===== 障碍车消失防抖 =====
    // 车辆消失后需等待此帧数才确认并启动切回中线过渡
    // 调参：值越大越保守，值越小越灵敏，推荐 5~15
    g_config.disappearDebounceFrames = carJson.value("disappear_debounce_frames",
        g_config.disappearDebounceFrames);

    // ===== 切回中线平滑过渡 =====
    // 消失防抖结束后，调用 sideline::setOffsetRatio(0.5f, returnToCenterMs) 平滑回中
    g_config.returnToCenterMs = carJson.value("return_to_center_ms",
        g_config.returnToCenterMs);

    // ===== passedCar 标志保持帧数 =====
    // passedCar 设为 true 后保持此帧数后自动重置为 false
    // 调参：值越大保持越久，值越小保持越短，推荐 10~30
    g_config.passedCarHoldFrames = carJson.value("passed_car_hold_frames",
        g_config.passedCarHoldFrames);

    // ===== 避障偏移比例 =====
    // 偏左绕行 → offset = evadeOffsetRatioLeft（贴近左边缘）
    // 偏右绕行 → offset = 1.0 - evadeOffsetRatioRight（贴近右边缘）
    g_config.evadeOffsetRatioLeft = carJson.value("evade_offset_ratio_left",
        g_config.evadeOffsetRatioLeft);
    g_config.evadeOffsetRatioRight = carJson.value("evade_offset_ratio_right",
        g_config.evadeOffsetRatioRight);

    // ===== 速度配置（四阶段各一档，随车接近逐级降低） =====

    // 【Idle 档速度】Idle 阶段视野内看到车时设置的基础速度
    // 调参：值越大通过越快但风险越高，值越小越安全但通过慢
    // 推荐：与 decision.base_speed 默认值一致或略低
    g_config.detectedSpeed = carJson.value("detected_speed", g_config.detectedSpeed);

    // 【Prepare 档速度】Prepare 观察投票阶段的速度
    // 调参：应介于 detected_speed 与 avoid_start_speed 之间，值越大接近越快但投票窗口短
    g_config.prepareSpeed = carJson.value("prepare_speed", g_config.prepareSpeed);

    // 【AvoidStart 阶段速度】进入 Start 后锁定方向绕行速度
    g_config.avoidStartSpeed = carJson.value("avoid_start_speed", g_config.avoidStartSpeed);

    // 【AvoidIn 阶段速度】进入 In 后绕行速度（进入 In 立即切换）
    g_config.avoidInSpeed = carJson.value("avoid_in_speed", g_config.avoidInSpeed);

    // ===== 躲避最短持续时间 =====
    // 进入 AvoidIn 后开始计时，满此时长才允许开始消失防抖退出；
    // AvoidIn 中丢线暂停计时，路径恢复后继续。
    // 调参：值越大避障保持越久（更保守），值越小退出越快。0=不限制。推荐 500~3000
    g_config.avoidMinDurationMs = carJson.value("avoid_min_duration_ms",
        g_config.avoidMinDurationMs);
    g_config.noRoadInCarDurationMs = carJson.value("no_road_car_min_duration_ms",
        g_config.noRoadInCarDurationMs);

    // ===== 从道路掩码剔除车辆区域 =====
    g_config.enableRemoveCarFromMask = carJson.value("enable_remove_car_from_mask",
        g_config.enableRemoveCarFromMask);

    if (carJson.contains("remove_car_hsv_yellow_lower") &&
        carJson["remove_car_hsv_yellow_lower"].is_array() &&
        carJson["remove_car_hsv_yellow_lower"].size() >= 3) {
        const auto& arr = carJson["remove_car_hsv_yellow_lower"];
        g_config.hsvCarYellowLower = cv::Scalar(arr[0], arr[1], arr[2]);
    }

    if (carJson.contains("remove_car_hsv_yellow_upper") &&
        carJson["remove_car_hsv_yellow_upper"].is_array() &&
        carJson["remove_car_hsv_yellow_upper"].size() >= 3) {
        const auto& arr = carJson["remove_car_hsv_yellow_upper"];
        g_config.hsvCarYellowUpper = cv::Scalar(arr[0], arr[1], arr[2]);
    }

    g_config.removeCarOpenSize = carJson.value("remove_car_open_size",
        g_config.removeCarOpenSize);

    // ===== 黄色掩码闭运算与最小面积门槛 =====
    // remove_car_close_size：闭运算核大小，连接车窗等黄色断裂处使车体连成整体。
    //   0/1 表示跳过闭运算，直接用原始黄色掩码。
    // remove_car_min_yellow_area：闭运算后最大黄色区域面积低于此值时视为无效，
    //   跳过车体道路补全，防止远处微小黄色噪点误触发补全。
    g_config.removeCarCloseSize = carJson.value("remove_car_close_size",
        g_config.removeCarCloseSize);
    g_config.removeCarMinYellowArea = carJson.value("remove_car_min_yellow_area",
        g_config.removeCarMinYellowArea);

    // ===== 躲避方向判定参数（检测框扩大 + 掩码质心） =====

    // box_enlarge_factor：以检测框中心为锚点把宽高扩大该倍数，
    //   框内道路像素质心代表"车附近道路区域中心"。<1 时按 1 处理（不缩小）。
    // 调参：越大框内道路像素越多、质心越稳定，但区域中心越偏远处道路。
    //   车辆占道时车体左侧或右侧的道路构成主体，质心偏向车体对侧。
    g_config.boxEnlargeFactor = std::max(1.0f, carJson.value(
        "box_enlarge_factor", g_config.boxEnlargeFactor));

    g_config.switchRightAfter = carJson.value(
        "switch_right_after", g_config.switchRightAfter);

    // fill_box_enlarge_factor：掩码填充用的检测框扩大倍数（中心不变）。
    //   以当前避障车辆检测框中心为锚点把宽高扩大该倍数，在扩大框 ROI 内
    //   提取最大道路轮廓并填充连线右下部分。小于 1 时按 1 处理（不缩小）。
    // 调参：越大覆盖车周围道路越多、填充越激进，但可能把非道路也填成道路。
    g_config.fillBoxEnlargeFactor = std::max(1.0f, carJson.value(
        "fill_box_enlarge_factor", g_config.fillBoxEnlargeFactor));

    // ===== 方向兜底 =====
    // dir_fallback_enable 开启时，第 i 次完整躲避（carCounter=i）且 i 在列表范围内：
    //   躲车方向不判定，直接读 dir_fallback[i]（0=向左避让，1=向右避让）；
    //   列表用尽后恢复自动判定。空列表视为配置非法 → 禁用兜底并告警（fast fail）。
    g_config.dirFallbackEnable = carJson.value(
        "dir_fallback_enable", g_config.dirFallbackEnable);
    g_config.dirFallback.clear();
    if (carJson.contains("dir_fallback") && carJson["dir_fallback"].is_array()) {
        for (const auto& v : carJson["dir_fallback"]) {
            if (v.is_number_integer()) g_config.dirFallback.push_back(v.get<int>());
        }
    }
    if (g_config.dirFallback.empty()) {
        g_config.dirFallbackEnable = false;
        std::cerr << "[WARN] car dir_fallback 列表为空，方向兜底已禁用，恢复自动判定"
                  << std::endl;
    }

    // ===== 岔路位置列表 =====
    // 存储每个岔路后第一辆车的 0-based 下标；sign 每次经过岔路（onForkTurn）都会
    // 推进 forkIndex 计数，仅右转（进入 RightHold）时将
    // carCounter 重置到当前岔路对应的下标，抵消右转导致的部分车多走一次造成的计数错位。
    g_config.forkCarIndices.clear();
    if (carJson.contains("fork_car_indices") && carJson["fork_car_indices"].is_array()) {
        for (const auto& v : carJson["fork_car_indices"]) {
            if (v.is_number_integer()) g_config.forkCarIndices.push_back(v.get<int>());
        }
    }

    // ===== 右转合流后躲避时间延长 =====
    // 右转至合流完成期间的车辆，以及合流完成后 afterRightDangerousMs 窗口内
    // 进入躲避的车辆，躲避最短持续时间延长为 afterRightAvoidMinMs。
    g_config.afterRightDangerousMs = carJson.value(
        "after_right_dangerous_ms", g_config.afterRightDangerousMs);
    g_config.afterRightAvoidStartDistancePx = carJson.value(
        "after_right_avoid_start_distance_px", g_config.afterRightAvoidStartDistancePx);
    g_config.afterRightAvoidMinMs = carJson.value(
        "after_right_avoid_min_ms", g_config.afterRightAvoidMinMs);

    // ===== 躲避后金币拾取窗口 =====
    // 车辆躲避完成后 coinAfterAvoidMs 毫秒内才允许调用 coin::makeLine；
    // 0=不启用该限制（保持原行为）。
    g_config.coinAfterAvoidMs = carJson.value(
        "coin_after_avoid_ms", g_config.coinAfterAvoidMs);

    // ===== 丢线回中反方向窗口 =====
    // 车辆躲避期间及躲避完成后 noRoadReverseAfterAvoidMs 毫秒内，丢线时
    // 按躲避车反方向回中；0=不启用该修正（保持现有 isRight 逻辑）。
    g_config.noRoadReverseAfterAvoidMs = carJson.value(
        "no_road_reverse_after_avoid_ms", g_config.noRoadReverseAfterAvoidMs);
}

// 返回范围 [0, 90] 度，两个向量最小锐角夹角
inline double vecAngle(const cv::Point2f& a, const cv::Point2f& b)
{
    double dot  = a.x*b.x + a.y*b.y;
    double magA = hypot(a.x, a.y);
    double magB = hypot(b.x, b.y);

    if(magA < 1e-6 || magB < 1e-6)
        return 0.0;

    double cosTheta = dot / (magA * magB);
    cosTheta = std::clamp(cosTheta, -1.0, 1.0);
    double rad = std::acos(cosTheta);
    
    if (rad > M_PI / 2) rad = M_PI - rad;
    return rad;
}

float determineAvoidDirection(const DecisionInput& input, DecisionContext& ctx)
{
    const auto& cfg = g_config;

    // ---- 兜底分支：不判断方向，直接读 dir_fallback 列表 ----
    // 兜底开启且当前车辆序号（已完整通过车辆数 carCounter）在列表范围内时，
    // 跳过下方质心+叉积自动判定，直接按列表取方向：
    //   0 → 向左避让（evadeOffsetRatioLeft），1 → 向右避让（evadeOffsetRatioRight）。
    // 列表用尽（carCounter >= size）后走原有自动判定，即"后续自动判断"。
    if (cfg.dirFallbackEnable
        && g_car.carCounter < static_cast<int>(cfg.dirFallback.size())) {
        const int dir = cfg.dirFallback[g_car.carCounter];
        return (dir == 0) ? cfg.evadeOffsetRatioLeft : cfg.evadeOffsetRatioRight;
    }

    // 车位置取检测框底边中心（原图空间，车辆接地位置）
    const cv::Point2f carBottomCenter(
        g_car.pendingCar.box.x + g_car.pendingCar.box.width * 0.5f,
        g_car.pendingCar.box.y + g_car.pendingCar.box.height);

    // 无道路掩码 → 回退默认偏左绕行（与原行为一致）
    cv::Mat roadMask = input.roadMask.clone();
    if (roadMask.empty()) return g_car.evadeOffsetRatio;

    // ---- 1. 扩大检测框（中心不变），计算框内道路掩码质心 ----
    // 以检测框中心为锚点把宽高扩大 boxEnlargeFactor 倍，框内道路像素质心
    // 代表"车附近道路区域中心"；ROI 裁剪到图像边界，防止越界访问。
    const int bw = g_car.pendingCar.box.width;
    const int bh = g_car.pendingCar.box.height;
    const float enlarge = std::max(1.0f, cfg.boxEnlargeFactor);
    const int newW = static_cast<int>(bw * enlarge);
    const int newH = static_cast<int>(bh * enlarge);
    const int cx = g_car.pendingCar.box.x + bw / 2;
    const int cy = g_car.pendingCar.box.y + bh / 2;
    cv::Rect box(cx - newW / 2, cy - newH / 2, newW, newH);
    if (g_car.phase != Phase::Prepare &&
        (box.x < 0 || box.x + box.width > roadMask.cols)) {
        return g_car.evadeOffsetRatio;  // 框超出图像边界 → 回退上次偏移比例
    }
    box &= cv::Rect(0, 0, roadMask.cols, roadMask.rows);
    if (box.width < 2 || box.height < 2) return g_car.evadeOffsetRatio;

    //使用moments求质心
    cv::Moments moments = cv::moments(roadMask(box), true);
    if (moments.m00 == 0) return g_car.evadeOffsetRatio;
    const cv::Point2f regionCenter(moments.m10 / moments.m00 + box.x, moments.m01 / moments.m00 + box.y);

    // ---- 2. 向量1 = 车点 - 道路截取区域中心 ----
    const cv::Point2f v1 = carBottomCenter - regionCenter;

    // ---- 3. 向量2 = 道路总方向（IPM 空间偏移到 0.5 后逆变换回图像坐标系的
    //                中线首尾点差，近端 → 远端即前进方向）----
    if (input.srcPathIPM.size() < 2) return g_car.evadeOffsetRatio;

    // 偏移到 0.5：目标偏移比例 0.5（道路中央，与 setOffsetRatio ratio=0.5 语义一致），
    // 目标偏移像素 = 0.5 × road_width，相对当前偏移 input.sidelineOffset 的增量为：
    //   deltaOffset = 0.5 × road_width − input.sidelineOffset
    // applyOffsetPx 失败（点过少/增量过小）时 offsetRoad 保持原中线，方向不受影响。
    std::vector<cv::Point2f> offsetRoad = input.srcPathIPM;
    const float deltaOffset = 0.5f * sideline::getRoadWidth() - input.sidelineOffset;
    sideline::applyOffsetPx(offsetRoad, input.srcPathIPM, deltaOffset);

    // 逆透视变换回图像坐标系（与向量1同空间），统一图像坐标系做叉积
    if (ctx.perspectiveMatrixInv == nullptr || ctx.perspectiveMatrixInv->empty()) {
        return g_car.evadeOffsetRatio;  // 无逆变换矩阵 → 回退默认
    }
    std::vector<cv::Point2f> offsetRoadImg;
    cv::perspectiveTransform(offsetRoad, offsetRoadImg, *ctx.perspectiveMatrixInv);
    if (offsetRoadImg.size() < 2) return g_car.evadeOffsetRatio;
    cv::Point2f front{0, 0}, back{0, 999};
    for (const auto& p : offsetRoadImg) {
        if (p.y < 0 || p.y >= input.originalImage.rows) continue;
        if (p.y > front.y) front = p;
        if (p.y < back.y) back = p;
    }
    const cv::Point2f v2 = back - front;
    if (std::hypot(v2.x, v2.y) < 1e-6) return g_car.evadeOffsetRatio;  // 方向退化

    if (vecAngle(v1, v2) < M_PI / 12) {
        return g_car.evadeOffsetRatio;  // 角度差小于 15 度 → 不判定方向，保持上次偏移比例
    }

    // ---- 4. 叉积判定向量1在向量2的左侧还是右侧 ----
    // 图像坐标 y 向下：cross = v2.x * v1.y - v2.y * v1.x
    //   cross < 0 ⟺ 向量1在向量2左侧 ⟺ 车在道路左侧 → 偏右绕
    //   cross > 0 ⟺ 向量1在向量2右侧 ⟺ 车在道路右侧 → 偏左绕
    const double cross = static_cast<double>(v2.x) * v1.y
                       - static_cast<double>(v2.y) * v1.x;
    // 死区判断：角度差小于阈值
    // const bool dead = vecAngle0To90(v1, v2) < M_PI / 
    const bool carOnLeft = (cross < 0.0);

    // // ---- 调试可视化：扩大框 + 质心 + 车点 + 向量1/向量2 ----
    // g_car.determineImage = cv::Mat::zeros(input.originalImage.size(), CV_8UC3);
    // if (!input.originalImage.empty()) {
    //     cv::Mat mask = roadMask(box).clone();
    //     cv::cvtColor(mask, mask, cv::COLOR_GRAY2BGR);
    //     mask.copyTo(g_car.determineImage(box), roadMask(box));
    //     cv::rectangle(g_car.determineImage, box, cv::Scalar(0, 255, 0), 1);
    //     cv::circle(g_car.determineImage, carBottomCenter, 3, cv::Scalar(0, 0, 255), -1);
    //     cv::circle(g_car.determineImage, regionCenter, 3, cv::Scalar(255, 0, 0), -1);
    //     cv::line(g_car.determineImage, back, front, cv::Scalar(255, 0, 0), 2);
    //     cv::line(g_car.determineImage, regionCenter, carBottomCenter, cv::Scalar(0, 0, 255), 2);
    //     for (const auto& p : offsetRoadImg) {
    //         cv::circle(g_car.determineImage, p, 2, cv::Scalar(0, 255, 255), -1);
    //     }
    // }

    // ---- 5. 反向绕行：车偏哪侧、从另一侧绕 ----
    // 车在左侧 → 偏右绕（贴近右边缘）；车在右侧 → 偏左绕（贴近左边缘）
    return carOnLeft ? cfg.evadeOffsetRatioRight : cfg.evadeOffsetRatioLeft;
}

void applyAvoid(DecisionContext& ctx, float evadeOffsetRatio)
{
    g_car.evadeOffsetRatio = evadeOffsetRatio;
    std::cout << "[car] 变线：evadeOffsetRatio = " << g_car.evadeOffsetRatio
              << ", carCounter = " << g_car.carCounter
              << std::endl;
    sideline::setOffsetRatio(g_car.evadeOffsetRatio, g_config.switchSmoothMs);
    if (evadeOffsetRatio > 0.5f
        && g_car.carCounter >= g_config.switchRightAfter) {
        ctx.sidelineDir = -1;
    }
}

/**
 * @brief 是否处于右转合流危险窗口（以进入躲避计时时刻判定）
 *
 * 右转（进入 RightHold）至合流完成（merge 回左）期间的车全部延长躲避；
 * 合流完成后，再延续 afterRightDangerousMs 窗口，窗口内进入躲避的车同样延长。
 *
 * @param nowMs 当前时间戳（判定时刻）
 * @return true=处于危险窗口（进入躲避时用 afterRightAvoidMinMs）
 */
bool inAfterRightWindow(long long nowMs)
{
    if (g_car.rightTurnStartMs < 0) return false;        // 未右转，不在窗口
    if (g_car.mergeEndMs < 0) return true;               // 右转后合流未完成 → 全程延长
    return nowMs <= g_car.mergeEndMs + g_config.afterRightDangerousMs;
}

/**
 * @brief 是否处于"车辆躲避完成后一段时间内"（金币拾取路径启用窗口）
 *
 * 供 task_decision 判断是否调用 coin::makeLine：
 *   - coinAfterAvoidMs <= 0 → 不启用该限制，恒 true（保持原行为，car 空闲即可拾取）；
 *   - 从未完成过躲避（lastAvoidEndMs < 0）→ false（无窗口起点）；
 *   - 否则窗口 = 最近一次躲避完成时刻 + coinAfterAvoidMs。
 *
 * @param nowMs 当前时间戳（task_decision 用 segTimestampMs）
 * @return true=处于躲避完成后窗口内（允许启用金币拾取路径）
 */
bool isAfterAvoidWindow(long long nowMs)
{
    if (g_config.coinAfterAvoidMs <= 0) return true;
    if (g_car.lastAvoidEndMs < 0) return false;
    return nowMs - g_car.lastAvoidEndMs <= g_config.coinAfterAvoidMs;
}

/**
 * @brief 是否处于"躲避期间或躲避完成后一段时间内"（丢线回中方向修正窗口）
 *
 * 供 task_decision 丢线回中（handleNoRoadScenario）判断方向符号：
 *   - 躲避期间（AvoidStart/AvoidIn，offset 已生效）→ 恒 true；
 *   - noRoadReverseAfterAvoidMs <= 0 → 不启用该修正，恒 false（保持 isRight 逻辑）；
 *   - 否则窗口 = 最近一次躲避完成时刻 + noRoadReverseAfterAvoidMs。
 * 窗口内 task_decision 按躲避车反方向回中（getEvadeOffsetRatio < 0.5 偏左 → 向右，
 * >= 0.5 偏右 → 向左）。
 *
 * @param nowMs 当前时间戳（task_decision 用 segTimestampMs）
 * @return true=应按躲避车反方向回中
 */
bool noRoadReverseDir(long long nowMs)
{
    if (g_car.phase == Phase::AvoidStart || g_car.phase == Phase::AvoidIn) return true;
    if (g_config.noRoadReverseAfterAvoidMs <= 0) return false;
    if (g_car.lastAvoidEndMs < 0) return false;
    return nowMs - g_car.lastAvoidEndMs <= g_config.noRoadReverseAfterAvoidMs;
}

// ============================================================================
// 统一元素接口实现
// ============================================================================

/**
 * @brief 车辆检测、方向投票与通过计数（统一元素接口 update）
 *
 * 处理流程：
 *   1. 找最近车辆，按三层距离阈值分类：prepare（外层）/ avoidStart（中层）/ avoidIn（内层）
 *   2. Idle：出现防抖确认车辆进入 prepare 距离 → Prepare（清零票数）
 *   3. Prepare：每帧判定躲避方向并投票；车辆进入 avoidStart 距离 → AvoidStart，
 *      取票数多的一侧锁定绕行方向（平票默认偏左）
 *   4. Prepare 期间车辆离开（消失防抖确认）→ 回 Idle 并清零票数
 *   5. AvoidStart：锁定方向绕行；达到 avoidIn 距离或车辆消失确认 → AvoidIn
 *   6. AvoidIn：进入即开始 avoidMinDurationMs 计时并切 avoid_in_speed；
 *      满计时后开始消失防抖，确认车辆通过 → 回 Idle 并回中
 *   7. 行人避障期间中断车辆消失防抖；AvoidIn 中丢线暂停最短持续时间计时
 *
 * @param input 决策输入（含检测结果、原始图像、道路中线、时间戳）
 * @param ctx   决策上下文（含配置、透视矩阵等）
 */
void update(const DecisionInput& input, DecisionContext& ctx)
{
    const auto& cfg = g_config;
    // 双层开关：cfg.enable（config.json 主开关）+ avoidanceEnabled（运行时开关，第一扇门后关闭）
    if (!cfg.enable || !g_car.avoidanceEnabled) {
        resetRuntime();
        return;
    }

    // ---- 丢线处理：仅 AvoidIn 中暂停最短持续时间计时 ----
    if (input.srcPath.empty()) {
        if (g_car.phase == Phase::AvoidIn && !g_car.avoidMinDurationCounter.paused()) {
            g_car.avoidMinDurationCounter.pause();
            std::cout << "[car] AvoidIn 最短持续时间计时暂停\n";
        }
        return;
    } else if (g_car.phase == Phase::AvoidIn && g_car.avoidMinDurationCounter.paused()) {
        g_car.avoidMinDurationCounter.resume();
        std::cout << "[car] AvoidIn 最短持续时间计时恢复\n";
    }

    const int imageHeight = input.originalImage.rows;

    // ---- 找最近的车辆，按三层距离阈值分类（各阶段共用）----
    // carSeen：视野内看到车（任意距离，供 Idle 档速度用）
    // prepare 距离（外层）进入观察，avoidStart 距离进入避障，avoidIn 距离进入 AvoidIn
    bool carSeen = false;
    bool carInPrepare = false;
    bool carInAvoidStartLeft = false;
    bool carInAvoidStartRight = false;
    bool carInAvoidIn = false;
    bool carInAfterRightAvoidStart = false;
    detect::Detection nearestCar;
    if (findNearestByClass(input.detections, "car", nearestCar)
        && nearestCar.box.width < 320 && nearestCar.box.height < 240) {
        carSeen = true;
        const int bottomY = nearestCar.box.y + nearestCar.box.height;
        const double dist = imageHeight - bottomY;
        // avoidIn < avoidStart < prepare（loadConfig 已钳制），故按阈值逐层判定
        if (dist < cfg.prepareDistancePx) {
            carInPrepare = true;
            carInAvoidStartLeft = (dist < cfg.avoidStartDistancePxLeft);
            carInAvoidStartRight = (dist < cfg.avoidStartDistancePxRight);
            carInAvoidIn = (dist < cfg.avoidInDistancePx);
            carInAfterRightAvoidStart = (dist < cfg.afterRightAvoidStartDistancePx);
            g_car.pendingCar = nearestCar;
            g_car.lastDistancePx = dist;
        }
    } else {
        g_car.lastDistancePx = 9999.0;
    }

    // 进入 AvoidIn 的统一动作：切阶段、开始最短持续时间计时、重置消失防抖并立即切 In 速度
    auto enterAvoidIn = [&]() {
        g_car.phase = Phase::AvoidIn;
        g_car.avoidMinDurationCounter.restart();
        // 以进入躲避计时时刻判定是否处于右转合流危险窗口（进入时一次性确定，
        // 窗口状态后续变化不影响本次躲避）：
        //   窗口内且配置了延长值 → 本次躲避最短持续时间用 afterRightAvoidMinMs；
        //   否则用默认 avoidMinDurationMs（0=不限制，语义不变）。
        g_car.avoidMinMs = (inAfterRightWindow(input.nowTimestampMs)
                            && cfg.afterRightAvoidMinMs > 0)
            ? cfg.afterRightAvoidMinMs : cfg.avoidMinDurationMs;
        g_car.disappearDebounce.close();
        // 进入 In 立即切到 avoid_in_speed；行人危险时交给 people 控速，不覆盖
        if (!people::isDangerous()) {
            control::setSpeed(cfg.avoidInSpeed);
        }
        std::cout << "[car] 进入 AvoidIn (最短持续时间="
                  << (g_car.avoidMinMs > 0 ? g_car.avoidMinMs : 0)
                  << "ms)" << std::endl;
    };

    // ================================================================
    // 四阶段状态机：Idle → Prepare → AvoidStart → AvoidIn → Idle
    // ================================================================

    switch (g_car.phase) {

    case Phase::Idle: {
        // ---- Idle 阶段：等待车辆进入 prepare 距离 ----
        // 连续 N 帧检测到车辆后才确认出现，防止 YOLO 单帧误检
        // （setState(false) 已自动复位防抖计数，无需额外 close）
        g_car.appearDebounce.setState(carInPrepare);
        if (g_car.appearDebounce.tick(cfg.appearDebounceFrames)) {
            // 防抖完成：确认车辆出现 → 进入 Prepare 阶段，清零投票
            g_car.phase = Phase::Prepare;
            g_car.evadeOffsetRatio = g_config.evadeOffsetRatioRight;  // 默认偏左绕行
            g_car.voteBalance = 0;
            g_car.idleCarSpeedApplied = false;
            g_car.disappearDebounce.close();
            std::cout << "[car] 进入 Prepare，车辆接近" << std::endl;
        }

        // ---- Idle 档速度：视野内看到车 → detected_speed ----
        // 车辆消失且已设置过该速度（且无行人危险）→ 恢复 base_speed，避免速度滞留
        if (!people::isDangerous() && !people::isGo()) {
            if (carSeen) {
                control::setSpeed(cfg.detectedSpeed);
                g_car.idleCarSpeedApplied = true;
            } else if (g_car.idleCarSpeedApplied) {
                g_car.idleCarSpeedApplied = false;
                control::setSpeed(ctx.baseSpeed, cfg.returnToCenterMs);
            }
        }
        break;
    }

    case Phase::Prepare: {
        // ---- Prepare 阶段：观察车辆，连续判定躲避方向并投票 ----

        // 车辆离开 prepare 距离 → 消失防抖确认 → 回 Idle 并清零票数
        // （Prepare 期间未改 offset，只需恢复速度，无需回中）
        g_car.disappearDebounce.setState(!carInPrepare);
        if (g_car.disappearDebounce.tick(cfg.disappearDebounceFrames)) {
            g_car.phase = Phase::Idle;
            g_car.voteBalance = 0;
            g_car.idleCarSpeedApplied = false;
            g_car.appearDebounce.close();
            control::setSpeed(ctx.baseSpeed, cfg.returnToCenterMs);
            std::cout << "[car] Prepare 车辆离开，回 Idle" << std::endl;
            break;
        }

        if (carInPrepare) {
            // 每帧判定躲避方向并投票（偏左 +1 / 偏右 -1）
            const float dir = determineAvoidDirection(input, ctx);
            g_car.voteBalance += (dir < 0.5f) ? 1 : -1;

            // 车辆进入 avoidStart 距离 → 进入 AvoidStart，按净票数符号锁定绕行方向（≥0 偏左，否则偏右）
            if (inAfterRightWindow(input.nowTimestampMs)
                ? carInAfterRightAvoidStart
                : ((carInAvoidStartLeft && g_car.voteBalance < 0) 
                   || (carInAvoidStartRight && g_car.voteBalance >= 0))
                && !people::isDangerous()
                && people::distancePx() > g_car.lastDistancePx) {
                g_car.phase = Phase::AvoidStart;
                applyAvoid(ctx,
                    g_car.voteBalance >= 0 ? g_config.evadeOffsetRatioLeft : g_config.evadeOffsetRatioRight);
                g_car.disappearDebounce.close();
                std::cout << "[car] 避障开始，进入 AvoidStart (净票数="
                          << g_car.voteBalance << ")" << std::endl;
            }

            // ---- Prepare 档速度：观察投票阶段（行人危险时跳过）----
            if (!people::isDangerous() && !people::isGo()) {
                control::setSpeed(cfg.prepareSpeed);
            }
        }
        break;
    }

    case Phase::AvoidStart: {
        // ---- AvoidStart 阶段：锁定方向绕行，达到 In 距离或消失确认后进 In ----
        if (carInAvoidStartLeft || carInAvoidStartRight) {
            float newOffset = determineAvoidDirection(input, ctx);
            if (newOffset != g_car.evadeOffsetRatio) {
                applyAvoid(ctx, newOffset);
            }
        }

        // 维持出现防抖器状态（carDetected 计算依赖 appearDebounce.state()）
        // 车辆短暂消失后重现时需重新防抖确认，防止误判
        // （setState(false) 已自动复位防抖计数，无需额外 close）
        g_car.appearDebounce.setState(carInAvoidStartLeft || carInAvoidStartRight);
        g_car.appearDebounce.tick(cfg.appearDebounceFrames);  // 忽略返回值，仅推进计数

        // carDetected = 车辆在避障距离内 且 出现防抖已完成（state=true 且不再计数）
        // 车辆消失判断统一使用 carDetected
        const bool carDetected = (carInAvoidStartLeft || carInAvoidStartRight)
            && g_car.appearDebounce.state()
            && !g_car.appearDebounce.counting();

        // 检测到车辆时设置 Start 速度（行人危险时跳过）
        if (carDetected && !people::isDangerous()) {
            control::setSpeed(cfg.avoidStartSpeed);
        }

        // ---- 条件 1：达到 avoidIn 距离 → 进入 AvoidIn ----
        if (carInAvoidIn) {
            enterAvoidIn();
            break;
        }

        // ---- 条件 2：车辆消失确认 → 进入 AvoidIn（Start 不能直接退出）----
        if (people::isDangerous()) {
            // 行人危险中断消失防抖，本帧不计消失
            g_car.disappearDebounce.close();
        } else {
            if (carDetected) {
                g_car.disappearDebounce.close();
            }
            g_car.disappearDebounce.setState(!carDetected);
            if (g_car.disappearDebounce.tick(cfg.disappearDebounceFrames)) {
                enterAvoidIn();
            }
        }
        break;
    }

    case Phase::AvoidIn: {
        // ---- AvoidIn 阶段：保持绕行，满最短持续时间后开始消失防抖 ----

        // 维持出现防抖器状态并计算 carDetected（消失判断统一使用 carDetected）
        g_car.appearDebounce.setState(carInAvoidStartLeft || carInAvoidStartRight);
        g_car.appearDebounce.tick(cfg.appearDebounceFrames);  // 忽略返回值，仅推进计数

        const bool carDetected = (carInAvoidStartLeft || carInAvoidStartRight)
            && g_car.appearDebounce.state()
            && !g_car.appearDebounce.counting();

        // 检测到车辆时维持 In 速度（行人危险时跳过；进入 In 时已立即切过一次）
        if (carDetected && !people::isDangerous()) {
            control::setSpeed(cfg.avoidInSpeed);
        }

        if (people::isDangerous()) {
            // 行人危险中断消失防抖，本帧不计消失
            // g_car.disappearDebounce.close();
        } else {
            // 车辆重新出现（carDetected=true）时中断消失防抖
            if (carDetected) {
                g_car.disappearDebounce.close();
            }

            // ---- 满最短持续时间后才开始消失防抖 ----
            // 进入 AvoidIn 后必须满实际最短持续时间（avoidMinMs，右转合流危险期内
            // 为 afterRightAvoidMinMs，否则为 avoidMinDurationMs）才启用消失防抖，
            // 防止检测闪烁导致避障被过早中断（刚避开就退出）。
            if (g_car.avoidMinMs <= 0
                || g_car.avoidMinDurationCounter.elapsed() >= g_car.avoidMinMs) {
                g_car.disappearDebounce.setState(!carDetected);
                if (g_car.disappearDebounce.tick(cfg.disappearDebounceFrames)) {
                    // 防抖完成：确认车辆已通过 → 回到 Idle 阶段
                    g_car.phase = Phase::Idle;
                    g_car.idleCarSpeedApplied = false;
                    g_car.appearDebounce.close();
                    std::cout << "[car] 避障完成，车辆已通过" << std::endl;

                    // ---- Idle 进入动作 ----
                    // 平滑切回中线 + 恢复基础速度 + 计数
                    if (!people::isActive()) {
                        std::cout << "[car] 变线：回中线，恢复基础速度" << std::endl;
                        sideline::setOffsetRatio(0.5f, cfg.returnToCenterMs);
                        control::setSpeed(ctx.baseSpeed, cfg.returnToCenterMs);
                    }
                    ctx.sidelineDir = 0;
                    g_car.lastAvoidEndMs = input.nowTimestampMs;  // 记录躲避完成时刻（金币拾取窗口起点）
                    ++g_car.carCounter;
                }
            }
        }
        break;
    }
    }
}

/**
 * @brief 是否处于活跃状态（统一元素接口 isActive）
 *
 * AvoidStart/AvoidIn 阶段视为活跃（car 走 sideline 偏移，无 Phase 2 路径操作）。
 * Prepare 阶段仅观察投票，不算活跃。
 * 供调度层判定无障碍加速（updateNoObstacleBoost）与行人/金币互斥。
 *
 * @return true = 处于避障阶段
 */
bool isActive()
{
    return g_car.phase == Phase::AvoidStart
           || g_car.phase == Phase::AvoidIn;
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

bool isAvoid()
{
    // AvoidStart/AvoidIn 阶段内始终视为危险状态（即使车辆暂时闪烁导致 carDetected 短暂为 false）
    return g_car.phase == Phase::AvoidStart
           || g_car.phase == Phase::AvoidIn;
}

bool shouldRemoveCar()
{
    return g_car.phase == Phase::Prepare
           || g_car.phase == Phase::AvoidStart
           || g_car.phase == Phase::AvoidIn;
}

bool isDisappearDebouncing()
{
    return g_car.disappearDebounce.counting();
}

float getEvadeOffsetRatio()
{
    return g_car.evadeOffsetRatio;
}

/**
 * @brief 最近一次检测到的车辆距离（统一元素接口 distancePx）
 *
 * @return 距离值（像素），未检测过时返回 9999.0
 */
double distancePx()
{
    return g_car.lastDistancePx;
}

bool isIdle()
{
    return g_car.phase == Phase::Idle;
}

// ============================================================================
// 从道路掩码剔除车辆黄色区域（Phase 2 调用）
// ============================================================================

/**
 * @brief 从道路掩码中剔除车辆黄色区域，并补全车体周围道路
 *
 * 分两阶段：
 *   1. 整图 HSV → 黄色 inRange 后先做闭运算连接车窗等断裂处，再提取面积最大
 *      轮廓作为小车区域，仅将该轮廓包围区域从道路掩码中置零，再对掩码做
 *      一次椭圆核开运算去除剔除产生的孤立噪点。
 *   2. 车体道路补全：复用闭运算后最大轮廓求最小外接矩形作为检测框
 *      （当前帧提取，无 YOLO 检测框滞后），扩大 fill_box_enlarge_factor 倍，
 *      在扩大框 ROI 内提取面积最大道路轮廓，取沿边缘顺时针距左上角最近与
 *      最远的两个边线点连线，将连线右下部分生成填充掩码，整体替换原图 ROI
 *      区域的掩码，把车体另一侧道路补全，避免车附近道路断开。
 * 阶段 2 不再依赖 YOLO 检测框，仅 Prepare/AvoidStart/AvoidIn 阶段调用（调用方
 * shouldRemoveCar() 保证）；黄色区域无效（无轮廓/面积过小）直接跳过补全，
 * 其余任一前置条件不满足时也直接返回。
 * HSV 范围、开闭运算核大小、最小面积门槛与填充框扩大倍数读取本元素内部配置。
 *
 * @param roadMask      道路掩码（CV_8UC1 二值图，原地修改）
 * @param originalImage 原始图像（BGR，须与道路掩码同尺寸）
 */
void removeCarFromRoadMask(cv::Mat& srcRoadMask, cv::Mat& dstRoadMask,
                           cv::Mat& originalImage)
{

    dstRoadMask = srcRoadMask.clone();
    
    if (!g_config.enableRemoveCarFromMask) return;
    if (srcRoadMask.empty() || originalImage.empty()) return;
    if (srcRoadMask.size() != originalImage.size()) return;

    if (!(g_car.phase == Phase::Prepare
        || g_car.phase == Phase::AvoidStart
        || g_car.phase == Phase::AvoidIn)) return;

    // 整图 HSV → 黄色 inRange
    cv::Mat hsv, yellowMask;
    cv::cvtColor(originalImage, hsv, cv::COLOR_BGR2HSV);
    cv::inRange(hsv, g_config.hsvCarYellowLower, g_config.hsvCarYellowUpper, yellowMask);

    if (cv::countNonZero(yellowMask) == 0) return;

    // ---- 闭运算连接车窗等黄色断裂处，使车体连成整体（阶段 1/2 共用）----
    // 提前到阶段 1 之前统一做一次闭运算，阶段 1 剔除与阶段 2 补全
    // 都基于闭运算后的黄色掩码，避免两处重复提取。
    cv::Mat carYellow;
    if (g_config.removeCarCloseSize > 1) {
        const int closeK = g_config.removeCarCloseSize | 1;  // 保证奇数
        // 预缓存 kernel：config 初始化后不再变化，首次创建后复用（同 removeCarOpenSize 处理）
        static cv::Mat s_closeKernel;
        static int s_cachedCloseK = 0;
        if (closeK != s_cachedCloseK) {
            s_closeKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(closeK, closeK));
            s_cachedCloseK = closeK;
        }
        cv::morphologyEx(yellowMask, carYellow, cv::MORPH_CLOSE, s_closeKernel);
    } else {
        carYellow = yellowMask;  // 配置为 0/1 时跳过闭运算，直接用原始黄色掩码
    }

    // ---- 提取闭运算后黄色掩码的最大轮廓作为小车区域（阶段 1/2 共用）----
    // 赛道无其他黄色物品，面积最大轮廓必为小车。仅将该轮廓包围区域
    // （填充轮廓内部，覆盖车窗等非黄色像素）从道路掩码中剔除，
    // 其余黄色区域保持不动。最大轮廓面积低于门槛时视为无效黄色，跳过。
    std::vector<std::vector<cv::Point>> yellowContours;
    cv::findContours(carYellow, yellowContours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (yellowContours.empty()) return;
    auto largestYellowIt = std::max_element(yellowContours.begin(), yellowContours.end(),
        [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    if (cv::contourArea(*largestYellowIt) < g_config.removeCarMinYellowArea) return;

    // ---- 阶段 1：道路掩码中仅最大轮廓区域像素清零 ----
    cv::Mat carRegionMask = cv::Mat::zeros(carYellow.size(), CV_8UC1);
    cv::drawContours(carRegionMask, yellowContours,
        static_cast<int>(std::distance(yellowContours.begin(), largestYellowIt)),
        cv::Scalar(255), cv::FILLED);
    srcRoadMask.setTo(0, carRegionMask);

    dstRoadMask = srcRoadMask.clone();

    // 开运算去除剔除产生的孤立噪点和毛刺
    if (g_config.removeCarOpenSize > 1) {
        const int k = g_config.removeCarOpenSize | 1;  // 保证奇数
        // 预缓存 kernel：config 初始化后不再变化，首次创建后复用，避免每帧 getStructuringElement
        static cv::Mat s_removeCarKernel;
        static int s_cachedCarOpenK = 0;
        if (k != s_cachedCarOpenK) {
            s_removeCarKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
            s_cachedCarOpenK = k;
        }
        cv::morphologyEx(srcRoadMask, srcRoadMask, cv::MORPH_OPEN, s_removeCarKernel);
    }

    // ============================================================================
    // 阶段 2：车体道路补全（黄色掩码外接矩形 → 最大轮廓 → 边线两点连线填充右下）
    // ============================================================================
    // 剔除黄色后车体位置在掩码中成为空洞，导致车附近道路断开、干扰巡线。
    // 检测框由当前帧黄色掩码闭运算后最大区域的最小外接矩形得到（无 YOLO 检测框
    // 滞后），以此为基准扩大 fill_box_enlarge_factor 倍，在扩大框 ROI 内
    // 提取面积最大道路轮廓，取沿边缘顺时针距左上角最近与最远的两个边线点连线，
    // 将连线右下部分生成填充掩码，整体替换原图 ROI 区域的掩码，补全车另一侧道路。
    // 任一前置条件不满足（无效框 / ROI 过小 / 无轮廓 / 候选不足）直接返回。

    if (g_car.evadeOffsetRatio < 0.5f) return;

    // ---- 0. 复用闭运算后最大轮廓的最小外接矩形作为车辆检测框 ----
    // 阶段 1 已对黄色掩码闭运算并提取最大轮廓（当前帧，无 YOLO 检测框
    // 滞后），此处直接求其轴对齐最小外接矩形作为检测框。
    const cv::Rect carBox = cv::boundingRect(*largestYellowIt);

    // ---- 1. 以检测框中心为锚点扩大，并裁剪到图像边界 ----
    const float enlarge = std::max(1.0f, g_config.fillBoxEnlargeFactor);
    const int newW = static_cast<int>(carBox.width * enlarge);
    const int newH = static_cast<int>(carBox.height * enlarge);
    const int cx = carBox.x + carBox.width / 2;
    const int cy = carBox.y + carBox.height / 2;
    cv::Rect box(cx - newW / 2, cy - newH / 2, newW, newH);
    box &= cv::Rect(0, 0, dstRoadMask.cols, dstRoadMask.rows);
    if (box.width < 3 || box.height < 3) return;

    // ROI 视图：原地修改直接写回 roadMask
    cv::Mat roi = dstRoadMask(box);
    const int lastCol = roi.cols - 1;
    const int lastRow = roi.rows - 1;

    // ---- 2. 提取扩大框 ROI 内面积最大的外轮廓（clone 避免 findContours 污染）----
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(roi.clone(), contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);
    if (contours.empty()) return;
    auto largestIt = std::max_element(contours.begin(), contours.end(),
        [](const std::vector<cv::Point>& a, const std::vector<cv::Point>& b) {
            return cv::contourArea(a) < cv::contourArea(b);
        });
    const auto& largest = *largestIt;
    if (largest.size() < 2) return;

    // ---- 3. 收集落在扩大框边线附近（容差内）的轮廓点，按最近边归属 ----
    constexpr int kEdgeTolPx = 2;                  // 边线附近容差（像素）
    struct EdgePoint { cv::Point pt; int edge; };  // 0=上 1=下 2=左 3=右
    std::vector<EdgePoint> cand;
    cand.reserve(largest.size());
    for (const cv::Point& p : largest) {
        const int dyTop = p.y;
        const int dyBottom = lastRow - p.y;
        const int dxLeft = p.x;
        const int dxRight = lastCol - p.x;
        const int minDist = std::min({dyTop, dyBottom, dxLeft, dxRight});
        if (minDist > kEdgeTolPx) continue;        // 不在任何边附近，跳过
        // 角点就近归属一条边，避免同点被多条边重复计数
        int edge;
        if (minDist == dyTop)           edge = 0;
        else if (minDist == dyBottom)   edge = 1;
        else if (minDist == dxLeft)     edge = 2;
        else                            edge = 3;
        cand.push_back({p, edge});
    }
    if (cand.size() < 2) return;

    // ---- 4. 按"从左上角顺时针沿边缘到达此点的距离"取最近点与最远点 ----
    // 距离定义：沿扩大框边缘从左上角 (0,0) 顺时针走到该点所经过的边长：
    //   上边 x；右边 w+y；下边 w+h+(w-x)；左边 2w+h+(h-y)。
    auto edgeDist = [&](const EdgePoint& e) -> long long {
        switch (e.edge) {
            case 0:  return e.pt.x;                                            // 上边
            case 3:  return (long long)lastCol + e.pt.y;                       // 右边
            case 1:  return (long long)lastCol + lastRow + (lastCol - e.pt.x); // 下边
            default: return 2LL * lastCol + lastRow + (lastRow - e.pt.y);      // 左边
        }
    };
    auto nearestIt = std::min_element(cand.begin(), cand.end(),
        [&](const EdgePoint& a, const EdgePoint& b) { return edgeDist(a) < edgeDist(b); });
    auto farthestIt = std::max_element(cand.begin(), cand.end(),
        [&](const EdgePoint& a, const EdgePoint& b) { return edgeDist(a) < edgeDist(b); });
    if (nearestIt == farthestIt) return;           // 最近点与最远点重合，无法连线
    const cv::Point p1 = nearestIt->pt;            // 顺时针边缘距离最近点
    const cv::Point p2 = farthestIt->pt;           // 顺时针边缘距离最远点

    // ---- 5. 连线填充右下部分，整体替换原图 ROI 区域的掩码 ----
    // pA 更左上、pB 更右下，v 指向右下；叉积 cross(p)=v.x*(p.y-pA.y)-v.y*(p.x-pA.x)。
    // 以 ROI 右下角点符号为基准，先在与原图隔离的填充掩码上把连线右下部分置为道路，
    // 再整体复制回原图 roadMask 的 ROI 区域，确保填充真正写回掩码。
    const bool p1First = (p1.x + p1.y <= p2.x + p2.y);
    const cv::Point2f pA = p1First ? cv::Point2f(p1) : cv::Point2f(p2);
    const cv::Point2f pB = p1First ? cv::Point2f(p2) : cv::Point2f(p1);
    const cv::Point2f v = pB - pA;
    if (std::hypot(v.x, v.y) < 1.0) return;        // 两点退化重合，无法连线
    const float corner = v.x * (lastRow - pA.y) - v.y * (lastCol - pA.x);
    cv::Mat fillMask = cv::Mat::zeros(roi.size(), CV_8UC1);   // 填充掩码：全 0，右下部分置道路
    for (int y = 0; y < fillMask.rows; ++y) {
        uchar* row = fillMask.ptr<uchar>(y);
        for (int x = 0; x < fillMask.cols; ++x) {
            const float c = v.x * (y - pA.y) - v.y * (x - pA.x);
            const bool fill = (corner >= 0) ? (c >= 0) : (c <= 0);
            if (fill) row[x] = 255;
        }
    }
    fillMask.copyTo(dstRoadMask(box));                // 用填充掩码整体替换原图 ROI 区域的掩码

    // cv::Mat vis = originalImage.clone();
    // cv::rectangle(vis, box, cv::Scalar(0, 255, 0), 1);
    // cv::circle(vis, pA + cv::Point2f(box.x, box.y), 3, cv::Scalar(255, 0, 0), -1);
    // cv::circle(vis, pB + cv::Point2f(box.x, box.y), 3, cv::Scalar(0, 0, 255), -1);  
    // std::vector<std::vector<cv::Point>> fillContours{*largestYellowIt};
    // cv::drawContours(vis, fillContours, 0, cv::Scalar(0, 255, 255), -1);
    // cv::line(vis(box), pA, pB, cv::Scalar(255, 255, 0), 1);
    // cv::imshow("car_remove_debug", vis);
    // cv::waitKey(1);
}

void drawDebug(cv::Mat& originalImage)
{
    if (!originalImage.empty() && !g_car.determineImage.empty()
        && (g_car.phase != Phase::Idle)) {
        cv::Mat mask;
        cv::cvtColor(g_car.determineImage, mask, cv::COLOR_BGR2GRAY);
        g_car.determineImage.copyTo(originalImage, mask);
    }
}

/**
 * @brief sign 经过岔路（冷却完成）时的岔路计数器处理
 *
 * 赛道存在岔路，岔路可能左转也可能右转：
 *   - 右转后部分车会多走一次，导致 carCounter 虚增、与 dir_fallback 兜底方向
 *     预期错位，需把 carCounter 重置到当前岔路后第一辆车的 0-based 下标
 *     （forkCarIndices[forkIndex]），使岔路后车辆的兜底方向从该下标重新对齐；
 *     同时启动右转合流危险窗口计时（rightTurnStartMs = nowMs）。
 *   - 左转无"多走一次"错位，只计数不重置。
 * 无论左转右转，经过一个岔路都会把 forkIndex +1，保证岔路序号与列表索引
 * 一一对应，后续右转重置时能取到正确的岔路下标。
 * 路牌停车识别期间无车辆躲避（carCounter 不会在重置后立即变化），故直接赋值即正确。
 *
 * 调用时机：sign 识别完成、冷却完成瞬间（每辆车仅一次）：右转进入 RightHold 前
 * 传 true，左转结束路牌流程前传 false。
 * 岔路计数（carCounter 重置 / forkIndex 推进）仅在列表有效范围内生效；
 * 右转危险窗口计时与岔路列表无关，列表为空/越界时照常启动（fast fail）。
 *
 * @param isRightTurn true=右转（重置计数器 + 推进计数 + 启动危险窗口），
 *                    false=左转（仅推进计数）
 * @param nowMs       当前时间戳（右转时记录为危险窗口起点）
 */
void onForkTurn(bool isRightTurn, long long nowMs)
{
    // 岔路列表有效：非空且 forkIndex 未越界（空列表/越界时计数不生效）
    const bool forkListValid = !g_config.forkCarIndices.empty()
        && g_car.forkIndex < static_cast<int>(g_config.forkCarIndices.size());

    if (isRightTurn) {
        // 右转：重置计数器 + 启动右转合流危险窗口（合流未完成标志复位）。
        // 危险窗口计时与岔路列表无关，即使列表为空/越界也照常启动。
        if (forkListValid) {
            g_car.carCounter = g_config.forkCarIndices[g_car.forkIndex];
            std::cout << "[car] 右转岔路，车辆计数器重置到 " << g_car.carCounter << std::endl;
        }
        g_car.rightTurnStartMs = nowMs;
        g_car.mergeEndMs = -1;
    } else {
        // 左转：仅推进岔路计数（不重置、不启动危险窗口）
        std::cout << "[car] 左转岔路，岔路计数推进" << std::endl;
    }
    if (forkListValid) ++g_car.forkIndex;
}

/**
 * @brief 合流完成（merge 2→1 汇入回左 / 超时兜底回左）时调用
 *
 * 记录合流完成时刻 mergeEndMs。右转至合流完成期间的车辆已全程延长躲避；
 * 合流完成后，进入躲避的车辆在 afterRightDangerousMs 窗口内仍延长
 * （见 inAfterRightWindow）。
 *
 * @param nowMs 合流完成时刻
 */
void onRightMergeEnd(long long nowMs)
{
    if (g_car.rightTurnStartMs < 0) return;   // 未处于右转流程，忽略
    g_car.mergeEndMs = nowMs;
    std::cout << "[car] 合流完成，记录合流时刻 " << nowMs << std::endl;
}

void setEnable(bool enable)
{
    if (g_car.avoidanceEnabled != enable) {
        g_car.avoidanceEnabled = enable;
        std::cout << "[car] 避障 " << (enable ? "启用" : "禁用") << std::endl;
    }
}

std::string debugText()
{
    char buf[128];
    snprintf(buf, sizeof(buf), "%s(%d) Dist=%.1f AvoidDir=%s AvoidTime=%.2fs",
        phaseName(g_car.phase),
        g_car.carCounter,
        g_car.lastDistancePx,
        g_car.evadeOffsetRatio < 0.5f ? "LEFT" : "RIGHT",
        g_car.avoidMinDurationCounter.elapsed() / 1000.0);
    return std::string(buf);
}

bool canAvoidPeople()
{
    return g_car.phase == Phase::AvoidStart
           || g_car.phase == Phase::AvoidIn
           || g_car.lastDistancePx > people::distancePx();
}

bool noRoadInAvoidingCar()
{
    return g_car.phase == Phase::AvoidIn
           || g_car.avoidMinDurationCounter.elapsed() < g_config.noRoadInCarDurationMs;
}

}  // namespace car
}  // namespace elements
