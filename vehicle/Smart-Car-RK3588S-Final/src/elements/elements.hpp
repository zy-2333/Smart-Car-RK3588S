#pragma once

#include <vector>

#include <opencv2/core.hpp>

#include "perception/rknn_ppyoloe_pool.hpp"

#include "nlohmann/json.hpp"

struct AppContext;
struct DecisionContext;

namespace elements {

// 决策的输入，可以根据需要调整
struct DecisionInput
{
    const std::vector<detect::Detection>& detections; // 当前帧的检测结果
    const cv::Mat& originalImage;                            // 原始图像
    const std::vector<cv::Point2f>& srcPath;                  // 源路径（图像空间浮点）
    long long nowTimestampMs;                                // 当前时间戳
    // Phase 2 巡线时预计算的道路中线 X 坐标查找表，Phase 1 各元素直接复用。
    // 由 PathSnapshot 持有，生命周期覆盖整个 Phase 1 消费过程。
    const std::vector<float>& pathXLookup;
    // 生成此快照时的 sideline offset_pixels（来自 PathSnapshot::sideline_offset）。
    // Phase 1 coin 元素用此值替代 sideline::getOffsetPx()，保证偏移基准与道路中线一致。
    float sidelineOffset = 0.0f;
    // Phase 2 预缓存的 IPM 空间道路中线（来自 PathSnapshot::pathIPM）。
    // Phase 1 各元素直接复用，避免每帧重复 cv::perspectiveTransform 正向变换。
    // 生命周期由 PathSnapshot 保证，Phase 1 消费期间有效。
    const std::vector<cv::Point2f>& srcPathIPM;
    // Phase 2 预缓存的道路分割掩码（CV_8UC1，原图空间，来自 PathSnapshot::road_mask）。
    // Phase 1 躲避方向判定用（car 元素按掩码分析障碍车两侧自由空间）。
    // 生命周期由 PathSnapshot 保证，Phase 1 消费期间有效。无道路时为空。
    const cv::Mat& roadMask;
};

// ============================================================
// 调度层 —— decisionWorker 通过以下函数操作所有元素
//
// 双体系架构（正交设计）：
//   体系B（检查点）：door + sign → 速度控制（经 control::setSpeed 直接调速）
//   体系A（避障）：  car + people + coin → sideline 偏移 + 附加速度
// ============================================================

// Phase 1 入口：所有元素用检测数据更新状态机（有检测时调用）
// 体系A（car/people/coin）和体系B（sign）同时更新
void updateAllElements(const DecisionInput& input, DecisionContext& ctx);

// Phase 2 入口：无障碍加速（视野中无 car/people 活跃避障时切换到 boost 速度）
// 元素路径偏移已在 Phase 1 update 内经 sideline::setOffsetRatio 生效，
// Phase 2 不再有元素级路径改写，此函数仅管理加速状态切换。
void updateNoObstacleBoost(DecisionContext& ctx);

// ============================================================
// 各元素统一接口 —— 每个元素各自实现以下 3 个函数：
//   update:  有检测时调用，提取目标 + 更新状态机 + 计算偏移
//            （含超时检查，Phase 1 每轮调用，替代原 tick 逻辑）
//   isActive:是否处于活跃避障状态（供其他元素交叉安全检查）
//   distancePx: 最近检测距离（供其他元素交叉判断）
// 注：apply 已移除 —— 路径偏移全部经 sideline::setOffsetRatio 在 update 内
//     生效，Phase 2 无元素级路径改写。
// ============================================================

namespace car {

// 车辆避障配置已内部化至 element_car.cpp（仅本元素 cpp 可见）

// 配置加载：从 config.json 读取并写入本元素内部配置单例
void loadConfig(const nlohmann::json& carJson);

// ---- 统一元素接口 ----
void update(const DecisionInput& input, DecisionContext& ctx);
bool isActive();
double distancePx();
// 是否启用（config.json 总开关，供调度层判定）
bool isEnabled();
// 是否检测到近距离危险车辆（供其他元素安全检查）
bool isAvoid();
// 是否处于消失防抖阶段（车辆已消失，等待确认中）
bool isDisappearDebouncing();
// 当前躲避偏移比例（0.1=偏左绕行，0.9=偏右绕行），供其他元素同步方向
float getEvadeOffsetRatio();

/**
 * @brief 从道路掩码中剔除车辆黄色区域，并补全车体周围道路
 *
 * 分两阶段：1) 整图 HSV 黄色提取，将道路掩码中对应像素置零并开运算去噪；
 *           2) 以当前避障车辆检测框为中心扩大 fill_box_enlarge_factor 倍，
 *              在扩大框 ROI 内提取面积最大道路轮廓，取沿边缘顺时针距左上角最近
 *              与最远的两个边线点连线，将连线右下部分生成填充掩码，整体替换
 *              原图 ROI 区域的掩码。
 * 阶段 2 依赖当前避障车辆检测框，仅应在 shouldRemoveCar() 为 true 时调用。
 *
 * @param srcRoadMask   源道路掩码（CV_8UC1 二值图，原地修改）
 * @param dstRoadMask   目标道路掩码（CV_8UC1 二值图，输出结果）
 * @param originalImage 原始图像（BGR，与道路掩码同坐标系）
 */
void removeCarFromRoadMask(cv::Mat& srcRoadMask, cv::Mat& dstRoadMask,
                           cv::Mat& originalImage);

void drawDebug(cv::Mat& originalImage);

// ---- 避障运行时开关 ----
// 第一扇门通过后 setEnable(false) 关闭避障。
void setEnable(bool enable);

std::string debugText();

bool canAvoidPeople();

bool noRoadInAvoidingCar();

bool isIdle();

// sign 经过岔路（冷却完成）时调用，传入转向方向与当前时间戳：
//   true=右转：车辆计数器重置到当前岔路后第一辆车下标，抵消右转导致的部分车
//              多走一次造成的计数错位，并启动右转合流危险窗口计时
//   false=左转：仅推进岔路计数（不重置）
// 左右转都会推进计数，保证岔路序号与列表索引一一对应
void onForkTurn(bool isRightTurn, long long nowMs);

// 合流完成（merge 2→1 汇入回左 / 超时兜底回左）时调用：
// 记录合流完成时刻；右转至合流期间的车辆已全程延长躲避，
// 合流完成后 after_right_dangerous_ms 窗口内进入躲避的车辆仍延长
void onRightMergeEnd(long long nowMs);

// 是否处于"车辆躲避完成后一段时间内"（金币拾取路径启用窗口），
// 供 task_decision 判断是否调用 coin::makeLine；0=不启用该限制（恒 true）
bool isAfterAvoidWindow(long long nowMs);

// 是否处于"躲避期间或躲避完成后一段时间内"（丢线回中方向修正窗口），
// 供 task_decision 丢线回中时按躲避车反方向回中；0=不启用该修正（恒 false）
bool noRoadReverseDir(long long nowMs);

}  // namespace car

namespace people {

// ============================================================================
// 【行人避障功能】行人避障参数（五阶段状态机）已内部化至 element_people_onlystop.cpp
// 阶段：Idle → Prepare → Danger → Stop → Go → Idle
// ============================================================================

// 配置加载：从 config.json 读取并写入本元素内部配置单例
void loadConfig(const nlohmann::json& peopleJson);

// ---- 统一元素接口 ----
void update(const DecisionInput& input, DecisionContext& ctx);
bool isActive();
double distancePx();
// 是否启用（config.json 总开关，供调度层判定）
bool isEnabled();
// 是否检测到危险距离内的行人（危险期，供其他元素安全检查）
bool isDangerous();
// 是否可以拾取金币
bool canPickCoins();

bool canRotateKGain();

bool canCoinRecover();

bool isGo();

bool isIdle();

/**
 * @brief 无道路中线时的行人速度决策（丢线回中分支）
 *
 * 无道路时 people 状态机不工作（update 因 srcPath 不足直接重置），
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
int noRoadSpeed(const std::vector<detect::Detection>& detections, int imgHeight);

// ---- 避障运行时开关 ----
// 第一扇门通过后 setEnable(false) 关闭避障。
void setEnable(bool enable);

std::string debugText();

/**
 * @brief 行人危险期金币偏移过滤（防金币抖动频繁触发阻挡重置）
 *
 * 行人 Danger/Stop（dangerous）期间，金币仍会每帧设置 sideline 偏移，
 * 若金币偏移抖动，会造成 Stop 阶段"偏移变化超过 block_reset_delta_offset
 * → 重置阻挡状态"被反复触发，阻挡确认无法收敛。
 * 本函数收集窗口内的金币偏移：仅当窗口内跨度小于 coinOffsetMaxSpan
 * 且平均值与原道路偏移（input.sidelineOffset / roadWidth）之差的绝对值
 * 大于 block_reset_delta_offset 时，才允许将偏移设置为此平均值（并重置
 * 窗口）；否则返回原道路偏移比例，保持道路偏移稳定。非危险期原样透传。
 *
 * @param input       决策输入（含原道路偏移 sidelineOffset，单位像素）
 * @param offsetRatio 金币计算出的目标偏移比例（newOffset / roadWidth）
 * @return 实际应用的道路偏移比例
 */
float computeOffsetRatio(const DecisionInput& input, float offsetRatio);

// sign 经过岔路（冷却完成）时调用，右转将行人计数器 count 重置到当前岔路后
// 第一个行人（forkPersonIndices[forkIndex]），左转仅推进岔路计数，
// 使慢速兜底列表(slow_fallback)索引与岔路后行人对齐（复刻 car::onForkTurn 机制）
void onForkTurn(bool isRightTurn, long long nowMs);

}  // namespace people

namespace coin {

// ============================================================================
// 【金币拾取功能】近处 IPM sideline offset
//
// 近处金币（距道路中线 enter/exit 双阈值滞回，IPM 空间）：
//   Phase 1 (update): YOLO 检测 "coin" → IPM 变换 → 带符号距离计算 →
//                     弧长排序双金币跟踪偏向（nearest_arc）→ EMA 总偏移平滑 →
//                     sideline::setOffsetRatio() 控制巡线偏移
//   Phase 2:          无路径操作（偏移已通过 sideline 在提取中线时生效）
//   无状态机，零延迟，仅 hasCoin + 丢失防抖。
//   双阈值滞回：新金币须进入 enter 范围才获取；已跟踪金币在 exit 范围内即保留，
//   缓解阈值边缘金币反复跳变导致的丢帧/重获取。
//   金币拾取参数已内部化至 element_coin.cpp。
// ============================================================================

// 配置加载：从 config.json 读取并写入本元素内部配置单例
void loadConfig(const nlohmann::json& coinJson);

// ---- 统一元素接口 ----
void update(const DecisionInput& input, DecisionContext& ctx);
bool isActive();
double distancePx();
// 是否启用（config.json 总开关，供调度层判定）
bool isEnabled();

// ---- 状态管理 ----
void setEnable(bool enable);

void setOffsetRange(float minOffsetRatio, float maxOffsetRatio);
void resetOffsetRange();  // 重置为默认范围（-999~999）

bool isTracking();
bool shouldMakeLine(long long ts);
bool makeLine(std::vector<cv::Point2f>& outputImgPath, const DecisionContext& ctx);

std::string debugText();

}  // namespace coin

namespace go_and_stop {

// ============================================================================
// 【起终点标牌检测 + 导航】检测 go_and_stop 标牌和 door，HSV 色相区分 GO/STOP
//
// 工作原理：
//   Phase 1 (update): YOLO 检测 "go_and_stop" + "door" →
//                     标牌框 HSV 色相判定 GO/STOP →
//                     标牌靠近判定 → 停车条件判定
//   Phase 2 (apply):  生成标牌靠近导航 / 门导航路径
//
// GO/STOP 区分（通过标牌框内平均 H 色相值）：
//   - 框面积 >= stop_min_area 时计算 HSV 均值，H 在 STOP 范围内 → isStop=true
//   - H 不在 STOP 范围内 → GO（起点标牌）
//   - 色相环绕：stop_h_lower > stop_h_upper 时使用 OR 逻辑（如红色 H ∈ [160,180]∪[0,10]）
//   - RacePhase::In 状态下 markCloseToBottom + isStop → Stop
//   - RacePhase::Start 状态下忽略 go_and_stop，只使用门导航
//
// Phase 2 导航优先级：
//   标牌靠近导航（标牌可见+markCloseToBottom） > 门导航（门+标牌可见）
//   识别参数已内部化至 element_go_and_stop.cpp。
// ============================================================================

// 配置加载：从 config.json 读取并写入本元素内部配置单例
void loadConfig(const nlohmann::json& gasJson);

// ---- Phase 1 子流程 ----
// 由 decisionWorker 在每帧 YOLO 检测结果到达时调用（独立于 pathCache 匹配）。
// 仅做标牌检测 + door 检测 + HSV STOP 判定 + 停车条件判定。
// originalImage: 原始图像（BGR），用于提取标牌框区域 HSV 判定 GO/STOP。
void update(const std::vector<detect::Detection>& detections,
            long long nowMs, int imgHeight,
            const cv::Mat& originalImage,
            DecisionContext& ctx);
// 是否启用（config.json 总开关）
bool isEnabled();

// ---- Phase 2 子流程（通过 AppContext* 访问 sendQueue / decisionContext） ----

// Phase 2 统一入口：标牌靠近导航 / 门导航。只导航，不负责退出程序。
// hasPath=true 表示已生成导航路径，caller 推送 pathCache 并跳过后续分支。
void navigateMarkClose(AppContext* ctx, const cv::Size& imgSize,
                       std::vector<cv::Point2f>& outputImgPath,
                       bool& hasPath);

// 无道路时的门/标牌导航，返回 true 表示已生成路径
bool navigateWhenNoRoad(AppContext* ctx, const cv::Size& imgSize,
                        std::vector<cv::Point2f>& outputImgPath);

// ---- 状态查询 ----
bool isMarkValid();
bool isMarkCloseToBottom();
bool isDoorValid();
bool isStop();

// ---- 状态重置 ----
// 清除所有运行时状态（标牌/门检测 + markCloseToBottom），
// 用于 Start→In 转换时避免 Start 阶段累积的残留状态导致误判
void reset();

// ---- 首次行人完成通知 ----
// 由 people 元素在首次完成行人避障（活跃→Idle）后调用。
// 设置后门计数（doorPassCount）才开始累加，避免门前/门后发车的不一致。
void notifyFirstPeopleDone();

}  // namespace go_and_stop

namespace sign {

// ============================================================================
// 【路牌识别功能】停车等待 + 面积阈值渐进 + Stop 停车识别
//
// 工作原理（渐进式）：
//   车辆接近路牌过程中，先停车等固定延时，再蠕行接近，最后停车识别：
//     Stage 1 慢速停车 (area >= slow_area)：setSpeed(0) 停车等 slowStopDelayMs
//     Stage 2 慢速蠕行 (延时结束)：setSpeed(slowSpeed) 蠕行接近
//     Stage 3 停车识别 (area >= stop_area)：停车 + 推送路牌 ROI → OCR+LLM 识别方向
//              Stop 阶段面积保持车距（停走控制，参考行人 Stop 逻辑）：
//                面积 < stop_area → slow_speed 前进逼近
//                面积 > back_area  → slow_speed 倒车保持安全距离
//                [stop_area, back_area] 安全窗口 → 完全停车
//   识别完成后 → 设置 roadDirection → 冷却期 → 恢复巡线
//
//   Phase 1 (update): YOLO 检测 "sign" → 面积判定 → SlowStop 停车等待 →
//                     延时结束蠕行 → Stop 停车识别 + 保持车距 → 检查识别结果
//   Phase 2:          无路径操作（速度控制全部在 update 内经 setSpeed 生效）
//
// 归属体系：体系B（检查点），控制速度 + 行驶方向。
// 不参与避障优先级竞争（isActive 始终 false）。
//   识别参数已内部化至 element_sign.cpp。
// ============================================================================

// 配置加载：从 config.json 读取并写入本元素内部配置单例
void loadConfig(const nlohmann::json& signJson);

// ---- 统一元素接口 ----
void update(const DecisionInput& input, DecisionContext& ctx);
bool isActive();
double distancePx();
// 是否启用（config.json 总开关）
bool isEnabled();
// 是否处于右转后的右道保持阶段（RightHold，回左倒计时中）。
// task_shared 据此强制直行角度，避免回左倒计时结束前提前转向。
bool isRighting();

bool isIdle();

/**
 * @brief 右转期间（RightHold）过滤异常中线：剔除近端段斜率绝对值过小的横线干扰
 *
 * task_decision Phase 2 提取中线后、选路前调用，仅当 sign 处于 RightHold
 * （isRighting()）且已启用（enable 总开关 + righting_min_slope > 0）时生效。
 * 对每条中线从近端（底边侧）起按等步长 righting_slope_step 稀疏取点，
 * 最多取 righting_slope_window 个点做最小二乘拟合，
 * |拟合斜率| < righting_min_slope 视为接近水平的横线，从列表中剔除。
 * 全部剔除后 centerLines 为空 → task_decision 自然回退丢线处理。
 *
 * @param[in,out] centerLines IPM 空间中线列表（原地剔除不合格线）
 */
void filterRightingCenterlines(std::vector<std::vector<cv::Point2f>>& centerLines);

std::string debugText();

}  // namespace sign

}  // namespace elements
