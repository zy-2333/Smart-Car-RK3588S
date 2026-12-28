#include "elements/elements.hpp"

#include "control/control.hpp"
#include "elements/decision_config.hpp"

namespace elements {

// ============================================================
// 调度层实现
//
// 体系A（car/people/coin）与体系B（sign）的路径/速度控制
// 均在各元素 update（Phase 1）内经 sideline::setOffsetRatio 与
// control::setSpeed 直接生效，Phase 2 不再有元素级路径改写。
// ============================================================

/**
 * @brief Phase 1 入口：所有元素用检测数据更新状态机
 *
 * 由 decisionWorker 在检测帧匹配成功后调用。
 * 所有元素同时接收检测数据，各自提取关心的目标并更新内部状态。
 * 元素间的互斥（如车辆避障期间暂停金币/行人）由各元素内部
 * 交叉调用 isAvoid / isDangerous / canPickCoins 自行协调。
 *
 * @param input 决策输入（含检测结果、道路中线、原始图像、时间戳）
 * @param ctx 决策上下文
 */
void updateAllElements(const DecisionInput& input, DecisionContext& ctx)
{
    // 体系A：避障元素更新
    car::update(input, ctx);

    // 行人避障：停车等待策略
    people::update(input, ctx);

    coin::update(input, ctx);

    // 体系B：路牌识别（检查点，控制速度 + 行驶方向）
    sign::update(input, ctx);
}

/**
 * @brief Phase 2 入口：无障碍加速
 *
 * 视野中没有活跃的汽车/行人避障时，切换到指定的高速度：
 *   - 通过 control::setSpeed() 切换到 boost_speed
 *   - control::setSpeed() 内部调用 updatePdParams() 刷新 PD 参数
 *   - 有障碍时通过 control::setSpeed() 恢复 baseSpeed
 *   - 仅在状态切换时操作，避免每帧重复设置
 *
 * 生效条件：
 *   1. 功能开关已启用（enable_no_obstacle_boost = true）
 *   2. car/people 均未处于活跃避障状态（isActive() 为 false）
 *
 * 注意：金币拾取不阻断加速（金币不构成安全威胁，且不调节速度）。
 * currentObstacle 优先级体系已移除，car/people 活跃判定直接内联查询。
 *
 * @param dc 决策上下文
 */
void updateNoObstacleBoost(DecisionContext& dc)
{
    // 当前是否有 car/people 活跃避障（任一活跃即阻断加速）
    const bool obstacleActive =
        (car::isEnabled() && car::isActive())
        || (people::isEnabled() && people::isActive());

    if (dc.decisionConfig.enableNoObstacleBoost && !obstacleActive) {
        // 满足加速条件
        if (!dc.boostActive) {
            // 首次进入加速：切换到 boost 速度
            control::setSpeed(dc.decisionConfig.noObstacleBoostSpeed);
            dc.boostActive = true;
        }
    } else if (dc.boostActive) {
        // 退出加速：恢复原始速度
        control::setSpeed(dc.baseSpeed);
        dc.boostActive = false;
    }
}

}  // namespace elements
