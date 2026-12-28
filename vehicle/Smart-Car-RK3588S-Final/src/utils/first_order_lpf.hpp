#pragma once

#include <algorithm>

/**
 * ============================================================
 *  一阶低通滤波器（EMA 指数加权滑动平均）
 *
 *  公式：state = alpha × input + (1 - alpha) × state
 *  alpha = 1.0 时无滤波（直通），值越小平滑越强。
 *
 *  模板参数 T：滤波值类型（float / double）。
 *  首次 filter() 调用自动初始化状态为输入值，reset() 重置。
 * ============================================================
 */
template <typename T>
class FirstOrderLpf
{
public:
    explicit FirstOrderLpf(T alpha = T(1))
        : alpha_(std::clamp(alpha, T(0), T(1)))
        , hasState_(false)
        , state_(T(0))
    {}

    // ---- 参数 ----
    void setAlpha(T alpha) { alpha_ = std::clamp(alpha, T(0), T(1)); }
    T getAlpha() const { return alpha_; }

    // ---- 滤波 ----
    T filter(T input)
    {
        if (!hasState_) {
            hasState_ = true;
            state_ = input;
            return input;
        }
        state_ = alpha_ * input + (T(1) - alpha_) * state_;
        return state_;
    }

    // ---- 状态 ----
    void reset()
    {
        hasState_ = false;
        state_ = T(0);
    }

    // 是否已初始化（至少调用过一次 filter）
    bool hasState() const { return hasState_; }

    // 当前滤波值（未初始化时返回 0）
    T state() const { return state_; }

    // 强制设置内部状态（用于从外部注入初始值或衰减后写回）
    void setState(T value, bool hasState = true)
    {
        state_ = value;
        hasState_ = hasState;
    }

private:
    T alpha_;
    bool hasState_;
    T state_;
};
