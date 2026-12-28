#pragma once

#include <array>
#include <cmath>

/// sigmoid 查找表：将 [-10, 10] 范围按 0.001 步长预计算，避免逐元素 std::exp() 调用
/// 20,001 条目 × 4 bytes ≈ 80KB，可完全放入 L2 缓存
/// YOLO 解码和 UNet 后处理共享，消除两份 80KB LUT 的重复定义
namespace sigmoid_lut {
namespace {
const auto kLUT = []() {
    std::array<float, 20001> lut{};
    for (int i = 0; i <= 20000; ++i) {
        const float x = -10.0f + static_cast<float>(i) * 0.001f;
        lut[static_cast<size_t>(i)] = 1.0f / (1.0f + std::exp(-x));
    }
    return lut;
}();
}  // namespace

inline float eval(float x) {
    if (x <= -10.0f) return 0.0f;
    if (x >= 10.0f)  return 1.0f;
    const int idx = static_cast<int>((x + 10.0f) * 1000.0f + 0.5f);
    return kLUT[static_cast<size_t>(idx)];
}
}  // namespace sigmoid_lut

/// exp 查找表：将 [-20, 0] 范围按 0.001 步长预计算，用于 DFL softmax 替代 std::exp()
/// DFL 输入 bins[i] - max_val 恒 ≤ 0，exp(-20) ≈ 2e-9 已可视为 0
/// 20,001 条目 × 4 bytes ≈ 80KB，与 sigmoid LUT 合计 ~160KB
namespace exp_lut {
namespace {
const auto kLUT = []() {
    std::array<float, 20001> lut{};
    for (int i = 0; i <= 20000; ++i) {
        const float x = -20.0f + static_cast<float>(i) * 0.001f;
        lut[static_cast<size_t>(i)] = std::exp(x);
    }
    return lut;
}();
}  // namespace

inline float eval(float x) {
    if (x <= -20.0f) return 0.0f;
    if (x >= 0.0f)   return 1.0f;
    const int idx = static_cast<int>((x + 20.0f) * 1000.0f + 0.5f);
    return kLUT[static_cast<size_t>(idx)];
}
}  // namespace exp_lut
