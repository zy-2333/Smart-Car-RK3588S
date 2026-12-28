/**
 * @brief 元素共享工具函数实现
 *
 * 提供路径查找表构建、中线采样、带符号距离等通用函数，
 * 供 car / people / coin 等避障模块共同使用。
 */

#include "element_shared.hpp"

#include <algorithm>
#include <cmath>

#include "decision_config.hpp"
#include "perception/rknn_ppyoloe_pool.hpp"

// ============================================================
// 巡线方向控制实现
// ============================================================

/**
 * @brief 构建路径X坐标查找表
 *
 * 将折线路径转换为按Y坐标索引的X坐标数组，用于快速查询"在某Y坐标处，路径经过的X坐标"。
 * 对于路径段之间的Y坐标，通过线性插值计算X值；路径未覆盖的Y坐标填充NaN。
 *
 * @param path 路径点列（折线），至少2个点才能有效构建
 * @param imageHeight 图像高度，决定输出数组大小
 * @return 长度为imageHeight的X坐标数组，索引为Y坐标，未覆盖位置为NaN
 */
void buildPathXLookup(std::vector<float>& outLut,
                      const std::vector<cv::Point2f>& path, int imageHeight)
{
    // 预分配：resize 到 imageHeight 并填充 NaN
    outLut.assign(static_cast<size_t>(imageHeight),
                  std::numeric_limits<float>::quiet_NaN());
    if (imageHeight <= 0 || path.size() < 2) return;

    auto& lookup = outLut;  // 别名，保持后续代码不变

    // 追踪最顶/底端线段端点，用于后续双向线性外推
    cv::Point2f topUp{}, topDown{}, bottomUp{}, bottomDown{};
    float minTopY = std::numeric_limits<float>::max();
    float maxBottomY = -std::numeric_limits<float>::max();

    // 一趟扫描：逐段线性插值，同时追踪最顶/底端线段
    for (size_t i = 0; i + 1 < path.size(); ++i)
    {
        cv::Point2f p0 = path[i];
        cv::Point2f p1 = path[i + 1];

        // 确保 p0 在上（Y 小），p1 在下（Y 大）
        if (p0.y > p1.y) std::swap(p0, p1);

        // 追踪最顶/底端线段
        if (p0.y < minTopY) { minTopY = p0.y; topUp = p0; topDown = p1; }
        if (p1.y > maxBottomY) { maxBottomY = p1.y; bottomUp = p0; bottomDown = p1; }

        const float dx = static_cast<float>(p1.x - p0.x);
        const float dy = static_cast<float>(p1.y - p0.y);

        // 水平段：仅填充单点（dy≈0，避免除零）
        if (dy < 1e-6f) {
            const int y = std::clamp(static_cast<int>(p0.y + 0.5f), 0, imageHeight - 1);
            lookup[y] = (p0.x + p1.x) * 0.5f;
            continue;
        }

        // 裁剪到图像范围，yStart > yEnd 时 for 循环自然跳过
        const int yStart = std::max(0, static_cast<int>(p0.y + 0.5f));
        const int yEnd   = std::min(imageHeight - 1, static_cast<int>(p1.y + 0.5f));

        for (int y = yStart; y <= yEnd; ++y) {
            const float t = static_cast<float>(y - p0.y) / dy;
            lookup[y] = p0.x + t * dx;
        }
    }

    // 底部线性外推：沿最底端线段方向延伸至图像底部
    {
        const int y0 = std::max(0, static_cast<int>(bottomDown.y + 0.5f) + 1);
        if (y0 < imageHeight) {
            const float dy = static_cast<float>(bottomDown.y - bottomUp.y);
            const float dx = static_cast<float>(bottomDown.x - bottomUp.x);
            if (dy > 1e-6f) {
                for (int y = y0; y < imageHeight; ++y)
                    lookup[y] = bottomDown.x
                              + static_cast<float>(y - bottomDown.y) / dy * dx;
            } else {
                for (int y = y0; y < imageHeight; ++y)
                    lookup[y] = bottomDown.x;
            }
        }
    }

    // 顶部线性外推：沿最顶端线段方向逆向延伸至图像顶部
    // 若路径整体在图像下方（topUp.y >= imageHeight），y1 需 clamp 避免越界写入
    if (topUp.y > 0.5f) {
        const int y1 = std::min(
            static_cast<int>(topUp.y + 0.5f) - 1, imageHeight - 1);
        if (y1 >= 0) {
            const float dy = static_cast<float>(topDown.y - topUp.y);
            const float dx = static_cast<float>(topDown.x - topUp.x);
            if (dy > 1e-6f) {
                for (int y = y1; y >= 0; --y)
                    lookup[y] = topUp.x
                              + static_cast<float>(y - topUp.y) / dy * dx;
            } else {
                for (int y = y1; y >= 0; --y)
                    lookup[y] = topUp.x;
            }
        }
    }

}

/**
 * @brief 在指定Y坐标处采样路径的X坐标
 *
 * 从pathXLookup查找表中查询某Y坐标对应路径的X值。
 *
 * @param pathXLookup buildPathXLookup构建的X坐标查找表
 * @param y 要查询的Y坐标（图像像素坐标）
 * @param outX 输出：该Y坐标处路径的X坐标（仅在返回true时有效）
 * @return true 该Y坐标有有效的路径点
 * @return false Y越界或该位置无路径（NaN）
 */
bool samplePathXAtY(const std::vector<float>& pathXLookup, int y, float& outX)
{
    // Y坐标越界检查
    if (y < 0 || y >= static_cast<int>(pathXLookup.size())) {
        return false;
    }

    const float x = pathXLookup[static_cast<size_t>(y)];

    // 该位置无路径覆盖（NaN）
    if (!std::isfinite(x)) {
        return false;
    }

    outX = x;
    return true;
}

// ============================================================
// 通用工具函数实现
// ============================================================

float signedDistanceToPolyline(
    const cv::Point2f& point,
    const std::vector<cv::Point2f>& polyline)
{
    if (polyline.size() < 2) return 0.0f;

    float bestDistSq = std::numeric_limits<float>::max();
    float bestSign = 0.0f;

    for (size_t i = 0; i + 1 < polyline.size(); ++i) {
        const cv::Point2f& a = polyline[i];
        const cv::Point2f& b = polyline[i + 1];

        const float segX = b.x - a.x;
        const float segY = b.y - a.y;
        const float segLenSq = segX * segX + segY * segY;
        if (segLenSq < 1e-9f) continue;

        const float dx = point.x - a.x;
        const float dy = point.y - a.y;
        const float t = std::clamp((dx * segX + dy * segY) / segLenSq, 0.0f, 1.0f);

        const float projX = a.x + t * segX;
        const float projY = a.y + t * segY;
        const float distX = point.x - projX;
        const float distY = point.y - projY;
        const float distSq = distX * distX + distY * distY;

        if (distSq < bestDistSq) {
            bestDistSq = distSq;
            bestSign = (segX * dy - segY * dx) > 0.0f ? 1.0f : -1.0f;
        }
    }

    return bestSign * std::sqrt(bestDistSq);
}

bool findNearestByClass(
    const std::vector<detect::Detection>& detections,
    const std::string& className,
    detect::Detection& out)
{
    int maxBottomY = 0;
    bool found = false;

    for (const auto& d : detections) {
        if (d.class_name != className) {
            continue;
        }
        const int bottomY = d.box.y + d.box.height;
        if (bottomY > maxBottomY) {
            maxBottomY = bottomY;
            out = d;
            found = true;
        }
    }

    return found;
}

// ============================================================
// DebounceCounter 实现
// ============================================================

void DebounceCounter::setState(bool value)
{
    if (value && !state_) {
        // 状态从 false→true：开始计数
        counting_ = true;
        count_ = 0;
    } else if (!value && state_) {
        // 状态从 true→false：停止计数
        counting_ = false;
        count_ = 0;
    }
    state_ = value;
}

bool DebounceCounter::tick(int threshold)
{
    if (!counting_) {
        return false;
    }

    ++count_;
    if (count_ >= threshold) {
        // 达到阈值 → 自动停止
        counting_ = false;
        count_ = 0;
        return true;
    }

    return false;
}

void DebounceCounter::close()
{
    state_ = false;
    counting_ = false;
    count_ = 0;
}

// ============================================================
// makeLinearPath 实现
// ============================================================

bool makeLinearPath(const cv::Point2f& from, const cv::Point2f& to, int numPoints, std::vector<cv::Point2f>& outPath)
{
    if (numPoints < 2) {
        outPath = {from, to};
        return true;
    }

    outPath.clear();
    outPath.reserve(static_cast<size_t>(numPoints));

    const float invNPts = 1.0f / static_cast<float>(numPoints - 1);
    for (int i = 0; i < numPoints; ++i) {
        const float t = static_cast<float>(i) * invNPts;
        outPath.emplace_back(
            static_cast<int>(std::lround(from.x + t * (to.x - from.x))),
            static_cast<int>(std::lround(from.y + t * (to.y - from.y))));
    }
    
    return true;
}
