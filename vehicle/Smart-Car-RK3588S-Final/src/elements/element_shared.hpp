#pragma once

#include <string>
#include <vector>

#include <opencv2/core.hpp>

// 前向声明，避免引入 perception/rknn_ppyoloe_pool.hpp
namespace detect { struct Detection; }

/**
 * @brief 构建路径的X坐标查找表，结果写入外部预分配的 vector 避免每帧分配
 * @param[out] outLut 输出查找表（内部先 resize 到 imageHeight 再填充）
 * @param path 路径点列表，要求至少包含两个点
 * @param imageHeight 图像高度，用于确定查找表的大小
 */
void buildPathXLookup(std::vector<float>& outLut,
                      const std::vector<cv::Point2f>& path, int imageHeight);

/**
 * @brief 在给定Y坐标处采样路径的X坐标
 * @param pathXLookup 路径的X坐标查找表
 * @param y Y坐标
 * @param outX 采样到的X坐标
 * @return 是否成功采样到X坐标
 */
bool samplePathXAtY(const std::vector<float>& pathXLookup, int y, float& outX);

// ============================================================
// 通用工具函数
// ============================================================

/**
 * @brief 计算点到折线的带符号距离（正=右侧，负=左侧）
 *
 * 遍历每条线段找最短投影距离，用 2D 叉积判定左右符号。
 * 供 coin（金币到道路中线距离）与 people（锁定车位置目标偏移）复用。
 *
 * @param point    待计算的点
 * @param polyline 折线（至少 2 个点，点序为近→远）
 * @return 带符号距离（正=右侧，负=左侧），折线点数不足时返回 0
 */
float signedDistanceToPolyline(
    const cv::Point2f& point,
    const std::vector<cv::Point2f>& polyline);

/**
 * @brief 按 class_name 过滤检测结果，返回 bottomY 最大的目标
 *
 * 适用于"找最近目标"的通用场景（bottomY 越大 = 距离越近）。
 * 用于 door、car、stone 等元素的检测查找。
 *
 * @param detections YOLO 检测结果列表
 * @param className 目标类别名（如 "door"、"car"）
 * @param out 输出：最近的检测结果（仅在返回 true 时有效）
 * @return true 找到匹配目标，false 无匹配
 */
bool findNearestByClass(
    const std::vector<detect::Detection>& detections,
    const std::string& className,
    detect::Detection& out);

/**
 * @brief 通用防抖计数器
 *
 * state 和计数是独立的。状态从 false→true 时开始计数，从 true→false 时停止计数。
 *
 * 使用方式：每帧调用 setState(condition) + tick(threshold)
 *   - 状态变化时自动开始/停止计数
 *   - tick(threshold)：正在计数时递增，达到阈值返回 true 并自动停止
 *
 * 检测确认场景：
 *   setState(detected);
 *   if (tick(frames)) { 确认 }
 *
 * 通过计数场景：
 *   setState(!detected);
 *   if (tick(frames)) { 通过确认 }
 *
 * 初始状态说明：
 *   默认构造 state_=false，适用于检测确认场景（首次检测到时触发 false→true 转换）。
 *   消失防抖场景应传 true 构造（DebounceCounter(true)），
 *   避免程序启动时未检测到目标就触发 false→true 转换导致误计数。
 */
class DebounceCounter {
  public:
    /** @brief 默认构造，state_=false（适用于检测确认场景） */
    DebounceCounter() = default;

    /**
     * @brief 指定初始状态构造（消失防抖场景传 true 防止启动误触发）
     * @param initialState 初始 state 值
     */
    explicit DebounceCounter(bool initialState) : state_(initialState) {}

    /**
     * @brief 设置状态（状态变化时自动开始/停止计数）
     * @param value 外部状态
     */
    void setState(bool value);

    /**
     * @brief 每帧调用，正在计数时递增
     * @param threshold 防抖帧数阈值
     * @return true 表示达到阈值（自动停止），false 表示未达到
     */
    bool tick(int threshold);

    /**
     * @brief 停止计数并重置
     */
    void close();

    /**
     * @brief 查询当前状态
     */
    bool state() const { return state_; }

    /**
     * @brief 查询是否正在计数
     */
    bool counting() const { return counting_; }

    /**
     * @brief 查询当前计数值（用于线性插值等需要进度的场景）
     */
    int getCount() const { return count_; }

  private:
    bool state_ = false;   // 外部状态
    bool counting_ = false; // 是否正在计数
    int count_ = 0;         // 计数值
};

/**
 * @brief 两点间均匀采样生成直线路径
 *
 * 从 from 到 to 均匀采样 numPoints 个点（包含两端点）。
 * 用于 go_and_stop 导航、coin 吃金币等场景。
 *
 * @param from 起点
 * @param to 终点
 * @param numPoints 采样点数（至少 2）
 * @param outPath 输出：采样后的路径点列
 * @return true 表示成功，false 表示失败
 */
bool makeLinearPath(const cv::Point2f& from, const cv::Point2f& to, int numPoints, std::vector<cv::Point2f>& outPath);
