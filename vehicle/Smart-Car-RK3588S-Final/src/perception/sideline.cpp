#include "sideline.hpp"


#include <algorithm>
#include <chrono>
#include <cmath>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>

#include "utils/first_order_lpf.hpp"

#define DEBUG_SIDELINE 0
#define DEBUG if (DEBUG_SIDELINE) std::cout

// 预计算的 IPM 空间逐列有效底边 Y 坐标（init 时一次算好，运行期只读）。
// 文件作用域 static：匿名 namespace 和 sideline namespace 均可访问。
static std::vector<int> g_colBottomY;

// 最近一次提取的有效种子对数量（按底边带连续区间统计，匝道汇入一个轮廓可多对）。
// 每次提取清零重新统计，运行期只读（经 getValidSeedPairCount() 查询）。
static int g_validSeedPairCount = 0;

namespace {

// 轮廓单向跟踪结果：用于比较 + 选择更好的路径。
struct TraceResult {
    // 按跟踪顺序记录的点列（近端 -> 远端）。
    std::vector<cv::Point2f> points;
    // 离开底边的弧长距离（像素），越小表示越快脱离底边区域。
    // 用距离而非步数：轮廓点间距不均匀，步数没有物理可比性。
    float leave_bottom_dist = std::numeric_limits<float>::max();
    // 到达的最远点到离底点的欧氏距离（越大表示沿路线走得越远）。
    float max_dist = 0.0f;
    // 是否满足最小合法条件（起止位置与点数约束）。
    bool valid = false;

};

// 边线及其来源种子侧别。
struct SidelineWithSeed {
    std::vector<cv::Point2f> line;
    bool from_left_seed = true;
};

// 单个连通区域提取到的边线集合，用于跨区域排序。
// 同一区域内的边线按先左后右排列；不同区域按 bottomAvgX 升序排列。
struct RegionSidelines {
    std::vector<SidelineWithSeed> sidelines;
    // 区域内各边线最底端（首个点）的 X 坐标平均值。
    // 单边线区域退化为该边线的底端 X。
    float bottomAvgX = 0.0f;
};

// 循环轮廓索引，支持负索引和越界回绕。
static int wrapIndex(int i, int n)
{
    if (n <= 0) return 0;
    int r = i % n;
    return (r < 0) ? (r + n) : r;
}

static bool onBottomBand(const cv::Point2f& p, const std::vector<int>& colBottomY, int bottomBand)
{
    // 以该列的有效底边为基准，而非固定用图像底边（兼容 IPM 黑色三角区）。
    int x = (int)p.x;
    if (x < 0 || x >= (int)colBottomY.size()) return false;
    int refY = colBottomY[x];
    if (refY < 0) return false;
    return p.y >= (float)(refY - std::max(0, bottomBand));
}

// 侧边截断判定：触及左/右图像边界（含 edgeMargin 裕量）视为路径边界。
// 道路侧边越界时跟踪起始即位于图像边缘，需配合 min_points_before_clip_edge
// 跟踪足够点数后才允许截断，避免起始就被截断导致边线过短。
static bool onClipSideEdge(const cv::Point2f& p, int w, int edgeMargin)
{
    const float m = (float)std::max(0, edgeMargin);
    return (p.x <= m) || (p.x >= (float)(w - 1) - m);
}

// 顶边截断判定：触及图像顶边（含 edgeMargin 裕量）视为路径边界。
// 跟踪起始于底边，顶边只会被“到达”而不会被“起始”，无需点数防抖，立即截断。
static bool onClipTopEdge(const cv::Point2f& p, int edgeMargin)
{
    const float m = (float)std::max(0, edgeMargin);
    return (p.y <= m);
}

/**
 * @brief 计算 IPM 空间逐列有效底边 Y 坐标（init 时调用一次并缓存）
 *
 * IPM 底部黑色三角区源于原图视野外区域，其边界由原图的底边和左右侧边共同构成：
 * - 左下三角 → 原图左侧边（x=0）变换后的包络
 * - 右下三角 → 原图右侧边（x=srcW-1）变换后的包络
 * - 中间区域 → 原图底边（y=srcH-1）变换后的包络
 *
 * 将三条边分别正向变换到 IPM 空间后逐列取 min（Y 轴向下，min 提取靠上的部分），
 * 再与 IPM 图像底边取 min，得到实际有效底边。
 *
 * 透视矩阵为单位矩阵时走快速路径，直接返回 dstH-1（与原行为一致）。
 *
 * 原图尺寸（srcW/srcH）与 IPM 画布尺寸（dstW/dstH）分离：标准场景两者均为 640×480；
 * 巡线大画布模式下原图仍为 640×480、IPM 画布为 1280×960，用 srcW/srcH 采样原图边界、
 * dstW/dstH 限定结果列范围，避免把原图尺寸误当成大画布尺寸去采样视野外区域。
 *
 * @param[in] srcW     原图宽度
 * @param[in] srcH     原图高度
 * @param[in] perspMat 正向透视矩阵（原图→IPM），3×3 CV_64F
 * @param[in] dstW     IPM 画布宽度（结果向量 size）
 * @param[in] dstH     IPM 画布高度
 * @return 逐列有效底边 Y 坐标，size = dstW
 */
static std::vector<int> computeEffectiveBottomY(int srcW, int srcH, const cv::Mat& perspMat,
                                                int dstW, int dstH)
{
    std::vector<int> bottomY(dstW, dstH - 1);

    if (perspMat.empty()) return bottomY;

    // 检核是否为单位矩阵（快速路径，零开销）
    bool isIdentity = true;
    for (int r = 0; r < 3 && isIdentity; ++r) {
        for (int c = 0; c < 3; ++c) {
            const double expected = (r == c) ? 1.0 : 0.0;
            if (std::abs(perspMat.at<double>(r, c) - expected) > 1e-9) {
                isIdentity = false;
                break;
            }
        }
    }
    if (isIdentity) return bottomY;

    std::vector<cv::Point2f> srcPoints, dstPoints;

    // 一次性收集原图三条边（底边 + 左侧边 + 右侧边）的采样点
    const int totalPts = srcW + srcH * 2;  // 底边 srcW 个点 + 左右侧边各 srcH 个点
    srcPoints.reserve(totalPts);

    // 底边：y = srcH-1, x = 0..srcW-1
    for (int x = 0; x < srcW; ++x) {
        srcPoints.emplace_back((float)x, (float)(srcH - 1));
    }
    // 左侧边：x = 0, y = 0..srcH-1
    for (int y = 0; y < srcH; ++y) {
        srcPoints.emplace_back(0.0f, (float)y);
    }
    // 右侧边：x = srcW-1, y = 0..srcH-1
    for (int y = 0; y < srcH; ++y) {
        srcPoints.emplace_back((float)(srcW - 1), (float)y);
    }

    cv::perspectiveTransform(srcPoints, dstPoints, perspMat);
    for (const auto& p : dstPoints) {
        const int col = (int)std::round(p.x);
        if (col >= 0 && col < dstW) {
            const int y = (int)std::round(p.y);
            if (y >= 0 && y < dstH && y < bottomY[col]) {
                bottomY[col] = y;
            }
        }
    }

    return bottomY;
}

// 计算折线路径弧长，用于短线过滤。
static float pathLength(const std::vector<cv::Point2f>& path)
{
    if (path.size() < 2) return 0.0f;

    float sum = 0.0f;
    for (int i = 1; i < (int)path.size(); ++i) {
        const float dx = path[i].x - path[i - 1].x;
        const float dy = path[i].y - path[i - 1].y;
        sum += std::sqrt(dx * dx + dy * dy);
    }
    return sum;
}

/**
 * @brief 按固定弧长间距线性插值重采样
 *
 * 沿累计弧长每隔 interval 像素采一个点，首尾点保证保留。
 * 输入点数 < 2 或总弧长不足 interval 时 dst 不修改并返回 false。
 *
 * @param[out] dst      输出点列（原地覆盖，内部先 clear）
 * @param[in]  path     输入点列（浮点）
 * @param[in]  interval 采样弧长间距（像素）
 * @return true=成功写入 dst，false=输入无效或弧长不足
 */
static bool resampleByArcLength(
    std::vector<cv::Point2f>& dst,
    const std::vector<cv::Point2f>& path,
    float interval)
{
    const int n = (int)path.size();
    if (n < 2) return false;

    // 构建累计弧长
    std::vector<float> arc(n, 0.0f);
    for (int i = 1; i < n; ++i) {
        const float dx = path[i].x - path[i - 1].x;
        const float dy = path[i].y - path[i - 1].y;
        arc[i] = arc[i - 1] + std::sqrt(dx * dx + dy * dy);
    }

    const float total = arc.back();
    if (total < interval) return false;

    // 按 interval 间距采样，首点 + 每隔 interval 一个点 + 尾点
    const int m = (int)(total / interval) + 1;
    dst.clear();
    dst.reserve(m);

    int j = 0;
    for (float target = 0.0f; target < total; target += interval) {
        while (j + 1 < n - 1 && arc[j + 1] < target) {
            ++j;
        }
        const float denom = arc[j + 1] - arc[j];
        const float t = (denom > 1e-6f) ? (target - arc[j]) / denom : 0.0f;
        dst.emplace_back(
            path[j].x * (1.0f - t) + path[j + 1].x * t,
            path[j].y * (1.0f - t) + path[j + 1].y * t);
    }

    // 确保尾点被保留
    if (dst.empty() || dst.back().x != path.back().x || dst.back().y != path.back().y) {
        dst.push_back(path.back());
    }

    return true;
}

/**
 * @brief 等下标抽样 → 高斯平滑（不做重采样，由调用方统一处理）
 *
 * 原始轮廓点间距极不均匀（密集处几个像素一个点，稀疏处跨十几个像素），
 * 直接在点序上做高斯平滑会导致等效物理 sigma 随局部点密度剧烈变化。
 *
 * 策略：先按固定下标间距抽样快速降采样去噪，
 * 再做高斯平滑（此时点数少、计算快）。
 * 输出平滑后的点列，密集重采样由 extractCenterlines 在偏移+延伸之后统一做。
 *
 * @param[out] dst         输出点列（原地覆盖，内部先 clear）
 * @param[in]  path        输入点列（近端→远端，近端 Y 大、远端 Y 小）
 * @param[in]  step        抽样下标间距（>=1，1=不抽样，越大点数越少去噪越激进）
 * @param[in]  smoothWindow 高斯平滑窗口（奇数）
 * @param[in]  sigma       高斯 sigma
 * @return true=成功写入 dst，false=输入点数不足
 */
static bool smooth(
    std::vector<cv::Point2f>& dst,
    const std::vector<cv::Point2f>& path,
    int step,
    int smoothWindow,
    double sigma)
{
    const int n0 = (int)path.size();
    if (n0 < 2) return false;

    // ---- Step 1: 等下标间距抽样，直接写入 dst ----
    // step==1 时跳过抽样（保留全部原始点）
    dst.clear();
    if (step > 1 && n0 > 2) {
        dst.reserve(n0 / step + 1);
        for (int i = 0; i < n0; i += step) {
            dst.push_back(path[i]);
        }
        // 末次循环未覆盖尾点时补上（用索引判断，避免浮点等值比较）
        const int lastSampledIdx = ((n0 - 1) / step) * step;
        if (lastSampledIdx < n0 - 1) {
            dst.push_back(path[n0 - 1]);
        }
    } else {
        dst = path;
    }

    // ---- Step 2: 高斯平滑（输入点距均匀，sigma 物理意义一致） ----
    // 注意：cv::GaussianBlur 对 1xN 单行 Mat + Size(k,1) 一维核做原地操作
    // 时存在平台 bug（输入数据实际未被修改）。必须使用独立的 src/dst Mat。
    const int n = (int)dst.size();
    const int k = std::max(3, smoothWindow | 1);
    cv::Mat mx(1, n, CV_32F), my(1, n, CV_32F);
    for (int i = 0; i < n; ++i) {
        mx.at<float>(0, i) = dst[i].x;
        my.at<float>(0, i) = dst[i].y;
    }
    cv::Mat mdx, mdy;
    cv::GaussianBlur(mx, mdx, cv::Size(k, 1), sigma, 0, cv::BORDER_REFLECT);
    cv::GaussianBlur(my, mdy, cv::Size(k, 1), sigma, 0, cv::BORDER_REFLECT);

    for (int i = 0; i < n; ++i) {
        dst[i] = {mdx.at<float>(0, i), mdy.at<float>(0, i)};
    }

    return true;
}

static TraceResult traceOneDirection(
    const std::vector<cv::Point>& contour,
    int seedIdx,
    int stepDir,
    int w,
    int h,
    const std::vector<int>& colBottomY,
    const sideline::Config& cfg)
{
    // 从一个底边种子点沿轮廓单方向跟踪，提取一条候选边线。
    // 轮廓从离开底边的位置开始截取，底边上的点不纳入结果。
    (void)h;  // 高仅用于底边判定，截断已改用 onClipSideEdge/onClipTopEdge，无需 h
    TraceResult result;

    const int n = (int)contour.size();
    if (n < 2) {
        return result;
    }

    bool leftBottom = false;
    cv::Point2f leavePoint;
    float maxDistFromLeave = 0.0f;
    // 从种子点开始的累计弧长，用于记录离开底边的物理距离
    float accumulatedDist = 0.0f;
    // 上一个有效点（用于弧长累计），初始为种子点
    cv::Point2f prevPoint((float)contour[seedIdx].x, (float)contour[seedIdx].y);
    bool hasPrev = true;

    for (int step = 0; step < n; ++step) {
        const int idx = wrapIndex(seedIdx + step * stepDir, n);
        const cv::Point2f p((float)contour[idx].x, (float)contour[idx].y);

        // 跳过与上一点重合的重复点
        {
            const float ddx = p.x - prevPoint.x;
            const float ddy = p.y - prevPoint.y;
            if (step > 0 && std::abs(ddx) < 1e-4f && std::abs(ddy) < 1e-4f) {
                continue;
            }
            if (step > 0) {
                accumulatedDist += std::sqrt(ddx * ddx + ddy * ddy);
            }
        }

        const bool onBottom = onBottomBand(p, colBottomY, cfg.bottom_band);

        if (!leftBottom) {
            if (!onBottom) {
                // 首次离开底边：记录离开点并开始截取轮廓
                leftBottom = true;
                result.leave_bottom_dist = accumulatedDist;
                leavePoint = p;
                maxDistFromLeave = 0.0f;
                result.points.push_back(p);
            }
            prevPoint = p;
            continue;
        }

        // ---- 以下为离开底边后的处理 ----
        result.points.push_back(p);

        // 用欧氏距离衡量离底后沿路线走了多远（弯道区域不以 y 为远近）。
        float dx = p.x - leavePoint.x;
        float dy = p.y - leavePoint.y;
        float dist = std::sqrt(dx * dx + dy * dy);
        if (dist > maxDistFromLeave) {
            maxDistFromLeave = dist;
        }

        // 顶边立即截断；侧边需已跟踪足够点数才截断（防道路侧边越界时起始即被截断）。
        if (onClipTopEdge(p, cfg.edge_margin) ||
            (onClipSideEdge(p, w, cfg.edge_margin) &&
             (int)result.points.size() > cfg.min_points_before_clip_edge)) {
            DEBUG << "Clip edge detected: p=" << p << ", points.size=" << result.points.size() << "\n";
            break;
        }

        // ============================================================
        // 双窗口局部方向比较回头检测
        //
        // 取两个不重叠的点窗口 A（远端较早）、B（近端当前），各 len 个点，
        // 中间间隔 gap 个点。计算 dirA、dirB 的夹角，超过阈值即截断。
        //
        // 索引布局（当前已有点数 >= need = len*2 + gap）：
        //   [0 ... n-2len-gap ... n-1-len-gap ... n-len ... n-1]
        //    |<--- 窗口A(len) --->|<- gap ->|<--- 窗口B(len) --->|
        //
        // 场景：道路掩码到尽头后轮廓急剧拐弯绕到另一侧边线，
        //       拐弯处的方向差瞬时拉大，触发截断。
        //       不管路径最初朝哪个方向，只比较局部相邻窗口。
        // ============================================================
        {
            const int len = std::max(2, cfg.turn_back_window_len);
            const int gap = std::max(0, cfg.turn_back_window_gap);
            const int need = len * 2 + gap;
            if ((int)result.points.size() >= need) {
                const int n_pts = (int)result.points.size();
                // 窗口 B（近端当前）：最后 len 个点的方向向量
                cv::Point2f dirB = result.points[n_pts - 1] - result.points[n_pts - len];
                // 窗口 A（远端较早）：隔 gap 个点往前取 len 个点的方向向量
                cv::Point2f dirA = result.points[n_pts - 1 - len - gap] - result.points[n_pts - 2 * len - gap];
                float la = std::sqrt(dirA.x * dirA.x + dirA.y * dirA.y);
                float lb = std::sqrt(dirB.x * dirB.x + dirB.y * dirB.y);
                if (la > 1e-6f && lb > 1e-6f) {
                    float dot = (dirA.x * dirB.x + dirA.y * dirB.y) / (la * lb);
                    float angle = std::acos(std::max(-1.0f, std::min(1.0f, dot))) * 180.0f / CV_PI;
                    if (angle > cfg.turn_back_angle_deg) {
                        DEBUG << "Turn-back detected: angle=" << angle
                              << ", len=" << len
                              << ", gap=" << gap
                              << ", points.size=" << result.points.size()
                              << "\n";
                        break;
                    }
                }
            }
        }

        // 离开底边后再次回到底边，说明已经绕回去，停止。
        // 防误触发：必须已跟踪足够点数才允许重回底边截断，
        // 避免轮廓刚离开底边就因局部抖动/锯齿重回底边导致过早截断。
        if (onBottom && (int)result.points.size() > cfg.min_points_before_bottom_return) {
            break;
        }

        prevPoint = p;
    }

    result.max_dist = maxDistFromLeave;

    // 合法性判定：已离开底边、终点不在底边，并满足最小点数。
    if (leftBottom &&
        !result.points.empty() &&
        !onBottomBand(result.points.back(), colBottomY, cfg.bottom_band) &&
        (int)result.points.size() >= std::max(2, cfg.min_points_per_line) &&
        result.points.back().y < result.points.front().y
    ) {
        result.valid = true;
    }
    DEBUG << "Trace result: valid=" << result.valid
          << ", leave_bottom_dist=" << result.leave_bottom_dist
          << ", max_dist=" << result.max_dist
          << ", points.size=" << result.points.size()
          << "\n";

    return result;
}

static cv::Mat preprocessMask(const cv::Mat& roadMask, const sideline::Config& cfg)
{
    // UNet 输出已为 CV_8UC1 二值掩码（0/255）。
    // 仅在需要形态学操作时才 clone（避免修改推理结果数据），跳过不必要的 threshold。
    const bool needMorph = cfg.morph_close_size > 1 || cfg.morph_open_size > 1;

    cv::Mat mask;
    if (roadMask.channels() > 1) {
        cv::Mat gray;
        cv::cvtColor(roadMask, gray, cv::COLOR_BGR2GRAY);
        cv::threshold(gray, mask, 1, 255, cv::THRESH_BINARY);
    } else if (needMorph) {
        mask = roadMask.clone();  // 需要形态学操作，clone 避免破坏原始数据
    } else {
        mask = roadMask;  // 无需处理，浅拷贝（零开销）
    }

    if (cfg.morph_close_size > 1) {
        const int k = cfg.morph_close_size | 1;
        // 预缓存 kernel：config 初始化后不再变化，首次创建后复用，避免每帧 getStructuringElement
        static cv::Mat s_closeKernel;
        static int s_cachedCloseK = 0;
        if (k != s_cachedCloseK) {
            s_closeKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
            s_cachedCloseK = k;
        }
        cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, s_closeKernel);
    }

    if (cfg.morph_open_size > 1) {
        const int k = cfg.morph_open_size | 1;
        static cv::Mat s_openKernel;
        static int s_cachedOpenK = 0;
        if (k != s_cachedOpenK) {
            s_openKernel = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(k, k));
            s_cachedOpenK = k;
        }
        cv::morphologyEx(mask, mask, cv::MORPH_OPEN, s_openKernel);
    }

    return mask;
}

/**
 * @brief 对单个种子执行完整的跟踪→校验→平滑管线
 *
 * 封装 traceOneDirection + 合法性校验 + 平滑 + 最小点数/弧长检查，
 * 返回构建好的 SidelineWithSeed。任一环节失败返回 std::nullopt。
 *
 * @param contour      轮廓点列
 * @param seed         种子下标
 * @param fromLeftSeed 是否来自左种子
 * @param isCw         轮廓是否顺时针
 * @param w, h         图像宽高
 * @param colBottomY   逐列有效底边 Y 坐标（退化时传入全 h-1 的实际底边）
 * @param config       sideline 配置
 * @return 成功返回 SidelineWithSeed，失败返回 std::nullopt
 */
static std::optional<SidelineWithSeed> traceAndValidateSideline(
    const std::vector<cv::Point>& contour,
    int seed, bool fromLeftSeed, bool isCw,
    int w, int h,
    const std::vector<int>& colBottomY,
    const sideline::Config& config)
{
    // 根据轮廓方向确定跟踪方向
    // CW 轮廓：左种子 -1（逆轮廓），右种子 +1（顺轮廓）
    // CCW 轮廓：左种子 +1（顺轮廓），右种子 -1（逆轮廓）
    const int stepDir = (fromLeftSeed == isCw) ? -1 : +1;

    const TraceResult result = traceOneDirection(contour, seed, stepDir, w, h, colBottomY, config);
    if (!result.valid) {
        DEBUG << "Trace failed: valid=" << result.valid
              << ", leave_bottom_dist=" << result.leave_bottom_dist
              << ", max_dist=" << result.max_dist
              << ", points.size=" << result.points.size()
              << "\n";
        return std::nullopt;
    }

    // 等下标抽样 + 高斯平滑
    std::vector<cv::Point2f> line;
    if (!smooth(line, result.points,
                config.pre_sample_step,
                config.smooth_window,
                config.gaussian_sigma)) {
        DEBUG << "Smooth failed: points.size=" << result.points.size() << "\n";
        return std::nullopt;
    }

    if ((int)line.size() < config.min_points_per_line) {
        DEBUG << "Line too short: " << line.size() << " < " << config.min_points_per_line << "\n";
        return std::nullopt;
    }
    if (pathLength(line) < 5.0f) {
        DEBUG << "Line too short: " << pathLength(line) << " < 5.0\n";
        return std::nullopt;
    }

    return SidelineWithSeed{std::move(line), fromLeftSeed};
}

/**
 * @brief 对升序 X 序列按间隙分段，返回每个宽度达标段的 [startIdx, endIdx]（含端点）
 *
 * 相邻 X 差 > gapThreshold 视为段边界；段宽（尾 X - 首 X）>= minWidth 才保留。
 * 供「统计种子对数」与「提取种子对」两处复用，避免分段逻辑重复。
 *
 * @param xs          已按 X 升序排序的 X 序列（可含重复值）
 * @param gapThreshold 分段间隙阈值
 * @param minWidth     段最小宽度
 * @return 每个有效段的 [startIdx, endIdx]，按 X 升序
 */
static std::vector<std::pair<int, int>> segmentByXGap(
    const std::vector<int>& xs, int gapThreshold, int minWidth)
{
    std::vector<std::pair<int, int>> segs;
    if (xs.empty()) return segs;

    int segStart = 0;
    for (size_t k = 1; k <= xs.size(); ++k) {
        const bool isGap = (k == xs.size()) || (xs[k] - xs[k - 1] > gapThreshold);
        if (!isGap) continue;
        if (xs[k - 1] - xs[segStart] >= minWidth) {
            segs.emplace_back(segStart, (int)k - 1);
        }
        segStart = (int)k;
    }
    return segs;
}

/**
 * @brief 统计单个轮廓底边带内可构成的有效种子对数量
 *
 * 收集底边带（有效底边或实际底边命中）内轮廓点的 X 坐标，去重排序后
 * 按 X 连续性分段；每段宽度达到最小阈值（右极值-左极值 >= seed_pair_min_width）计 1 对。
 * 一个轮廓可横跨多个底边带区间（如匝道汇入），故可返回多对。
 * 仅统计种子提取结果，不依赖后续边线跟踪是否有效。
 *
 * @param contour    轮廓点列
 * @param w, h       图像宽高
 * @param colBottomY 逐列有效底边 Y
 * @param config     sideline 配置（bottom_band）
 * @return 该轮廓的有效种子对数（>=0）
 */
static int countSeedPairsInContour(
    const std::vector<cv::Point>& contour,
    int w, int h,
    const std::vector<int>& colBottomY,
    const sideline::Config& config)
{
    // 收集底边带内轮廓点的 X 坐标
    std::vector<int> bandXs;
    for (int i = 0; i < (int)contour.size(); ++i) {
        const cv::Point& p = contour[i];
        if (p.x < 0 || p.x >= w) continue;

        const int effectiveBottom = colBottomY[p.x];
        const bool onEffective = (effectiveBottom >= 0 && p.y >= effectiveBottom - config.bottom_band);
        const bool onActual    = (p.y >= (h - 1) - config.bottom_band);
        if (onActual || (onEffective && p.x < w / 2)) {
            // 如果在侧边，则仅收集左边，因为右转时右侧的种子点是道路远端
            bandXs.push_back(p.x);
        }
    }
    if (bandXs.empty()) return 0;

    // 去重排序，便于按 X 连续性分段
    std::sort(bandXs.begin(), bandXs.end());
    bandXs.erase(std::unique(bandXs.begin(), bandXs.end()), bandXs.end());

    // 按 X 间隙分段，段数即有效种子对数（复用 segmentByXGap）
    return (int)segmentByXGap(bandXs, config.seed_pair_gap_threshold,
                              config.seed_pair_min_width).size();
}

// 单个连通域底边带内有效种子对（分段后每段一对）。
struct SeedPair {
    int leftSeed = -1;    // 段内 X 最小点的轮廓下标
    int rightSeed = -1;   // 段内 X 最大点的轮廓下标
    float centerX = 0.0f; // (左X + 右X) / 2，用于选最靠图像中心的一对
};

/**
 * @brief 收集单个轮廓底边带（有效底边命中）内的所有有效种子对
 *
 * 收集有效底边带内轮廓点的 (X, 轮廓下标)，按 X 连续性分段（复用 seed_pair_gap_threshold
 * 分段、seed_pair_min_width 过滤宽度），每段左边界点作为左种子、右边界点作为右种子。
 * 一个轮廓可横跨多个底边带区间（如匝道汇入），故可返回多对。
 *
 * @param contour    轮廓点列
 * @param w          图像宽度
 * @param colBottomY 逐列有效底边 Y
 * @param config     sideline 配置
 * @return 有效种子对列表（按 X 升序）
 */
static std::vector<SeedPair> collectSeedPairs(
    const std::vector<cv::Point>& contour,
    int w,
    const std::vector<int>& colBottomY,
    const sideline::Config& config)
{
    std::vector<SeedPair> pairs;

    // 收集有效底边带内的 (X, 轮廓下标)，按 X 排序
    std::vector<std::pair<int, int>> bandPts;  // (X, contourIdx)
    for (int i = 0; i < (int)contour.size(); ++i) {
        const cv::Point& p = contour[i];
        if (p.x < 0 || p.x >= w) continue;
        const int effectiveBottom = colBottomY[p.x];
        const bool onEffective = (effectiveBottom >= 0 && p.y >= effectiveBottom - config.bottom_band);
        if (onEffective) {
            bandPts.emplace_back(p.x, i);
        }
    }
    if (bandPts.empty()) return pairs;

    std::sort(bandPts.begin(), bandPts.end(),
              [](const std::pair<int, int>& a, const std::pair<int, int>& b) {
                  return a.first < b.first;
              });

    // 提取 X 序列，复用 segmentByXGap 分段
    std::vector<int> xs;
    xs.reserve(bandPts.size());
    for (const auto& bp : bandPts) xs.push_back(bp.first);

    for (const auto& seg : segmentByXGap(xs, config.seed_pair_gap_threshold,
                                         config.seed_pair_min_width)) {
        SeedPair pr;
        pr.leftSeed  = bandPts[seg.first].second;
        pr.rightSeed = bandPts[seg.second].second;
        pr.centerX   = (xs[seg.first] + xs[seg.second]) * 0.5f;
        pairs.push_back(pr);
    }

    return pairs;
}

static std::vector<SidelineWithSeed> extractSidelinesWithSeed(
    const cv::Mat& roadMask,
    const sideline::Config& config)
{
    std::vector<SidelineWithSeed> lines;
    if (roadMask.empty()) return lines;

    const cv::Mat mask = preprocessMask(roadMask, config);
    if (mask.empty()) return lines;

    const int h = mask.rows;
    const int w = mask.cols;

    // 逐列有效底边：优先使用预计算缓存，尺寸不匹配时按需现场计算（兼容异常）
    std::vector<int> colBottomY;
    if ((int)g_colBottomY.size() == w) {
        colBottomY = g_colBottomY;
    } else {
        // 兼容分支：掩码尺寸同时作为原图与目标尺寸（大画布模式由 init 预计算命中缓存，不会走到这里）
        colBottomY = computeEffectiveBottomY(w, h, config.perspectiveMatrix, w, h);
    }

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_NONE);

    // ============================================================
    // 找面积最大的一个轮廓，仅用于有效种子对统计。
    // 小面积轮廓通常是噪点/路肩杂物/匝道小段，不参与种子对统计。
    // （边线提取仍对所有满足过滤的轮廓进行，见下方逐轮廓循环）
    // ============================================================
    int mainIdx = -1;
    double maxArea = 0.0;
    for (int ci = 0; ci < (int)contours.size(); ++ci) {
        const auto& contour = contours[ci];
        if ((int)contour.size() < config.min_points_per_line) continue;
        const double area = cv::contourArea(contour);
        if (area < config.min_road_area) continue;
        if (area > maxArea) {
            maxArea = area;
            mainIdx = ci;
        }
    }
    if (mainIdx < 0) {
        g_validSeedPairCount = 0;
        return lines;
    }
    // 统计最大面积轮廓底边带内可构成的有效种子对数（匝道汇入时可多对）
    g_validSeedPairCount = countSeedPairsInContour(contours[mainIdx], w, h, colBottomY, config);

    DEBUG << "Frame Start\n";

    // ============================================================
    // 每个连通道路轮廓最多提取两条边线（底边左种子、右种子）。
    //
    // 排序规则（对后续中线生成的顺序有影响）：
    // 1. 同一区域内的边线：先左后右（由 seeds 推入顺序保证）
    // 2. 不同区域：按 (左底端X + 右底端X)/2 升序排列
    //    （点序为近端→远端，首个点为最底端）
    // ============================================================
    std::vector<RegionSidelines> regions;

    DEBUG << "Contours: " << contours.size() << "\n";

    for (const auto& contour : contours) {

        if ((int)contour.size() < config.min_points_per_line) {
            continue;
        }
        if (cv::contourArea(contour) < config.min_road_area) {
            continue;
        }
        DEBUG << "Contour size: " << contour.size() << "\n";

        // ---- 主种子：底边带内按 X 分段，选最靠中间的一对（复用分段参数） ----
        // 分段提取所有有效种子对（每段左边界点=左种子、右边界点=右种子），
        // 再取中心 X 最接近图像水平中心 w/2 的一对，避免匝道汇入时
        // "最左+最右"跨段误配对。
        const std::vector<SeedPair> seedPairs = collectSeedPairs(contour, w, colBottomY, config);

        // 备选种子：在实际图像底边但不在有效底边的点（IPM 黑色三角区退化用）
        int leftFallback = -1, rightFallback = -1;
        int minXFallback = std::numeric_limits<int>::max();
        int maxXFallback = std::numeric_limits<int>::lowest();
        for (int i = 0; i < (int)contour.size(); ++i) {
            const cv::Point& p = contour[i];
            if (p.x < 0 || p.x >= w) continue;
            if (p.y >= h - 1 - config.bottom_band) {  // onActual
                if (p.x < minXFallback) { minXFallback = p.x; leftFallback = i; }
                if (p.x > maxXFallback) { maxXFallback = p.x; rightFallback = i; }
            }
        }

        // 从所有有效种子对中选中心 X 最接近 w/2 的一对
        int leftSeed = -1, rightSeed = -1;
        float bestDist = std::numeric_limits<float>::max();
        for (const auto& pr : seedPairs) {
            const float d = std::abs(pr.centerX - w * 0.5f);
            if (d < bestDist) {
                bestDist = d;
                leftSeed = pr.leftSeed;
                rightSeed = pr.rightSeed;
            }
        }

        // 通过有向面积判定轮廓遍历方向：
        // contourArea > 0 → CCW（逆时针，罕见），contourArea < 0 → CW（顺时针，常规）。
        // CW 轮廓（常规）：左种子沿逆轮廓方向(-1)走上左边缘，右种子沿顺轮廓方向(+1)走上右边缘。
        // CCW 轮廓（罕见）：左种子沿顺轮廓方向(+1)，右种子沿逆轮廓方向(-1)。
        const double orientedArea = cv::contourArea(contour, true);
        const bool isCw = (orientedArea < 0.0);

        // second: true 表示来自左种子，false 表示来自右种子。
        // 无有效底边主种子时，直接用备选种子顶替
        std::vector<std::pair<int, bool>> seeds;
        if (leftSeed >= 0) seeds.push_back({leftSeed, true});
        else if (leftFallback >= 0) seeds.push_back({leftFallback, true});

        if (rightSeed >= 0 && rightSeed != leftSeed) seeds.push_back({rightSeed, false});
        else if (rightFallback >= 0 && rightFallback != leftFallback) seeds.push_back({rightFallback, false});

        // 当前轮廓（区域）的边线临时收集区
        RegionSidelines region;
        float sumBottomX = 0.0f;
        int bottomCount = 0;

        // 实际底边参考（全部 = h-1），退化时按需创建，避免每轮廓分配
        std::vector<int> actualBottomY;

        for (const auto& seedInfo : seeds) {
            const int seed = seedInfo.first;
            const bool fromLeftSeed = seedInfo.second;
            const bool isFallback = (seed == leftFallback || seed == rightFallback);

            // 备选种子用实际底边，常规种子用有效底边
            if (isFallback && actualBottomY.empty()) actualBottomY.assign(w, h - 1);
            const auto& bottomRef = isFallback ? actualBottomY : colBottomY;

            auto candidate = traceAndValidateSideline(
                contour, seed, fromLeftSeed, isCw, w, h, bottomRef, config);

            DEBUG << "Seed " << seed << " (" << (fromLeftSeed ? "left" : "right") << ", "
                  << (isFallback ? "fallback" : "normal") << ") "
                  << (candidate ? "succeeded" : "failed") << "\n";

            // 常规种子失败时退化到同侧备选种子 + 实际底边参考
            if (!candidate && !isFallback) {
                const int fallback = fromLeftSeed ? leftFallback : rightFallback;
                if (fallback >= 0) {
                    if (actualBottomY.empty()) actualBottomY.assign(w, h - 1);
                    candidate = traceAndValidateSideline(
                        contour, fallback, fromLeftSeed, isCw, w, h, actualBottomY, config);
                }
                DEBUG << "Fallback seed " << fallback << " (" << (fromLeftSeed ? "left" : "right") << ") "
                      << (candidate ? "succeeded" : "failed") << "\n";
            }

            if (!candidate) continue;

            // 记录该边线最底端 X（首个点为近端、最靠近图像底部）
            const float bottomX = candidate->line[0].x;
            sumBottomX += bottomX;
            bottomCount++;

            region.sidelines.push_back(std::move(*candidate));
        }

        // 该区域至少产生一条有效边线时才参与排序
        if (!region.sidelines.empty()) {
            region.bottomAvgX = (bottomCount > 0) ? (sumBottomX / (float)bottomCount) : 0.0f;
            regions.push_back(std::move(region));
        }
    }

    // 跨区域排序：按 bottomAvgX 升序（X 值越小 = 越靠左 = 越先输出）
    std::sort(regions.begin(), regions.end(),
              [](const RegionSidelines& a, const RegionSidelines& b) {
                  return a.bottomAvgX < b.bottomAvgX;
              });

    // 展平：region 内已保证先左后右，region 间已按 bottomAvgX 升序
    for (auto& region : regions) {
        for (auto& sideline : region.sidelines) {
            lines.push_back(std::move(sideline));
        }
    }

    return lines;
}

} // namespace

// ============================================================
// sideline 模块内部状态（文件作用域 static，外部不可见）
// ============================================================

namespace sideline {

// 静态算法参数（含 road_width），init() 后不变。
static Config g_config;

// 运行时偏移量（像素），由 setOffsetRatio(ratio) 动态修改。
// offset_pixels = ratio × road_width。
static float g_offsetPixels = 0.0f;

// 曲率补偿系数（像素/弧度），由 control::updatePdParams 根据 speed_pd 调用 setCurveCoeff 写入。
// 0=不补偿。extractCenterlines 用此系数 × 边线首尾方向角度差计算偏移量（仅右弯生效）。
static float g_curveCoeff = 0.0f;

// 曲率补偿偏移量一阶低通滤波器（帧间平滑，抑制角度估算抖动）
// alpha 由 g_config.curve_filter_alpha 在 init() 中设置
static FirstOrderLpf<float> g_curveOffsetLpf(0.5f);

// ============================================================
// 平滑偏移过渡状态（setOffsetRatio(float, int smoothMs) 触发）
// ============================================================
// 在 smoothMs 毫秒内从起始比例线性过渡到目标比例。
// getOffsetRatio() 每帧自动推进插值；新的 setOffsetRatio() 调用会覆盖当前过渡。
static bool s_offsetSmoothActive = false;          // 平滑过渡是否活跃
static float s_offsetSmoothStartRatio = 0.0f;      // 起始偏移比例
static float s_offsetSmoothTargetRatio = 0.0f;     // 目标偏移比例
static std::chrono::steady_clock::time_point s_offsetSmoothStartTime;  // 起始时间点
static int s_offsetSmoothDurationMs = 0;           // 过渡时长（毫秒）

/**
 * @brief 沿法线方向偏移路径点
 *
 * 偏移方向由 offsetPx 的正负决定：正为右、负为左。
 * diff_half_window 从内部配置 g_config.diff_half_window 读取。
 *
 * @param[out] dst     输出点列（原地覆盖，内部先 clear）
 * @param[in]  line    输入点列
 * @param[in]  offsetPx 带符号的偏移像素量（正=右，负=左）
 * @return true=成功写入 dst，false=输入无效或偏移量过小
 */
bool applyOffsetPx(
    std::vector<cv::Point2f>& dst,
    const std::vector<cv::Point2f>& line,
    float offsetPx)
{
    if (line.size() < 2 || std::abs(offsetPx) <= 1e-6f) {
        return false;
    }

    const int n = (int)line.size();
    // 半窗口 clamp 到 [1, n/2]：保证最小跨度（>=1）且不会越界。
    const int halfWin = std::clamp(g_config.diff_half_window, 1, n / 2);

    dst.resize(n);

    for (int i = 0; i < n; ++i) {
        // 统一公式 line[hi] - line[lo]：
        // - lo = max(0, i-halfWin)，hi = min(n-1, i+halfWin)
        // - 首点（i < halfWin）：退化为前向差分 line[i+halfWin] - line[0]
        // - 尾点（i >= n-halfWin）：退化为后向差分 line[n-1] - line[i-halfWin]
        // - 中间点：中心差分 line[i+halfWin] - line[i-halfWin]
        // halfWin=1 时行为与原来完全一致。
        const int lo = std::max(0, i - halfWin);
        const int hi = std::min(n - 1, i + halfWin);
        cv::Point2f t = line[hi] - line[lo];

        const float len = std::sqrt(t.x * t.x + t.y * t.y);
        if (len < 1e-6f) {
            dst[i] = line[i];
            continue;
        }

        t.x /= len;
        t.y /= len;

        // 图像坐标系(y向下)下，点序为近->远时：
        // nLeft = (t.y, -t.x) 为切线方向的"左"法线。
        // offsetPx > 0（右偏移）→ 取 -nLeft；offsetPx < 0（左偏移）→ 取 nLeft。
        const cv::Point2f nLeft(t.y, -t.x);
        const cv::Point2f normal = (offsetPx > 0.0f)
            ? cv::Point2f(-nLeft.x, -nLeft.y)
            : nLeft;

        dst[i] = line[i] + std::abs(offsetPx) * normal;
    }

    return true;
}

void init(const nlohmann::json& sidelineJson, float initialOffsetRatio,
          const cv::Mat& perspectiveMat, cv::Size ipmSize)
{
    // 按 elements 风格读取：value(key, default) 直接赋值。
    if (!sidelineJson.is_object()) {
        return;
    }

    g_config.morph_close_size = sidelineJson.value("morph_close_size", g_config.morph_close_size);
    g_config.morph_open_size = sidelineJson.value("morph_open_size", g_config.morph_open_size);
    g_config.min_road_area = sidelineJson.value("min_road_area", g_config.min_road_area);

    g_config.bottom_band = sidelineJson.value("bottom_band", g_config.bottom_band);
    g_config.edge_margin = sidelineJson.value("edge_margin", g_config.edge_margin);
    g_config.min_points_per_line = sidelineJson.value("min_points_per_line", g_config.min_points_per_line);
    g_config.seed_pair_gap_threshold = sidelineJson.value("seed_pair_gap_threshold", g_config.seed_pair_gap_threshold);
    g_config.seed_pair_min_width = sidelineJson.value("seed_pair_min_width", g_config.seed_pair_min_width);
    g_config.turn_back_window_len = sidelineJson.value("turn_back_window_len", g_config.turn_back_window_len);
    g_config.turn_back_window_gap = sidelineJson.value("turn_back_window_gap", g_config.turn_back_window_gap);
    g_config.turn_back_angle_deg = sidelineJson.value("turn_back_angle_deg", g_config.turn_back_angle_deg);
    g_config.min_points_before_bottom_return = sidelineJson.value("min_points_before_bottom_return", g_config.min_points_before_bottom_return);
    g_config.min_points_before_clip_edge = sidelineJson.value("min_points_before_clip_edge", g_config.min_points_before_clip_edge);

    g_config.pre_sample_step = sidelineJson.value("pre_sample_step", g_config.pre_sample_step);
    g_config.smooth_window = sidelineJson.value("smooth_window", g_config.smooth_window);
    g_config.gaussian_sigma = sidelineJson.value("gaussian_sigma", g_config.gaussian_sigma);
    g_config.resample_interval = sidelineJson.value("resample_interval", g_config.resample_interval);

    g_config.road_width = sidelineJson.value("road_width", g_config.road_width);
    g_config.diff_half_window = sidelineJson.value("diff_half_window", g_config.diff_half_window);
    g_config.offset_range = sidelineJson.value("offset_range", g_config.offset_range);
    g_config.curve_angle_window = sidelineJson.value("curve_angle_window", g_config.curve_angle_window);
    g_config.curve_filter_alpha = sidelineJson.value("curve_filter_alpha", g_config.curve_filter_alpha);

    // 关键参数做最小值保护，防止异常配置导致崩溃或退化。
    g_config.morph_close_size = std::max(1, g_config.morph_close_size);
    g_config.morph_open_size = std::max(1, g_config.morph_open_size);
    g_config.min_road_area = std::max(1, g_config.min_road_area);
    g_config.bottom_band = std::max(0, g_config.bottom_band);
    g_config.edge_margin = std::max(0, g_config.edge_margin);
    g_config.min_points_per_line = std::max(2, g_config.min_points_per_line);
    g_config.seed_pair_gap_threshold = std::max(1, g_config.seed_pair_gap_threshold);
    g_config.seed_pair_min_width = std::max(1, g_config.seed_pair_min_width);
    g_config.turn_back_window_len = std::max(2, g_config.turn_back_window_len);
    g_config.turn_back_window_gap = std::max(0, g_config.turn_back_window_gap);
    g_config.turn_back_angle_deg = std::max(30.0f, std::min(170.0f, g_config.turn_back_angle_deg));
    g_config.min_points_before_bottom_return = std::max(1, g_config.min_points_before_bottom_return);
    g_config.min_points_before_clip_edge = std::max(1, g_config.min_points_before_clip_edge);
    g_config.smooth_window = std::max(3, g_config.smooth_window | 1);
    g_config.gaussian_sigma = std::max(0.1, g_config.gaussian_sigma);
    g_config.resample_interval = std::max(1.0f, g_config.resample_interval);
    g_config.pre_sample_step = std::max(1, g_config.pre_sample_step);
    g_config.road_width = std::max(1.0f, g_config.road_width);
    g_config.diff_half_window = std::max(1, g_config.diff_half_window);
    g_config.offset_range = std::max(0.0f, g_config.offset_range);
    g_config.curve_angle_window = std::max(2, g_config.curve_angle_window);
    g_config.curve_filter_alpha = std::clamp(g_config.curve_filter_alpha, 0.0f, 1.0f);

    // 同步滤波器系数（运行期不变，init 时一次性写入）
    g_curveOffsetLpf.setAlpha(g_config.curve_filter_alpha);

    // 存储透视矩阵并预计算 IPM 空间有效底边（运行时不变，init 一次算好）
    if (!perspectiveMat.empty()) {
        g_config.perspectiveMatrix = perspectiveMat.clone();
    }
    // 原图尺寸固定 640×480（roadMask 尺寸，与 perspective_src/dst 一致）；
    // 目标画布尺寸 = ipmSize（大画布模式 1280×960，否则 640×480）。
    g_colBottomY = computeEffectiveBottomY(640, 480, g_config.perspectiveMatrix,
                                           ipmSize.width, ipmSize.height);

    // 设置初始偏移
    setOffsetRatio(initialOffsetRatio);
}

void setOffsetRatio(float ratio)
{
    // 外部主动设置偏移 → 立即打断平滑过渡
    if (s_offsetSmoothActive) {
        s_offsetSmoothActive = false;
    }
    // 将 ratio 限制在 [0.5 - offset_range, 0.5 + offset_range] 范围内，
    // 计算 offset_pixels = ratio × road_width。
    // offset_range 由 config.json 的 find_line.sideline.offset_range 配置。
    const float lo = 0.5f - g_config.offset_range;
    const float hi = 0.5f + g_config.offset_range;
    ratio = std::clamp(ratio, lo, hi);
    g_offsetPixels = ratio * g_config.road_width;
}

void setOffsetRatio(float ratio, int smoothMs)
{
    // 非正时长 → 退化瞬时设置
    if (smoothMs <= 0) {
        setOffsetRatio(ratio);
        return;
    }
    // 启动平滑过渡：从当前比例开始线性变化到目标比例
    s_offsetSmoothStartRatio = getOffsetRatio();
    s_offsetSmoothActive = true;
    s_offsetSmoothTargetRatio = ratio;
    s_offsetSmoothStartTime = std::chrono::steady_clock::now();
    s_offsetSmoothDurationMs = smoothMs;
}

float getOffsetPx()
{
    return g_offsetPixels;
}

float getRoadWidth()
{
    return g_config.road_width;
}

float getOffsetRatio()
{
    // 平滑过渡活跃 → 每帧推进线性插值
    if (s_offsetSmoothActive) {
        if (s_offsetSmoothDurationMs <= 0) {
            s_offsetSmoothActive = false;
        } else {
            const auto now = std::chrono::steady_clock::now();
            const float elapsedMs = std::chrono::duration<float, std::milli>(
                now - s_offsetSmoothStartTime).count();

            if (elapsedMs >= static_cast<float>(s_offsetSmoothDurationMs)) {
                // 过渡完成 → 快照到目标比例
                const float lo = 0.5f - g_config.offset_range;
                const float hi = 0.5f + g_config.offset_range;
                const float clamped = std::clamp(s_offsetSmoothTargetRatio, lo, hi);
                g_offsetPixels = clamped * g_config.road_width;
                s_offsetSmoothActive = false;
            } else {
                // 线性插值：ratio = start + t * (target - start)
                const float t = elapsedMs / static_cast<float>(s_offsetSmoothDurationMs);
                const float ratio = s_offsetSmoothStartRatio
                                  + t * (s_offsetSmoothTargetRatio - s_offsetSmoothStartRatio);
                const float lo = 0.5f - g_config.offset_range;
                const float hi = 0.5f + g_config.offset_range;
                g_offsetPixels = std::clamp(ratio, lo, hi) * g_config.road_width;
            }
        }
    }

    if (g_config.road_width < 1e-6f) return 0.0f;
    return g_offsetPixels / g_config.road_width;
}

void setCurveCoeff(float coeff)
{
    g_curveCoeff = std::max(0.0f, coeff);
}

float getCurveCoeff()
{
    return g_curveCoeff;
}

int getValidSeedPairCount()
{
    return g_validSeedPairCount;
}

std::vector<std::vector<cv::Point2f>> extractCenterlines(const cv::Mat& roadMask, float offsetRatio)
{
    std::vector<std::vector<cv::Point2f>> centerLines;
    if (roadMask.empty()) {
        g_validSeedPairCount = 0;  // 无掩码 → 无有效种子对
        return centerLines;
    }

    // 比例 → 像素换算：offsetPixels = offsetRatio × road_width，
    // clamp 到 [0.5 - offset_range, 0.5 + offset_range]
    const float lo = 0.5f - g_config.offset_range;
    const float hi = 0.5f + g_config.offset_range;
    offsetRatio = std::clamp(offsetRatio, lo, hi);
    const float offsetPixels = offsetRatio * g_config.road_width;

    const std::vector<SidelineWithSeed> sidelines = extractSidelinesWithSeed(roadMask, g_config);
    if (sidelines.empty()) {
        return centerLines;
    }

    centerLines.reserve(sidelines.size());

    // 偏移 + 延伸的中间缓冲区，循环内复用（多一次 capacity 预留给延伸点）
    std::vector<cv::Point2f> centerline;
    std::vector<cv::Point2f> resampled;

    for (const auto& sidelineInfo : sidelines)
    {
        const auto& sideline = sidelineInfo.line;
        if (sideline.size() < 2) {
            continue;
        }

        // ============================================================
        // 曲率补偿：从本边线首尾方向角度差计算偏移量（仅右弯生效）
        //
        // 取边线首部（近端）和尾部（远端）各 curve_angle_window 个点计算方向向量，
        // 2D 叉积 Z 分量 cross > 0 → 顺时针 = 右转（IPM 空间 Y 轴向下）。
        // 右转时 rawOffset = coeff × angleDiff，经一阶低通滤波后叠加到基础偏移；
        // 左转/直行时向 0 衰减，<0.5px 后清零复位。
        // ============================================================
        float curveOffsetPx = 0.0f;
        if (g_curveCoeff > 0.0f && sideline.size() >= 10) {
            const int angleWindow = std::max(2, g_config.curve_angle_window);
            const int n = static_cast<int>(sideline.size());
            if (n > angleWindow * 2) {
                const cv::Point2f dirStart = sideline[angleWindow] - sideline[0];
                const cv::Point2f dirEnd = sideline[n - 1] - sideline[n - 1 - angleWindow];
                const float lenStart = std::sqrt(dirStart.x * dirStart.x + dirStart.y * dirStart.y);
                const float lenEnd   = std::sqrt(dirEnd.x   * dirEnd.x   + dirEnd.y   * dirEnd.y);
                if (lenStart > 1e-6f && lenEnd > 1e-6f) {
                    const float nx1 = dirStart.x / lenStart, ny1 = dirStart.y / lenStart;
                    const float nx2 = dirEnd.x   / lenEnd,   ny2 = dirEnd.y   / lenEnd;
                    const float cross = nx1 * ny2 - ny1 * nx2;
                    if (cross > 0.0f) {  // 顺时针=右转
                        const float dot = nx1 * nx2 + ny1 * ny2;
                        const float rawOffset = g_curveCoeff * std::atan2(cross, dot);
                        curveOffsetPx = g_curveOffsetLpf.filter(rawOffset);
                    } else {
                        // 左转/直行：向 0 衰减，低于阈值后清零复位
                        float decayed = g_curveOffsetLpf.filter(0.0f);
                        if (decayed < 0.5f) {
                            g_curveOffsetLpf.reset();
                        }
                    }
                }
            }
        }

        // 偏移量统一从左至右：ratio=0→左边缘，ratio=1→右边缘，与种子侧别无关。
        // 左种子在左边缘（坐标0），右种子在右边缘（坐标road_width），
        // 右种子需减去 road_width 使偏移基准对齐左边缘。
        // 曲率补偿（正=向右）统一叠加到基础偏移上。
        const float totalOffsetPx = offsetPixels + curveOffsetPx;
        const float offset = sidelineInfo.from_left_seed ? totalOffsetPx : (totalOffsetPx - g_config.road_width);

        // 沿法线方向偏移（offsetPx==0 时 false，直接拷贝原边线）
        if (!applyOffsetPx(centerline, sideline, offset)) {
            centerline = sideline;
        }

        // 偏移可能将近端推离画面底部，或推入无效区域（画布外 / 有效底边外）。
        // 从近端开始遍历，舍弃无效前缀点，再从第一个有效点沿近端切线方向
        // 外推至该列有效底边（无逐列有效底边缓存时退化为画布物理底边）。
        // 有效底边 = IPM 空间该列道路可用的最底部（黑色三角区上方），
        // 外推不越过它，避免延伸段穿过三角区导致渲染时线从画面外伸进来；
        // 同时舍弃近端脏点，避免弯道处延伸方向被带偏。
        static const int extendHalfWin = 5;  // 延伸向量计算窗口大小
        const int n0 = (int)centerline.size();
        if (n0 >= 2) {
            // 逐列有效底边参考：尺寸匹配时用 init 预计算缓存，否则退化为物理底边
            const bool hasColBottom = ((int)g_colBottomY.size() == roadMask.cols);
            const auto bottomYAt = [&](float x) -> float {
                if (hasColBottom) {
                    const int col = std::clamp((int)x, 0, roadMask.cols - 1);
                    return (float)g_colBottomY[col];
                }
                return (float)(roadMask.rows - 1);
            };

            // 1) 从近端找第一个有效点：在画布内且不越过该列有效底边
            int startIdx = 0;
            while (startIdx < n0) {
                const cv::Point2f& p = centerline[startIdx];
                const bool inCanvas  = (p.x >= 0.0f) && (p.x <= (float)(roadMask.cols - 1));
                const bool withinBot = (p.y <= bottomYAt(p.x) + 1e-3f);
                if (inCanvas && withinBot) break;
                ++startIdx;
            }

            // 2) 舍弃无效前缀点（画布外 / 有效底边外）
            if (startIdx > 0) {
                centerline.erase(centerline.begin(), centerline.begin() + startIdx);
            }

            // 3) 从第一个有效点沿切线方向外推至该列有效底边
            const int n = (int)centerline.size();
            if (n >= 2 && centerline[0].y < bottomYAt(centerline[0].x)) {
                const int hi = std::min(n - 1, extendHalfWin - 1);
                const float dx = centerline[hi].x - centerline[0].x;
                const float dy = centerline[hi].y - centerline[0].y;
                if (std::abs(dy) > 1e-6f) {
                    const float targetY = bottomYAt(centerline[0].x);
                    const float t = (targetY - centerline[0].y) / dy;
                    const float extX = centerline[0].x + dx * t;
                    // 延伸点必须仍在画布内，否则放弃延伸（fast fail）
                    if (extX >= 0.0f && extX <= (float)(roadMask.cols - 1)) {
                        centerline.insert(centerline.begin(), {extX, targetY});
                    }
                }
            }
        }

        // 统一按弧长间距重采样（偏移 + 延伸后只做一次）
        if (resampleByArcLength(resampled, centerline, g_config.resample_interval)) {
            centerLines.push_back(std::move(resampled));
        }
    }

    return centerLines;
}

std::vector<std::vector<cv::Point2f>> extractCenterlines(const cv::Mat& roadMask)
{
    return extractCenterlines(roadMask, getOffsetRatio());
}

}  // namespace sideline
