#pragma once

/**
 * ============================================================
 *  sideline 边线提取与偏移（最简实现）
 *
 *  模块设计（参照 control 模块的 namespace + 内部状态模式）：
 *  - 静态算法参数在 init() 时从 JSON 加载，运行期间不变
 *  - 运行时状态（偏移量等）通过 setOffsetRatio() 等接口修改
 *  - 内部状态封装在 sideline.cpp 的文件作用域 static 变量中
 *
 *  约束：
 *  1) 不按行扫描掩码；直接从轮廓点提取边线
 *  2) 配置读取采用 elements 风格（json.value 直赋）
 * ============================================================
 */

#include <opencv2/core.hpp>

#include "nlohmann/json.hpp"

// ============================================================
// sideline 模块公共接口（namespace-based，参照 control 模块）
// ============================================================

namespace sideline {

/**
 * @brief sideline 静态算法参数（从 JSON 加载后不变）
 *
 * 不包含运行时可变状态（offset_pixels），
 * 由 sideline 模块内部管理，通过接口访问。
 */
struct Config {
    // -------- 掩码预处理 --------
    // 闭运算核大小（奇数）：填补道路区域内部小孔洞。
    int morph_close_size = 9;
    // 开运算核大小（奇数）：抑制孤立噪点与毛刺。
    int morph_open_size = 3;
    // 最小连通域面积：小于该值的轮廓直接忽略。
    int min_road_area = 800;

    // -------- 轮廓转边线 --------
    // 底边判定带宽（px）：点在有效底边（逐列扫描所得）往下 bottom_band 范围内视为”在底边”。
    // 有效底边无 IPM 时为图像底边，有 IPM 时排除黑色三角区。
    int bottom_band = 4;
    // 边缘判定裕量（px）：用于判断是否触及左/右/上边界并截断。
    int edge_margin = 1;
    // 一条候选边线最小点数（过滤短线/噪线）。
    int min_points_per_line = 8;

    // -------- 有效种子对统计 --------
    // 底边带区间分段判定阈值（px）：相邻带内点的 X 间隙超过该值视为不同区间。
    // 用于容错底边 1px 锯齿；道路/匝道等真实区间间的空隙通常远大于此。推荐 2~5。
    int seed_pair_gap_threshold = 2;
    // 区间最小宽度（px）：底边带连续区间宽度（右极值-左极值）小于该值不计为有效种子对。
    // 用于过滤仅 1~2px 宽的底边锯齿/毛刺区间；默认 1 与旧行为（宽度 > 0 即计对）一致。推荐 1~5。
    int seed_pair_min_width = 1;

    // -------- 回头检测（双窗口局部方向比较） --------
    // 窗口长度（点数）：用于平滑局部方向。窗口越大抗噪声越强、方向越稳定，
    // 但对拐弯的响应也越滞后。建议 4~8。
    int turn_back_window_len = 5;
    // 窗口间距（点数）：两比较窗口的间隔。0 表示窗口紧邻、检测最敏感；
    // 增大 gap 可让两窗口拉开距离，推迟检测时机，避免正常弯道误触发。建议 0~5。
    int turn_back_window_gap = 3;
    // 方向差阈值（度）：两窗口方向夹角超过此值即判定为”回头”并截断。
    // 值越小越敏感（容易在正常弯道误截断），值越大越宽松（可能漏检，导致错误方向追踪到对侧边线）。
    // 道路拐角（沿底边→拐上侧边）约 90°，阈值需 ≤80° 才能截断。建议 70~90。
    float turn_back_angle_deg = 80.0f;

    // -------- “重回底边”防误触发 --------
    // 离开底边后重回底边截断的最小点数：已跟踪点数必须大于此值，重回底边才触发截断。
    // 防止轮廓刚离开底边就因局部抖动/锯齿重回底边导致过早截断。
    // 建议 10~30。调大更宽容（允许短暂回到底边），调小更严格。
    int min_points_before_bottom_return = 10;

    // -------- “触及侧边”防误截断 --------
    // 触及左/右边缘截断的最小点数：已跟踪点数必须大于此值，触边才触发截断。
    // 防止道路侧边越界（边线贴着图像边缘、种子即位于边缘）时起始就被截断。
    // 须 >= min_points_per_line × pre_sample_step（8×25=200），保证截断后经抽稀仍足够点数通过校验。
    int min_points_before_clip_edge = 200;

    // -------- 平滑与插值 --------
    // 初始抽样下标间距：每隔 step-1 个点取 1 个，用于快速降采样去噪。
    // 值越大去噪越激进（点数越少），1 表示不抽样（保留全部原始点）。
    // 建议 2~6。原始轮廓点密集时适当增大。
    int pre_sample_step = 3;
    // 高斯平滑窗口（奇数）。
    int smooth_window = 9;
    // 高斯 sigma。
    double gaussian_sigma = 2.0;
    // 等弧长密集重采样间距（像素）：越小输出点越密。
    // 建议 3~10。输出点数 = 总弧长 / interval，路径越长点越多。
    float resample_interval = 5.0f;

    // -------- 道路宽度 --------
    // 道路宽度（像素），从 config.json 的 road_width 读取，加载后不变。
    // 调参：值应接近实际道路像素宽度，用于计算偏移量：offset_pixels = ratio × road_width。
    float road_width = 110.0f;

    // 差分半窗口大小（点数）：计算切线方向时取 line[i+halfWin] - line[i-halfWin]。
    // halfWin=1：±1 中心差分（与原来一致，最灵敏，抗噪最弱）。
    // halfWin=3~5：更大跨度上估计方向，局部抖动被平均，偏移线更平滑。
    // 调参：值越大方向越平滑但对急弯响应有轻微滞后。建议 1~5。
    int diff_half_window = 1;

    // -------- 偏移比例范围 --------
    // offsetRatio 的允许半范围，以 0.5（道路居中）为中心。
    // 有效区间：[0.5 - offset_range, 0.5 + offset_range]。
    // 例如 offset_range=0.5 → [0, 1]（默认，偏移不超出边线）；
    // offset_range=0.6 → [-0.1, 1.1]（允许略超出边线吃路外金币）。
    // 调参：值越大允许偏移范围越宽，值越小越保守。建议 0.3~0.8。
    float offset_range = 0.5f;

    // -------- 曲率补偿 --------
    // 方向计算窗口大小（点数）：取边线首尾各 window 个点计算方向向量，
    // 用于判定弯曲方向和角度差。值越大方向估计越平滑但对急弯响应略滞后。
    // 调参：建议 3~10。
    int curve_angle_window = 5;

    // 曲率补偿偏移量一阶低通滤波系数（0~1）。
    // 1.0=无滤波（瞬变），值越小平滑越强（但响应滞后）。
    // 对每帧计算出的 raw curveOffsetPx 做 EMA 滤波，抑制帧间抖动。
    // 调参：建议 0.3~0.7。
    float curve_filter_alpha = 0.5f;

    // -------- 透视矩阵（运行时不变，init 时设置） --------
    // 正向透视变换矩阵（原图→IPM），用于初始化时预计算 IPM 空间逐列有效底边。
    // 有效底边：将原图底边逐列变换到 IPM 空间后与 IPM 图像底边取 min，
    // 排除 IPM 底部黑色三角区（对应原图视野外区域），轮廓跟踪时据此判定"离开底边"。
    // 默认单位矩阵 → 有效底边 = 图像底边，与原行为一致。
    cv::Mat perspectiveMatrix = cv::Mat::eye(3, 3, CV_64F);
};

/**
 * @brief 初始化 sideline 模块
 *
 * 从 JSON 加载算法参数到内部静态配置，设置道路宽度和初始偏移。
 * 调用时机：程序启动时 TaskRuntime::initFindLine() 中调用一次。
 *
 * @param sidelineJson      config.find_line.sideline 对象
 * @param initialOffsetRatio 初始偏移比例 ∈ [0,1]，默认 0.3（偏左巡线）
 * @param perspectiveMat     正向透视矩阵（原图→IPM），用于预计算 IPM 有效底边
 * @param ipmSize            IPM 画布尺寸（默认 640×480）。巡线大画布模式传入大画布尺寸，
 *                           用于预计算大画布有效底边；提取接口尺寸匹配时直接命中缓存。
 */
void init(const nlohmann::json& sidelineJson, float initialOffsetRatio,
          const cv::Mat& perspectiveMat, cv::Size ipmSize = cv::Size(640, 480));

/**
 * @brief 设置巡线偏移量（运行时动态修改）
 *
 * 计算 offset_pixels = ratio × road_width，供 extractCenterlines 内部使用。
 * ratio=0 → 贴左侧边线，ratio=0.5 → 巡中间，ratio=1 → 贴右侧边线。
 * 调用时机：各元素（car/stone/people/door）在避障过程中调用。
 *
 * @param ratio 偏移比例，自动 clamp 到配置范围
 */
void setOffsetRatio(float ratio);

/**
 * @brief 设置巡线偏移量（平滑过渡）
 *
 * 在 smoothMs 毫秒内从当前偏移比例线性过渡到目标比例。
 * smoothMs <= 0 时退化为瞬时 setOffsetRatio(ratio)。
 * 调用时机：各元素在避障结束/恢复时调用，避免偏移突变导致车辆抖动。
 *
 * @param ratio    目标偏移比例，自动 clamp 到配置范围
 * @param smoothMs 过渡时长（毫秒）
 */
void setOffsetRatio(float ratio, int smoothMs);

/**
 * @brief 获取当前偏移像素值
 * @return offset_pixels（由 setOffsetRatio 设置的 ratio × road_width）
 */
float getOffsetPx();

/**
 * @brief 获取道路宽度（像素）
 * @return road_width（从 config.json 加载，运行期间不变）
 */
float getRoadWidth();

/**
 * @brief 获取当前偏移比例
 * @return ratio = offset_pixels / road_width
 */
float getOffsetRatio();

/**
 * @brief 提取边线并直接生成中心线（传入偏移比例）
 *
 * 偏移量统一从左至右：ratio=0→左边缘，ratio=1→右边缘，与边线左右侧别无关。
 * 偏移量由调用方显式传入的 offsetRatio 换算：offsetPixels = offsetRatio × road_width。
 *
 * @param roadMask    道路掩码（CV_8UC1 二值图）
 * @param offsetRatio 偏移比例，自动 clamp 到 [0, 1]
 * @return 生成的中心线列表（浮点点列，供 perspectiveTransform 等下游直接使用）
 */
std::vector<std::vector<cv::Point2f>> extractCenterlines(const cv::Mat& roadMask, float offsetRatio);

/**
 * @brief 提取边线并直接生成中心线（使用模块内部偏移比例）
 *
 * 偏移量使用模块内部的 g_offsetPixels（由 setOffsetRatio 设置）。
 * 等价于 extractCenterlines(roadMask, getOffsetRatio())。
 *
 * @param roadMask 道路掩码（CV_8UC1 二值图）
 * @return 生成的中心线列表（浮点点列，供 perspectiveTransform 等下游直接使用）
 */
std::vector<std::vector<cv::Point2f>> extractCenterlines(const cv::Mat& roadMask);

/**
 * @brief 沿法线方向偏移路径点（公开接口）
 *
 * 偏移方向由 offsetPx 的正负决定：正为右、负为左。
 * diff_half_window 从内部配置读取。
 *
 * @param[out] dst    输出点列（原地覆盖，内部先 clear）
 * @param[in]  line   输入点列
 * @param[in]  offset 带符号的偏移像素量（正=右，负=左）
 * @return true=成功写入 dst，false=输入无效或偏移量过小
 */
bool applyOffsetPx(
    std::vector<cv::Point2f>& dst,
    const std::vector<cv::Point2f>& line,
    float offsetPx);

// ============================================================
// 曲率补偿（运行时可变，跨帧持久）
// ============================================================

/**
 * @brief 设置曲率补偿系数（像素/弧度）
 *
 * 由 control 模块根据 speed_pd 匹配结果调用，0=不补偿。
 * extractCenterlines 在逐边线处理时，用此系数 × 边线首尾方向角度差
 * 计算曲率补偿偏移量，叠加到基础偏移上（仅右弯生效，左弯清零）。
 *
 * @param coeff 曲率补偿系数，>=0
 */
void setCurveCoeff(float coeff);

/**
 * @brief 获取当前曲率补偿系数
 * @return 当前系数值
 */
float getCurveCoeff();

/**
 * @brief 获取最近一次边线提取得到的有效种子对数量
 *
 * 每次提取（extractCenterlines）清零后重新统计。
 * 统计口径：按底边带内 X 坐标连续区间分段，每段同时存在左、右种子计 1 对；
 * 一个轮廓可能横跨多个底边带区间（如匝道汇入），可产生多对。
 * 仅统计种子提取结果，不依赖后续边线跟踪是否有效。
 *
 * @return 有效种子对数量（>=0）
 */
int getValidSeedPairCount();

}  // namespace sideline
