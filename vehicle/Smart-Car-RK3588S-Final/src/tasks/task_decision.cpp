#include "tasks.hpp"

#include <algorithm>
#include <limits>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "app/app_context.hpp"
#include "control/control.hpp"
#include "elements/element_shared.hpp"
#include "elements/elements.hpp"
#include "io/command_utils.hpp"
#include "io/comm_bridge.hpp"
#include "perception/sideline.hpp"
#include "perception/rknn_ppyoloe_pool.hpp"
#include "perception/unet_seg_async.hpp"
#include "task_shared.hpp"

namespace {

FpsCounter detectFps, segFps;

/**
 * @brief 在 pathCache 中按帧号匹配最近的快照（二分查找）
 *
 * pathCache 由 Phase 2 按时序推入，frame_id 单调递增。
 * 在有序数组中，离目标值最近的元素必然是 lower_bound 或其前驱，
 * 因此只需检查这两个候选，O(log n) 替代 O(n)。
 *
 * @param pathCache        帧号单调递增的路径快照缓存
 * @param detectionFrameId 检测帧号
 * @param maxFrameDelta    最大允许的帧号差值
 * @param[out] outIndex    匹配到的快照下标（仅在返回 true 时有效）
 * @return true 找到匹配快照
 */
bool findPathForDetection(
    const std::deque<PathSnapshot>& pathCache,
    uint64_t detectionFrameId,
    uint64_t maxFrameDelta,
    size_t& outIndex)
{
    if (pathCache.empty()) return false;

    // frame_id 单调递增 → 二分定位第一个 frame_id >= detectionFrameId 的条目
    const auto it = std::lower_bound(
        pathCache.begin(), pathCache.end(), detectionFrameId,
        [](const PathSnapshot& s, uint64_t fid) { return s.frame_id < fid; });

    uint64_t bestDelta = UINT64_MAX;
    size_t bestIdx = 0;

    // 候选 1：lower_bound 结果（frame_id >= detectionFrameId，差值 >= 0）
    if (it != pathCache.end()) {
        const uint64_t delta = it->frame_id - detectionFrameId;
        if (delta <= maxFrameDelta) {
            bestDelta = delta;
            bestIdx = static_cast<size_t>(it - pathCache.begin());
        }
    }

    // 候选 2：前驱条目（frame_id < detectionFrameId，差值 > 0）
    if (it != pathCache.begin()) {
        const auto prev = it - 1;
        const uint64_t delta = detectionFrameId - prev->frame_id;
        // 前驱可能比 lower_bound 结果更近（如帧号 10/20，检测 14 → prev=10 更近）
        if (delta < bestDelta && delta <= maxFrameDelta) {
            bestDelta = delta;
            bestIdx = static_cast<size_t>(prev - pathCache.begin());
        }
    }

    if (bestDelta <= maxFrameDelta) {
        outIndex = bestIdx;
        return true;
    }
    return false;
}

// ============================================================================
// 通用辅助函数
// ============================================================================

// ============================================================================
// decisionWorker 辅助函数
// ============================================================================

/**
 * @brief 推入路径快照到 pathCache 并维护容量上限
 *
 * 封装 pathCache.push_back + pop_front 清理逻辑，
 * 消除 decisionWorker 中 5 处重复的推入+清理代码。
 *
 * @param cache        pathCache 引用
 * @param frameId      UNet 帧号
 * @param timestampMs  时间戳
 * @param image        原始图像 shared_ptr（const 引用，内部复制）
 * @param path         道路中线（可为空 vector，const 引用，内部复制）
 * @param pathXLookup  道路中线 X 查找表（可选，默认空，const 引用，内部复制）
 * @param cacheLimit   容量上限
 */
void pushPathCache(
    std::deque<PathSnapshot>& cache,
    uint64_t frameId,
    long long timestampMs,
    const std::shared_ptr<cv::Mat>& image,
    const std::vector<cv::Point2f>& path,
    const std::vector<float>& pathXLookup,
    size_t cacheLimit,
    const std::vector<cv::Point2f>& pathIPM = {},
    const cv::Mat& roadMask = cv::Mat())
{
    cache.push_back({frameId, timestampMs, image, path, pathXLookup,
                     sideline::getOffsetPx(), pathIPM, roadMask});
    while (cache.size() > cacheLimit) {
        cache.pop_front();
    }
}

/**
 * @brief 处理无道路中线时的决策逻辑
 *
 * 从 decisionWorker Phase 2 的无道路分支提取，按优先级处理：
 * 1. go_and_stop 导航（门/STOP/GO 标牌）
 * 2. 兜底丢线回中（含行人距离判断：停车/蠕行/回中）
 *
 * @param ctx           应用上下文
 * @param imgSize       图像尺寸
 * @param segFrameId    当前 UNet 帧号
 * @param segTimestampMs 当前时间戳
 * @param originalImage 原始图像 shared_ptr
 * @param latestDetections 最新检测结果（丢线回中时计算行人距离用）
 * @param outputImgPath    输出路径（调用方提供，本函数可能修改）
 * @param hasPath       输出：是否有有效路径
 * @param isReversing   输出：是否进入丢线回中状态
 * @param pathCache     pathCache 引用
 * @param pathCacheLimit pathCache 容量上限
 */
void handleNoRoadScenario(
    AppContext* ctx,
    const cv::Size& imgSize,
    uint64_t segFrameId,
    long long segTimestampMs,
    const std::shared_ptr<cv::Mat>& originalImage,
    const std::vector<detect::Detection>& latestDetections,
    std::vector<cv::Point2f>& outputImgPath,
    bool& hasPath,
    std::deque<PathSnapshot>& pathCache,
    size_t pathCacheLimit)
{
    auto& dc = ctx->decisionContext;
    const auto& dcfg = dc.decisionConfig;

    // 推送空路径到 pathCache，确保 Phase 1 能匹配并调用 updateAllElements
    pushPathCache(pathCache, segFrameId, segTimestampMs,
                  originalImage, {}, {}, pathCacheLimit);
                  
    // 无道路、无金币、无 go_and_stop、无 door → 丢线回中
    // 加入行人距离判断：行人过近时先停车/蠕行，无危险行人才继续回中。
    // 无道路时 people 状态机因无中线不工作，距离由 people 元素按最新检测
    // 直接计算（内部读取其配置阈值），返回建议速度。
    int sendSpeed = dcfg.noRoadSpeed;
    const int personSpeed = elements::people::noRoadSpeed(latestDetections, imgSize.height);
    if (personSpeed >= 0) {
        sendSpeed = personSpeed;  // 0=停车，正=蠕行速度
    }
    // personSpeed == -1 → 无危险行人，保持 noRoadSpeed 正常回中

    // 三段共用同一回中角度（沿用现有 noRoadAngle 方向逻辑）
    const double angleAbs = elements::car::noRoadInAvoidingCar() ? dcfg.noRoadCarAngle : dcfg.noRoadAngle;
    double angle;
    if (elements::car::noRoadReverseDir(segTimestampMs)) {
        // 躲避期间/躲避完成后窗口内：按躲避车反方向回中
        // 偏左避让（offset<0.5）→ 向右回中（+angleAbs）；偏右避让 → 向左回中（-angleAbs）
        angle = (elements::car::getEvadeOffsetRatio() < 0.5f) ? angleAbs : -angleAbs;
    } else {
        // 正常丢线回中：按最近行驶方向（isRight 投票）决定符号
        angle = isRight() ? angleAbs : -angleAbs;
    }

    if (isCommBridgeOpen()) {
        ctx->sendQueue.enqueue(makeAngleSpeedCommand(angle, sendSpeed));
    }
}

float calcCurve(std::vector<cv::Point2f>& path)
{
    if (path.size() < 3) return 0.0f;

    // 计算曲率：使用三点法，取路径中间点及其前后各一个点
    const size_t midIdx = path.size() / 2;
    const cv::Point2f& p1 = path.front();
    const cv::Point2f& p2 = path[midIdx];
    const cv::Point2f& p3 = path.back();

    // 使用向量叉积计算曲率
    const float dx1 = p2.x - p1.x;
    const float dy1 = p2.y - p1.y;
    const float dx2 = p3.x - p2.x;
    const float dy2 = p3.y - p2.y;
    const float dx3 = p1.x - p3.x;
    const float dy3 = p1.y - p3.y;

    const float cross = dx1 * dy2 - dy1 * dx2;
    const float length1 = std::sqrt(dx1 * dx1 + dy1 * dy1);
    const float length2 = std::sqrt(dx2 * dx2 + dy2 * dy2);
    const float length3 = std::sqrt(dx3 * dx3 + dy3 * dy3);

    if (length1 == 0 || length2 == 0 || length3 == 0) return 0.0f;

    return 2.0f * std::abs(cross) / (length1 * length2 * length3);
}

// ============================================================================
// 统一渲染：检测框 + 分割掩码 + 中线 + 决策路径 → 单一窗口
// ============================================================================

// ============================================================================
// 决策工作线程
// ============================================================================
//
// 数据流：PP-YOLOE+/UNet pool → 直接取结果（无中间队列、无缓存 deque）
// Phase 1：FIFO 取一帧 PP-YOLOE+ → pathCache 匹配 → updateAllElements
// Phase 2：UNet pool 边取边处理（每轮最多 segPerIteration 帧）

/**
 * @brief 决策工作线程主循环（双轨制架构）
 *
 * 数据源：直接从 PP-YOLOE+/UNet pool 非阻塞取结果（timeout=0），无中间缓存。
 * detCache/segCache 已移除：pool 内部 finished_/completed_ map 已提供缓冲能力。
 *
 * Phase 1（检测驱动障碍更新）：
 *   从 PP-YOLOE+ pool FIFO 取一帧 → 在 pathCache 按帧号匹配中心线 →
 *   匹配成功调用 updateAllElements → 清理 pathCache。
 *   不匹配则丢弃（FIFO 最旧帧，pathCache 无对应快照则永不会匹配）。
 *
 * Phase 2（逐帧巡线）：
 *   从 UNet pool 边 drain 边处理，每轮最多 segPerIteration 帧：
 *   提取中线 → 选择道路中线 → 无障碍加速（updateNoObstacleBoost）→
 *   统一渲染 → 发送控制指令 → 存入 pathCache。
 *
 * @param ctx 应用上下文
 */
void decisionWorker(AppContext* ctx)
{
    const auto& cfg = ctx->decisionContext.decisionConfig;
    const uint64_t frameDelta = static_cast<uint64_t>(std::max(0, cfg.matchMaxFrames));
    const size_t pathCacheLimit = static_cast<size_t>(std::max(4, cfg.pathCacheSize));
    const int maxSegPerIteration = cfg.segPerIteration;
    auto& pathCache = ctx->decisionContext.pathCache;

    // 渲染用检测结果快照（每次 get() 后更新，跨迭代持久）
    std::vector<detect::Detection> latestDetections;

    // 透视矩阵已由 initFindLine() 统一计算，全局唯一，无需在此重复
    // Phase 2 首个 UNet 帧的阻塞超时（毫秒）。
    static constexpr int workerSleepMs = 2;

    while (ctx->isRunning.load(std::memory_order_acquire)) {

        bool processed = false;

        // ================================================================
        // Phase 1：取一帧 PP-YOLOE+ 检测 × pathCache 匹配
        // 检测源：仅 PP-YOLOE+（YOLOv8 任务已移除，Phase 1 仅此一个检测源）
        // ================================================================
        if (ctx->ppyoloeDetectContext.ppyoloeDetectPool.isInitialized()) {
            detect::InferResult ppyoloeResult;
            if (ctx->ppyoloeDetectContext.ppyoloeDetectPool.get(&ppyoloeResult, 0)) {
                processed = true;

                auto& dc = ctx->decisionContext;

                // go_and_stop 标牌检测 + door 检测 + 停车条件判定
                const int phase1ImgHeight =
                    (ppyoloeResult.original_image && !ppyoloeResult.original_image->empty())
                        ? ppyoloeResult.original_image->rows : 480;
                elements::go_and_stop::update(
                    ppyoloeResult.detections, ppyoloeResult.timestamp_ms, phase1ImgHeight,
                    *ppyoloeResult.original_image, dc);

                size_t pathIdx = 0;
                if (findPathForDetection(pathCache, ppyoloeResult.id,
                                         frameDelta, pathIdx)) {
                    const auto& snapshot = pathCache[pathIdx];
                    // 无论 path 是否为空都调用 updateAllElements，
                    // 各元素内部有 srcPath.size()<2 保护，空路径时非 coin 元素自行重置。
                    // coin::update() 不依赖 srcPath，可正常工作。
                    elements::DecisionInput input{
                        ppyoloeResult.detections,
                        *snapshot.original_image,
                        snapshot.path,
                        snapshot.timestamp_ms,
                        snapshot.pathXLookup,
                        snapshot.sideline_offset,
                        snapshot.pathIPM,
                        snapshot.road_mask
                    };
                    elements::updateAllElements(input, dc);

                    // 匹配成功：清理已消费的 pathCache
                    pathCache.erase(pathCache.begin(),
                                    pathCache.begin() + static_cast<long>(pathIdx) + 1);
                    detectFps.update();
                }
                // 不匹配则丢弃此帧（FIFO 取的最旧帧，pathCache 没有对应快照则永不会匹配）

                latestDetections = std::move(ppyoloeResult.detections);
            }
        }

        // ================================================================
        // Phase 2：边 drain UNet pool 边处理（每轮最多 segPerIteration 帧）
        //
        // 首个 UNet 帧用阻塞 get() 等待（kUnetBlockTimeoutMs），有数据时内核立即唤醒，
        // 无数据时线程挂起，不像 sleep() 那样定时醒来空转。后续帧用非阻塞 get(0) 一次性 drain。
        // ================================================================
        int segProcessed = 0;
        unet_seg::InferResult unetResult;
        while (
            segProcessed < maxSegPerIteration
            && ctx->unetSegContext.unetSegPool.get(unetResult, 0)
        ) {
            ++segProcessed;
            processed = true;
            segFps.update();

            if (!unetResult.original_image || unetResult.original_image->empty())
                continue;

            // 提取道路 mask
            cv::Mat originalRoadMask;
            for (const auto& obj : unetResult.classes) {
                if (obj.class_name == "road") {
                    originalRoadMask = obj.mask;
                    break;
                }
            }
            cv::Mat roadMask = originalRoadMask.clone();

            // 仅在检测到小车时剔除黄色区域，避免无车时误剔除非车辆黄色物体
            elements::car::removeCarFromRoadMask(originalRoadMask, roadMask, *unetResult.original_image);

            // 提取中心线：sideline 算法（透视变换 → 边线提取 → 中线生成）
            // centerLines 保持 IPM 坐标，选路后再仅对选中的中线做逆变换
            // 控制层直接使用 IPM 坐标，避免不必要的坐标变换
            std::vector<std::vector<cv::Point2f>> centerLines;  // IPM 空间
            centerLines.reserve(8);  // 预分配：典型场景 2~6 条中线
            if (!roadMask.empty()) {
                // 巡线专用大画布：变换到大画布避免远处内容被截断，提取后平移回标准 IPM 坐标
                cv::Mat laneMask;
                cv::warpPerspective(roadMask, laneMask, ctx->laneMatrix, ctx->laneIpmSize, cv::INTER_NEAREST);
                centerLines = sideline::extractCenterlines(laneMask);
                // 提取结果在大画布坐标，减 laneOffset 还原为标准 640×480 IPM 坐标
                for (auto& line : centerLines) {
                    for (auto& p : line) {
                        p -= ctx->laneOffset;
                    }
                }
            }

            // ctx->sendQueue.enqueue("-odom.get");

            const cv::Size imgSize = unetResult.original_image->size();

            // ---- 选择中线 + 控制指令 ----
            const uint64_t segFrameId = unetResult.id;
            const long long segTimestampMs = unetResult.timestamp_ms;
            bool hasPath = false;
            std::vector<cv::Point2f> baseImgPath;
            std::vector<cv::Point2f> outputImgPath;

            auto& dc = ctx->decisionContext;

            // ============================================================
            // RacePhase 状态机分发（三阶段独立，switch 无 fallthrough）
            // ============================================================

            switch (dc.racePhase) {

            // ============================================================
            // Start：起跑过门
            //   有中线 → 直接进入 In
            //   门未检测到 → 向前直行 base_speed 直到看到门
            //   门检测到   → 向门中间导航
            //   门出现过且已消失 → 进入 In
            // ============================================================
            case RacePhase::Start: {

                // 只要有中线就进入 In
                if (!centerLines.empty()) {
                    dc.racePhase = RacePhase::In;
                    elements::go_and_stop::reset();  // 清除 Start 阶段残留的标牌状态
                    std::cout << "[RacePhase] 检测到中线，Start→In" << std::endl;
                    pushPathCache(pathCache, segFrameId, segTimestampMs,
                                  unetResult.original_image, {}, {}, pathCacheLimit);
                    break;
                }

                static bool doorEverSeen = false;

                if (elements::go_and_stop::isDoorValid()) {
                    doorEverSeen = true;
                    // 门已检测到 → 向门中间导航
                    bool doorNavOk = elements::go_and_stop::navigateWhenNoRoad(
                        ctx, imgSize, outputImgPath);
                    if (doorNavOk) hasPath = true;
                } else {
                    // 门尚未检测到 → 向前直行 base_speed，直到看到门
                    if (isCommBridgeOpen()) {
                        ctx->sendQueue.enqueue(makeAngleSpeedCommand(0.0, control::getSpeed()));
                    }
                }

                pushPathCache(pathCache, segFrameId, segTimestampMs,
                              unetResult.original_image, {}, {}, pathCacheLimit);

                // 门出现过且已消失 → 进入 In
                if (doorEverSeen && !elements::go_and_stop::isDoorValid()) {
                    dc.racePhase = RacePhase::In;
                    elements::go_and_stop::reset();  // 清除 Start 阶段残留的标牌状态
                    std::cout << "[RacePhase] 门已消失，Start→In" << std::endl;
                }
                break;
            }

            // ============================================================
            // In：正常行驶（原有 Phase 2 全部逻辑）
            // ============================================================
            case RacePhase::In: {
                // ---- 正常巡线 ----
                // go_and_stop Phase 2：导航（只导航，不退出）
                bool gasHandled = false;
                elements::go_and_stop::navigateMarkClose(ctx, imgSize, outputImgPath, gasHandled);
                if (gasHandled) {
                    hasPath = true;
                    pushPathCache(pathCache, segFrameId, segTimestampMs,
                                    unetResult.original_image, {}, {}, pathCacheLimit);
                } else {
                    // ---- 右转期间（RightHold）：中线交给 sign 元素按斜率过滤 ----
                    // 剔除近端段接近水平的横线干扰；全部剔除后 centerLines 为空，
                    // 自然回退到下方 handleNoRoadScenario 丢线处理
                    elements::sign::filterRightingCenterlines(centerLines);

                    if (!centerLines.empty()) {
                        // ---- 有道路中线：IPM 空间选路 + 逆变换供避障元素 ----
                        const size_t size = centerLines.size();
                        std::vector<cv::Point2f> selectedIPMPath = 
                            size >= 2
                            ? centerLines[(size + ctx->decisionContext.sidelineDir) % size]
                            : centerLines.front()
                        ;

                        if (selectedIPMPath.size() >= 2) {
                            cv::perspectiveTransform(selectedIPMPath, baseImgPath, ctx->perspectiveMatrixInv);

                            outputImgPath = baseImgPath;
                            // 无障碍加速：无 car/people 活跃避障时切换 boost 速度
                            // （元素路径偏移已在 Phase 1 update 内经 sideline 生效，此处不再有路径改写）
                            elements::updateNoObstacleBoost(dc);


                            float rotateKGain = 0.0f;
                            if (cfg.rotateKGain.value > 0 
                                && (cfg.rotateKGain.activeCurve > 0 || cfg.rotateKGain.activeSlope > 0) 
                                && cfg.rotateKGain.activeErrorX > 0) {
                                // 计算道路首尾两点连线斜率
                                double roadSlope = 0.0;
                                if (!outputImgPath.empty()) {
                                    const auto v = outputImgPath.back() - outputImgPath.front();
                                    if (std::abs(v.x) > 1e-6) {
                                        roadSlope = v.y / v.x;
                                    }
                                }
                                if (std::abs(roadSlope) < cfg.rotateKGain.activeSlope) {
                                    rotateKGain = cfg.rotateKGain.value;
                                }

                                const float curve = calcCurve(selectedIPMPath);
                                if (curve > cfg.rotateKGain.activeCurve) {
                                    rotateKGain = cfg.rotateKGain.value;
                                }

                                if (elements::coin::shouldMakeLine(segTimestampMs)) {
                                    rotateKGain = cfg.rotateKGain.value;
                                }
                            }
                            // 金币路径仅在地图可执行时段生成：金币在跟踪中 + 各元素空闲
                            // + 处于"车辆躲避完成后一段时间内"（coin_after_avoid_ms 窗口，
                            //   0=不启用该限制）
                            if (elements::coin::shouldMakeLine(segTimestampMs)) {
                                elements::coin::makeLine(outputImgPath, ctx->decisionContext);
                            }
                            computeOutputAndSend(ctx, imgSize, outputImgPath, cfg.rotateKGain.activeErrorX, cfg.rotateKGain.speedFactor, rotateKGain, segTimestampMs);

                            std::vector<float> lut;
                            if (baseImgPath.size() >= 2) {
                                buildPathXLookup(lut, baseImgPath, imgSize.height);
                            }
                            pushPathCache(pathCache, segFrameId, segTimestampMs,
                                            unetResult.original_image, baseImgPath, lut, pathCacheLimit,
                                            selectedIPMPath, originalRoadMask);

                            hasPath = true;
                        } else {
                            pushPathCache(pathCache, segFrameId, segTimestampMs,
                                            unetResult.original_image, {}, {}, pathCacheLimit);
                        }
                    } else {
                        // ---- 无道路中线（含右转期间过滤后无有效中线）----
                        // coin / go_and_stop / door 导航 / 倒车恢复
                        handleNoRoadScenario(
                            ctx, imgSize, segFrameId, segTimestampMs,
                            unetResult.original_image, latestDetections, outputImgPath, hasPath,
                            pathCache, pathCacheLimit);
                    }
                }

                // ---- In→Stop 转换：STOP 标牌（HSV 红色）靠近底部 → 标牌消失 → Stop ----
                static bool markWasClose = false;
                if (elements::go_and_stop::isMarkCloseToBottom()
                    && elements::go_and_stop::isStop()) {
                    markWasClose = true;
                }
                if (markWasClose && !elements::go_and_stop::isMarkValid()) {
                    dc.racePhase = RacePhase::Stop;
                    std::cout << "[RacePhase] STOP标牌靠近后消失（HSV确认），In→Stop" << std::endl;
                }
                break;
            }

            // ============================================================
            // Stop：立即停车，退出程序
            // ============================================================
            case RacePhase::Stop: {
                if (isCommBridgeOpen()) {
                    ctx->sendQueue.enqueue(makeAngleSpeedCommand(0.0, 0));
                }
                ctx->isRunning.store(false, std::memory_order_release);
                hasPath = true;
                pushPathCache(pathCache, segFrameId, segTimestampMs,
                              unetResult.original_image, {}, {}, pathCacheLimit);
                break;
            }

            } // switch (dc.racePhase)

            // ---- 打包渲染数据，交给 showWorker 线程渲染 ----
            if (ctx->showFrameConfig.enableTask && dc.decisionConfig.enableRender) {
                RenderData rd;
                elements::car::drawDebug(*unetResult.original_image);
                rd.segImage = *unetResult.original_image;   // cv::Mat 浅拷贝（引用计数）
                rd.mask = roadMask;                          // 同上
                // centerLines 在 IPM 空间，渲染需逆变换回图像空间
                rd.allCenterlines.reserve(centerLines.size());
                for (const auto& cl : centerLines) {
                    std::vector<cv::Point2f> lineImage;
                    cv::perspectiveTransform(cl, lineImage, ctx->perspectiveMatrixInv);
                    rd.allCenterlines.emplace_back(std::move(lineImage));
                }
                rd.baseImgPath = hasPath ? std::move(baseImgPath) : std::vector<cv::Point2f>{};
                rd.outputImgPath = hasPath ? std::move(outputImgPath) : std::vector<cv::Point2f>{};
                rd.detections = latestDetections;            // 拷贝（跨迭代持久，不能 move）
                rd.hasRoad = hasPath;
                rd.detectFps = detectFps.get();
                rd.segFps = segFps.get();
                // 同步 FPS 到 DecisionContext，供 web_monitor 等外部任务读取
                ctx->decisionContext.detectFpsAtomic.store(rd.detectFps, std::memory_order_relaxed);
                ctx->decisionContext.segFpsAtomic.store(rd.segFps, std::memory_order_relaxed);
                ctx->decisionContext.renderedImageQueue.enqueue(std::move(rd));
            }

        }

        if (!processed) {
            std::this_thread::sleep_for(std::chrono::milliseconds(workerSleepMs));
        }
    }
}

}  // namespace

void initTask_decision(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: decision" << std::endl;
        return;
    }

    auto& decisionContext = ctx.decisionContext;
    auto& decisionConfig = decisionContext.decisionConfig;

    decisionConfig.enable = task.value("enable", decisionConfig.enable);
    decisionConfig.enableRender = task.value("enable_render", decisionConfig.enableRender);
    decisionConfig.matchMaxFrames = std::max(0, task.value(
        "match_max_frames", decisionConfig.matchMaxFrames));
    decisionConfig.workerSleepMs =
        task.value("worker_sleep_ms", decisionConfig.workerSleepMs);
    decisionConfig.pathCacheSize = std::max(4, task.value(
        "path_cache_size", decisionConfig.pathCacheSize));
    decisionConfig.segPerIteration = std::max(1, task.value(
        "seg_per_iteration", decisionConfig.segPerIteration));

    // 加载起步速度配置
    decisionConfig.startSpeed = task.value("start_speed", 70.0);

    decisionConfig.noRoadAngle = task.value("no_road_angle", decisionConfig.noRoadAngle);
    decisionConfig.noRoadCarAngle = task.value("no_road_car_angle", decisionConfig.noRoadCarAngle);
    decisionConfig.noRoadSpeed = task.value("no_road_speed", decisionConfig.noRoadSpeed);

    // 加载起步缓加速时长（毫秒），0 = 关闭缓加速
    decisionConfig.startupRampDurationMs = task.value(
        "startup_ramp_duration_ms", 0);

    // 初始化运行时基础速度（后续通过第一扇门时切换为 speed_lap2）
    decisionContext.baseSpeed = decisionConfig.startSpeed;

    // 起步缓加速：从 0 平滑过渡到目标速度（getSpeed 内部自动推进插值）
    control::setSpeed(800);
    control::setSpeed(decisionContext.baseSpeed, decisionConfig.startupRampDurationMs);

    const auto elementsJson = task.value(
        "elements", nlohmann::json::object());

    const auto carJson = elementsJson.value("car", nlohmann::json::object());
    elements::car::loadConfig(carJson);

    const auto peopleJson = elementsJson.value("people", nlohmann::json::object());
    elements::people::loadConfig(peopleJson);

    const auto coinJson = elementsJson.value("coin", nlohmann::json::object());
    elements::coin::loadConfig(coinJson);

    // go_and_stop 巡线补线配置（config.json → tasks.decision.elements.go_and_stop）
    // 功能：检测到路中间的 go_and_stop 标牌时，用标牌连线替换道路中线对应部分
    // go_and_stop 配置加载（config.json → tasks.decision.elements.go_and_stop）
    {
        const auto gasJson = elementsJson.value("go_and_stop", nlohmann::json::object());
        elements::go_and_stop::loadConfig(gasJson);
    }

    // sign 路牌识别配置（config.json → tasks.decision.elements.sign）
    // 功能：检测到路牌后停车，截取路牌区域调用大模型 API 判断岔路口方向
    {
        const auto signJson = elementsJson.value("sign", nlohmann::json::object());
        elements::sign::loadConfig(signJson);
    }

    // 无障碍加速配置（config.json → tasks.decision.no_obstacle_boost）
    // 功能：视野中没有汽车和行人时，通过 control::setSpeed() 切换到 boost_speed
    // 切换时自动调用 updatePdParams() 刷新 PD 参数
    const auto boostJson = task.value("no_obstacle_boost", nlohmann::json::object());
    decisionConfig.enableNoObstacleBoost = boostJson.value(
        "enable", decisionConfig.enableNoObstacleBoost);
    decisionConfig.noObstacleBoostSpeed = boostJson.value(
        "boost_speed", decisionConfig.noObstacleBoostSpeed);

    const auto& rotateKGainJson = task.value("rotate_k_gain", nlohmann::json::object());
    decisionConfig.rotateKGain.value = rotateKGainJson.value(
        "value", decisionConfig.rotateKGain.value);
    decisionConfig.rotateKGain.activeErrorX = rotateKGainJson.value(
        "active_error_x", decisionConfig.rotateKGain.activeErrorX);
    decisionConfig.rotateKGain.activeCurve = rotateKGainJson.value(
        "active_curve", decisionConfig.rotateKGain.activeCurve);
    decisionConfig.rotateKGain.activeSlope = rotateKGainJson.value(
        "active_slope", decisionConfig.rotateKGain.activeSlope);
    decisionConfig.rotateKGain.speedFactor = rotateKGainJson.value(
        "speed_factor", decisionConfig.rotateKGain.speedFactor);

    ctx.threads.emplace_back(decisionWorker, &ctx);
}
