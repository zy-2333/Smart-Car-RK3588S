#pragma once

#include <atomic>
#include <deque>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "moodycamel/blockingconcurrentqueue.h"

#include "perception/rknn_ppyoloe_pool.hpp"

// ============================================================
// 路径快照 —— 巡线阶段写入，障碍更新阶段按帧号检索
// ============================================================
// 每帧分割结果巡线后，将其中心线和原始图像存入此快照。
// Phase 1 用检测帧号匹配快照，提取道路中线进行障碍定位。
// 容量由 decision.path_cache_size 控制，旧快照在匹配成功后清理。
struct PathSnapshot {
    uint64_t frame_id = 0;
    long long timestamp_ms = 0;
    std::shared_ptr<cv::Mat> original_image;  // shared_ptr 避免 pathCache 存储时的深拷贝
    std::vector<cv::Point2f> path;             // 道路中心线点列（IPM 空间浮点）
    // 预计算的道路中线 X 坐标查找表（按 Y 索引 → X 坐标）。
    // Phase 2 巡线时构建一次存入快照，Phase 1 各元素（coin/people）直接复用，
    // 避免每帧每个元素重复调用 buildPathXLookup 分配 480×4=~2KB 并插值。
    std::vector<float> pathXLookup;
    // 生成此快照时 sideline 的 offset_pixels（= ratio × road_width）。
    // Phase 1 coin 元素用此值替代 sideline::getOffsetPx()，
    // 保证偏移基准与道路中线严格一致（消除时序偏差）。
    float sideline_offset = 0.0f;
    // Phase 2 巡线时选中的 IPM 空间道路中线（与 path 对应，path 为逆变换后的图像空间）。
    // Phase 1 各元素（coin/car）直接复用，避免每帧重复 cv::perspectiveTransform 正向变换。
    std::vector<cv::Point2f> pathIPM;
    // 道路分割掩码（CV_8UC1，原图空间，尺寸与 original_image 一致）。
    // Phase 2 写入时可能已剔除车辆黄色区域（car::removeCarFromRoadMask 原地修改）。
    // Phase 1 各元素（car 躲避方向判定）直接复用，避免跨线程重复持有分割结果。
    // 浅拷贝共享底层数据，无深拷贝开销。空掩码表示无道路。
    cv::Mat road_mask;
};

// ============================================================
// 决策任务配置：控制检测/分割匹配窗口和各元素避障参数。
// ============================================================
struct DecisionConfig {
    bool enable = false;
    bool enableRender = true;
    // 检测帧与分割帧的帧号匹配最大允许差值。
    // YOLO 和 UNet 从同一帧源 dispatch，帧号同步递增。
    // 推理池可能丢弃少量帧，设为 2 可容忍丢帧后仍正确配对，
    // 设为 1 则严格匹配。过大会将不同场景的帧错配。
    int matchMaxFrames = 2;
    // 路径快照缓存容量（最小会被约束到 4）。
    // 路径快照由 Phase 2 巡线时写入，Phase 1 障碍更新时按帧号检索。
    // 调参：YOLO 比 UNet 延迟越大，需要越大的容量保留历史快照。
    // 默认 20 帧可覆盖检测滞后 16 帧 + 匹配窗口 2 帧 + 余量 2 帧。
    int pathCacheSize = 20;
    // 无新数据时 worker 线程休眠时长（毫秒）
    int workerSleepMs = 2;
    // Phase 2 每轮最大处理分割帧数：直接从 pool 取并处理，边 drain 边消费。
    // 调参：值越小循环速率越快（每轮 YOLO drain 更及时）；
    //       值越大单轮处理更多分割帧但循环变慢。
    // 推荐 3~5，UNet 推理显著快于 YOLO 时选较小值。
    int segPerIteration = 1;
    // 各元素配置已内部化至对应 element_*.cpp（Config 结构体 + 实例均在 cpp 内，
    // 仅通过 loadConfig(json) 与 isEnabled() 等接口访问）。

    double noRoadAngle = 0;
    double noRoadCarAngle = 0.3;
    int noRoadSpeed = 800;

    // ===== 起步速度配置 =====
    // 从 config.json["tasks"]["decision"]["start_speed"] 加载
    // 发车阶段的基础速度，通过第一扇门后自动切换为 speed_lap2
    // 推荐：50~70，配合 speed_pd 使用时自动匹配对应 PD 参数
    double startSpeed = 900.0;

    // ===== 起步缓加速配置 =====
    // 发车阶段从 0 线性加速到 start_speed 的时长（毫秒），0 = 关闭缓加速（兼容旧行为）
    // 缓加速在 Start→In 过渡后继续自然完成，仅外部 setSpeed() 调用会打断
    int startupRampDurationMs = 0;

    // ===== 无障碍加速配置 =====
    // 功能：当视野中没有汽车和行人时，自动切换到指定的高速度
    // 工作原理：调用 control::setSpeed() 直接设置基础速度（traffic_light / speed_limit 已移除，
    //           不再有检查点 speedFactor 乘法链，最终速度即当前基础速度）
    // 切换时自动调用 updatePdParams() 刷新 PD 参数，匹配 speed_pd 表中对应条目

    // 【总开关】true=启用无障碍加速，false=保持原有速度逻辑不变
    bool enableNoObstacleBoost = false;

    // 【目标速度】无障碍时直接设置的基础速度值
    // 与 boost_factor 的区别：不再乘系数，而是直接指定目标速度
    // 配合 speed_pd 使用：速度切换时自动匹配对应的 PD 参数
    // 推荐：略高于正常路段速度，如正常 70 → boost_speed 100
    double noObstacleBoostSpeed = 100.0;

    struct RotateKGainConfig
    {
        float value = 1.0f;        // 增益值，范围 0.0-10.0
        float activeErrorX = 0.4f;  // 激活角度阈值（弧度），低于此角度不应用增益
        float activeCurve = 0.0f;  // 激活曲率阈值（像素/弧度），低于此曲率不应用增益
        float activeSlope = 0.0f;  // 激活道路斜率阈值（像素/像素），低于此斜率不应用增益
        float speedFactor = 0.6f;   // 速度因子，用于计算激活时的速度
    } rotateKGain;
};

// ============================================================
// 渲染数据包 —— decisionWorker 打包，showWorker 消费并渲染
// ============================================================
// 封装 renderUnifiedFrame 所需的全部数据，通过队列从决策线程传递到显示线程。
// cv::Mat 使用浅拷贝（引用计数），vector 使用移动语义，开销可控。
struct RenderData {
    cv::Mat segImage;                                   // 分割帧原始图像（透视变换后），渲染基底
    cv::Mat mask;                                       // 道路分割掩码 CV_8UC1
    std::vector<std::vector<cv::Point2f>> allCenterlines; // 全部检测到的中线
    std::vector<cv::Point2f> baseImgPath;                    // 选中的道路中线（避障前基准线）
    std::vector<cv::Point2f> outputImgPath;                  // 最终巡线/导航路径（避障偏移已在 Phase 1 经 sideline 生效）
    std::vector<detect::Detection> detections;  // 检测结果
    bool hasRoad = false;                               // 是否有线
    int detectFps = 0;                                  // 检测 FPS（由 decisionWorker 填入）
    int segFps = 0;                                     // 分割 FPS（由 decisionWorker 填入）
};

// ============================================================
// 全过程状态机：控制从起跑到终点的完整流程
//   Start → In → Stop
//   Start: 一帧判断中线 → 有则 In（调试）/ 无则向门导航 → 门消失 → In（正式比赛）
//   In:    正常行驶，go_and_stop 停车条件满足 → Stop
//   Stop:  立即停车，退出程序
// ============================================================
enum class RacePhase { Start, In, Stop };

// ============================================================
// 活跃障碍类型 —— 已随 applyActiveObstacle 体系移除：
//   各元素路径偏移全部在 Phase 1 update 内经 sideline::setOffsetRatio 生效，
//   无障碍加速（updateNoObstacleBoost）直接内联查询 car/people 的 isActive，
//   不再需要调度层维护"当前活跃障碍"枚举。
// ============================================================

// ============================================================
// 决策上下文：运行时状态
// ============================================================
struct DecisionContext {
    // ============================================================
    // 热路径字段（每帧 Phase 2 访问，集中到结构体前部）
    //
    // 利用 CPU cache line 局部性（ARM A76 L1 cache line = 64B），
    // 一次 cache miss 即可命中全部高频字段，避免多次内存访问。
    // 以下 ~40B 的字段在单 cache line 内即可全部加载。
    // ============================================================

    // 运行时基础速度：初始值从 DecisionConfig::startSpeed 复制，
    // 通过第一扇门后切换为 speed_lap2。所有速度恢复逻辑读此变量，不直接读 DecisionConfig。
    double baseSpeed = 900.0;

    // 巡线方向：0=左道左线，1=左道右线，-1=右道右线，-2=右道左线
    int sidelineDir = 0;

    // 全过程状态机，decisionWorker Phase 2 中 switch 分发
    RacePhase racePhase = RacePhase::Start;

    // 无障碍加速运行时状态，由 elements::updateNoObstacleBoost 自动管理
    bool boostActive = false;

    // 推理帧率快照（decisionWorker 每轮更新，web_monitor 等外部任务只读）
    std::atomic<int> detectFpsAtomic{0};
    std::atomic<int> segFpsAtomic{0};

    // ============================================================
    // 路牌识别（低频，仅 sign 元素和识别任务访问）
    // ============================================================

    // sign::update() 每轮 Phase 1 检查 signRecognitionDone：
    //   true  → 读取 result 设置 roadDirection，恢复速度，重置状态
    //   false → 保持停车（control::setSpeed(0)），持续推图到队列
    std::string signRecognitionResult = "";  // "Y" / "N" / ""（空=未完成）
    std::atomic<bool> signRecognitionDone{false};
    // 路牌裁剪图像队列：sign::update() 推入，识别线程阻塞取出
    moodycamel::BlockingConcurrentQueue<cv::Mat> signImageQueue{8};

    // ============================================================
    // 大体积/低频字段（配置 + 容器，放到结构体尾部）
    // DecisionConfig ~4KB，BlockingConcurrentQueue 和 deque 各有独立堆内存
    // ============================================================

    DecisionConfig decisionConfig;

    moodycamel::BlockingConcurrentQueue<RenderData> renderedImageQueue{3};

    // 路径快照缓存 —— Phase 2 巡线时写入，Phase 1 障碍更新时按帧号检索。
    // 容量由 decision.path_cache_size 配置（默认 20），decisionWorker 中 trim 控制上限。
    std::deque<PathSnapshot> pathCache;

    // ============================================================
    // 指针（初始化时设置一次，运行时只读，放到最后不影响热路径）
    // ============================================================

    // 透视矩阵指针，指向 AppContext 全局实例，各元素通过 DecisionContext 访问
    const cv::Mat* perspectiveMatrix = nullptr;
    const cv::Mat* perspectiveMatrixInv = nullptr;
};

// 速度管理已移至 control 模块
// 使用 control::setSpeed(speed) 设置基础速度
// 使用 control::getSpeed() 获取当前基础速度
