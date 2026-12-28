#pragma once

#include <atomic>
#include <string>
#include <thread>
#include <vector>

#include "nlohmann/json.hpp"

#include "elements/decision_config.hpp"
#include "moodycamel/blockingconcurrentqueue.h"
#include "perception/rknn_ppyoloe_pool.hpp"
#include "perception/unet_seg_async.hpp"

// 读帧任务配置（摄像头/视频输入阶段）。
struct ReadFrameConfig {
    bool enableSave = false;
    std::string saveDir = "";
    int saveFps = 30;
    bool flipVertical = false;
};

// 可视化
struct ShowFrameConfig {
    bool enableTask = false;

    // 窗口显示：启用时调用 cv::imshow 显示融合画面（同时驱动键盘输入）
    bool enableWindow = false;

    // 视频保存：启用时将渲染帧写入 MP4 文件
    bool enableSave = false;
    std::string saveDir = "";
    int saveFps = 30;

    // UDP 视频流配置：将融合画面 JPEG 编码后通过 UDP 发送到用户电脑
    // 用途：替代 RealVNC 查看画面，大幅降低延迟
    bool enableStream = false;           // 是否启用 UDP 视频流
    std::string streamTargetIp = "";     // 目标 IP（用户电脑在热点中的 IP）
    int streamTargetPort = 5005;         // 目标端口（用户电脑接收端需监听此端口）
    int streamJpegQuality = 50;          // JPEG 压缩质量 (0-100)，越高质量越好但带宽越大
};

// PP-YOLOE+ 检测任务上下文：决策线程直接从 pool 取结果，无需中间队列。
struct PPYoloeDetectContext {
    detect::PPYoloeDetectPool ppyoloeDetectPool;
    bool enableRender = true;
};

// 分割任务上下文：决策线程直接从 pool 取结果 + 提取中线，无需中间队列。
struct UNetSegContext {
    unet_seg::UnetSegPool unetSegPool;
    bool enableRender = true;
    bool renderAllRoads = true;
};

// 应用级共享上下文：各任务通过队列和该结构体交换状态与数据。
struct AppContext {
    std::atomic<bool> isRunning{true};
    std::string cmd;
    std::mutex cmdMutex;
    moodycamel::BlockingConcurrentQueue<std::string> sendQueue{1024};
    moodycamel::BlockingConcurrentQueue<std::string> recvQueue{1024};

    nlohmann::json config;

    // ControlContext 已移除，转向模式、referenceRate、基础速度由 control.cpp 内部管理
    // 通过 control.h 的函数接口访问：getSteeringMode()、getReferenceRate()、getSpeed()

    ReadFrameConfig readFrameConfig;
    ShowFrameConfig showFrameConfig;

    PPYoloeDetectContext ppyoloeDetectContext;

    UNetSegContext unetSegContext;

    DecisionContext decisionContext;

    // 全局透视变换矩阵（原图 ↔ 变换空间），find_line 初始化时统一计算
    cv::Mat perspectiveMatrix = cv::Mat::eye(3, 3, CV_64F);
    cv::Mat perspectiveMatrixInv = cv::Mat::eye(3, 3, CV_64F);

    // 巡线专用大画布透视变换（原图→大画布 IPM），仅巡线使用，全局 perspectiveMatrix 不变
    cv::Mat laneMatrix = cv::Mat::eye(3, 3, CV_64F);
    // 大画布尺寸（= 640·lane_ipm_scale × 480·lane_ipm_scale）
    cv::Size laneIpmSize{1280, 960};
    // 大画布相对标准画布的平移量，提取后点列减去此量还原为标准 IPM 坐标
    cv::Point2f laneOffset{0.0f, 0.0f};

    std::vector<std::thread> threads;
};
