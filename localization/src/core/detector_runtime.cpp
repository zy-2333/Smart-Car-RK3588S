#include <opencv2/highgui.hpp>

#include "apriltag_localization/detector_runtime.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <deque>
#include <iostream>
#include <thread>
#include <utility>

#include "apriltag_localization/apriltag_detector.h"
#include "common/image_u8.h"
#include "apriltag_localization/network_sender.h"
#include "apriltag_localization/visualization.h"

namespace {

DetectorRuntimeConfig g_runtimeConfig;

struct TimedPose {
    double x = 0.0;
    double y = 0.0;
    double angle = 0.0;
    long long timestampMs = 0;
};

struct MotionEstimate {
    double forwardSpeed = 0.0;
    double yawRate = 0.0;
    bool valid = false;
};

cv::Rect constrainRectToImage(const cv::Rect& src_rect, const cv::Size& img_size)
{
    int img_w = img_size.width;
    int img_h = img_size.height;

    int x = (std::max)(src_rect.x, 0);
    x = (std::min)(x, img_w - 1);

    int y = (std::max)(src_rect.y, 0);
    y = (std::min)(y, img_h - 1);

    int width = src_rect.width;
    int max_valid_width = img_w - x;
    width = (std::min)(width, max_valid_width);
    width = (std::max)(width, 0);

    int height = src_rect.height;
    int max_valid_height = img_h - y;
    height = (std::min)(height, max_valid_height);
    height = (std::max)(height, 0);

    return cv::Rect(x, y, width, height);
}

bool hasTagId(const std::vector<apriltag_detection_t>& detections, int id)
{
    for (const auto& detection : detections) {
        if (detection.id == id) {
            return true;
        }
    }
    return false;
}

bool dequeueLatestPose(PoseQueue* queue, VehiclePose& latestPose)
{
    VehiclePose pose;
    bool hasPose = false;
    while (queue->dequeue(pose)) {
        latestPose = pose;
        hasPose = true;
    }
    return hasPose;
}

bool dequeueLatestVisualizationFrame(VisualizationQueue* queue, VisualizationFrame& latestFrame)
{
    VisualizationFrame frame;
    bool hasFrame = false;
    while (queue->dequeue(frame)) {
        latestFrame = std::move(frame);
        hasFrame = true;
    }
    return hasFrame;
}

/**
 * @brief 将弧度角归一化到 [-pi, pi] 区间。
 * @param angle 输入弧度角。
 * @return 归一化后的弧度角。
 */
double normalizeAngleRadians(double angle)
{
    while (angle > CV_PI) {
        angle -= 2.0 * CV_PI;
    }
    while (angle < -CV_PI) {
        angle += 2.0 * CV_PI;
    }
    return angle;
}

/**
 * @brief 将时间戳队列裁剪到滑动时间窗口内。
 * @param timestamps 毫秒级时间戳队列，会原地移除过期元素。
 * @param nowTimestamp 当前毫秒时间戳。
 * @param windowMs 窗口长度，单位毫秒。
 * @return 无。
 */
void trimTimestampWindow(std::deque<long long>& timestamps, long long nowTimestamp, long long windowMs)
{
    while (!timestamps.empty() && nowTimestamp - timestamps.front() > windowMs) {
        timestamps.pop_front();
    }
}

/**
 * @brief 将有效测量位姿加入历史队列，并限制历史长度。
 * @param poseHistory 历史位姿（带时间戳），按时间从旧到新排列。
 * @param pose 当前测量位姿。
 * @param timestampMs 当前位姿对应的毫秒时间戳。
 * @param maxHistoryFrames 允许保留的最大历史帧数。
 * @return 无。
 */
void appendPoseHistory(
    std::deque<TimedPose>& poseHistory,
    const VehiclePose& pose,
    long long timestampMs,
    int maxHistoryFrames
)
{
    if (!pose.valid) {
        return;
    }

    poseHistory.push_back(TimedPose{pose.x, pose.y, pose.angle, timestampMs});
    const std::size_t limit = static_cast<std::size_t>((std::max)(2, maxHistoryFrames));
    while (poseHistory.size() > limit) {
        poseHistory.pop_front();
    }
}

/**
 * @brief 根据最近若干帧历史位姿估计前向速度与偏航角速度。
 * @param poseHistory 历史位姿（带时间戳），按时间从旧到新排列。
 * @param historyFrames 参与估计的最近历史帧数。
 * @return 运动估计结果，包含前向速度、偏航角速度和有效性标记。
 */
MotionEstimate estimateMotionFromHistory(
    const std::deque<TimedPose>& poseHistory,
    int historyFrames
)
{
    MotionEstimate estimate;
    if (poseHistory.size() < 2) {
        return estimate;
    }

    const std::size_t sampleCount = (std::min)(
        poseHistory.size(),
        static_cast<std::size_t>((std::max)(2, historyFrames))
    );
    const std::size_t startIndex = poseHistory.size() - sampleCount;

    double sumForwardSpeed = 0.0;
    double sumYawRate = 0.0;
    int validSegments = 0;

    for (std::size_t i = startIndex + 1; i < poseHistory.size(); ++i) {
        const TimedPose& prev = poseHistory[i - 1];
        const TimedPose& curr = poseHistory[i];
        const double dt = static_cast<double>(curr.timestampMs - prev.timestampMs) / 1000.0;
        if (dt <= 1e-6) {
            continue;
        }

        const double dx = curr.x - prev.x;
        const double dy = curr.y - prev.y;

        // 使用上一帧姿态作为小车前向方向。
        const double forwardX = std::cos(prev.angle);
        const double forwardY = std::sin(prev.angle);
        const double forwardDisplacement = dx * forwardX + dy * forwardY;

        const double yawDelta = normalizeAngleRadians(curr.angle - prev.angle);

        sumForwardSpeed += forwardDisplacement / dt;
        sumYawRate += yawDelta / dt;
        validSegments++;
    }

    if (validSegments <= 0) {
        return estimate;
    }

    estimate.forwardSpeed = sumForwardSpeed / static_cast<double>(validSegments);
    estimate.yawRate = sumYawRate / static_cast<double>(validSegments);
    estimate.valid = true;
    return estimate;
}

/**
 * @brief 当前帧缺失检测时，利用历史运动状态预测小车位姿。
 * @param poseHistory 历史位姿（带时间戳），按时间从旧到新排列。
 * @param nowTimestamp 当前毫秒时间戳。
 * @param historyFrames 参与运动估计的最近历史帧数。
 * @return 预测位姿；当无法预测时 valid=false。
 */
VehiclePose predictPoseFromHistory(
    const std::deque<TimedPose>& poseHistory,
    long long nowTimestamp,
    int historyFrames,
    double maxExtrapolationSeconds
)
{
    VehiclePose predicted;
    if (poseHistory.empty()) {
        return predicted;
    }

    const MotionEstimate motion = estimateMotionFromHistory(poseHistory, historyFrames);
    if (!motion.valid) {
        return predicted;
    }

    const TimedPose& latestPose = poseHistory.back();
    double dt = static_cast<double>(nowTimestamp - latestPose.timestampMs) / 1000.0;
    if (dt < 0.0) {
        dt = 0.0;
    }

    // 限制外推时长，避免长时间丢检导致漂移过大。
    const double maxExtrapolation = (std::max)(0.0, maxExtrapolationSeconds);
    dt = (std::min)(dt, maxExtrapolation);

    const double predictedAngle = normalizeAngleRadians(latestPose.angle + motion.yawRate * dt);
    const double headingForTranslation = normalizeAngleRadians(latestPose.angle + motion.yawRate * dt * 0.5);

    predicted.x = latestPose.x + motion.forwardSpeed * std::cos(headingForTranslation) * dt;
    predicted.y = latestPose.y + motion.forwardSpeed * std::sin(headingForTranslation) * dt;
    predicted.angle = predictedAngle;
    predicted.valid = true;
    return predicted;
}

/**
 * @brief 获取单调递增毫秒时间戳（用于时间间隔测量）。
 * @param 无。
 * @return 来自 steady_clock 的毫秒时间戳。
 */
long long getSteadyTimestamp()
{
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

}

void configureDetectorRuntime(const DetectorRuntimeConfig& config)
{
    g_runtimeConfig = config;
}

void sendThread(SendConfig config)
{
    NetworkSender sender;
    if (!sender.initialize(config.sendAddress, config.sendPort)) {
        std::cout << "Failed to initialize network sender." << std::endl;
    }

    std::cout << "Sending data..." << std::endl;

    long long prevTimestamp = getSteadyTimestamp();
    int sendCount = 0;

    while (config.running->load(std::memory_order_acquire)) {
        try {
            double x = 0;
            double y = 0;
            double angleCos = 0;
            double angleSin = 0;
            int n = 0;

            for (PoseQueue* queue : config.poseQueueViews) {
                VehiclePose pose;
                if (dequeueLatestPose(queue, pose)) {
                    n++;
                    x += pose.x;
                    y += pose.y;
                    angleCos += std::cos(pose.angle);
                    angleSin += std::sin(pose.angle);
                }
            }

            if (n > 0) {
                x /= n;
                y /= n;
                angleCos /= n;
                angleSin /= n;

                double angle = std::atan2(angleSin, angleCos) / CV_PI * 180.0f;

                std::string sendStr = "{ \"type\": \"robot_position\", \"pos\": ["
                    + std::to_string(y) + ", 0.16, " + std::to_string(x)
                    + "], \"euler\": [0.0, " + std::to_string(angle) + ", 0.0] }";

                if (config.debug) {
                    sendStr += ", \"send_ts\": " + std::to_string(getSteadyTimestamp());
                }

                if (!sender.send(sendStr)) {
                    std::cout << "Failed to send data." << std::endl;
                }

                sendCount++;
                long long timestamp = getSteadyTimestamp();
                if (timestamp - prevTimestamp >= 1000) {
                    std::cout << "Send FPS: " << sendCount << std::endl;
                    sendCount = 0;
                    prevTimestamp = timestamp;
                }
            } else {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
        }
        catch (const std::exception& e) {
            std::cout << e.what() << std::endl;
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    }
}

void visualizationThread(
    std::vector<VisualizationQueue*> visualizationQueues,
    std::vector<int> cameraIndices,
    const MapperOptions* options,
    std::atomic<bool>* running
)
{
    std::vector<std::string> windowNames;
    windowNames.reserve(cameraIndices.size());
    for (int cameraIndex : cameraIndices) {
        windowNames.push_back("Camera " + std::to_string(cameraIndex) + " Combined View");
    }

    while (running->load(std::memory_order_acquire)) {
        bool hasUpdatedFrame = false;

        for (std::size_t i = 0; i < visualizationQueues.size(); ++i) {
            VisualizationFrame frame;
            if (!dequeueLatestVisualizationFrame(visualizationQueues[i], frame)) {
                continue;
            }

            cv::Mat combinedView = renderCombinedView(
                frame.originalGray,
                frame.detections,
                frame.measuredPose,
                frame.fusedPose,
                frame.usedPrediction,
                frame.detectionFps,
                frame.fusedFps,
                *options
            );
            cv::imshow(windowNames[i], combinedView);
            hasUpdatedFrame = true;
        }

        const int key = cv::waitKey(1);
        if (key == 'q' || key == 'Q') {
            running->store(false, std::memory_order_release);
            break;
        }

        if (!hasUpdatedFrame) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    }
}

void detectThread(DetectorContext* context)
{
    AprilTagDetector detector;
    detector.setParams(
        g_runtimeConfig.quadDecimate,
        g_runtimeConfig.quadSigma,
        g_runtimeConfig.detectorThreads,
        false,
        g_runtimeConfig.refineEdges
    );
    detector.setMaxHammingDistance(g_runtimeConfig.maxHammingDistance);
    detector.setMinDecisionMargin(g_runtimeConfig.decisionMarginThreshold);

    for (const auto& referencePoint : context->options->referencePoints) {
        detector.addAllowedId(referencePoint.id);
    }
    detector.addAllowedId(context->options->vehicleId);

    std::deque<TimedPose> measuredPoseHistory;
    std::deque<long long> detectedPoseTimestamps;
    std::deque<long long> fusedPoseTimestamps;
    const long long fpsWindowMs = 1000;

    long long maxDetectionTime = 0;
    long long prevDetectionTime = getSteadyTimestamp();

    while (context->running->load(std::memory_order_acquire)) {
        cv::Mat originalGray;
        cv::Mat gray;
        if (!context->imageQueue->dequeue(originalGray)) {
            continue;
        }
        long long startDetectionTime = getSteadyTimestamp();

        cv::Rect appliedCutRect;
        bool useCutDetection = false;
        if (context->ignoreCornerFramesCounter <= g_runtimeConfig.ignoreCornerFrames
            && !context->cutRect.empty()) {
            appliedCutRect = context->cutRect;
            gray = originalGray(context->cutRect).clone();
            useCutDetection = true;
        } else {
            gray = originalGray;
        }

        image_u8_t img = { gray.cols, gray.rows, gray.cols, gray.data };
        std::vector<apriltag_detection_t> detections = detector.detectFiltered(&img);

        if (useCutDetection) {
            for (auto& detection : detections) {
                detection.c[0] += appliedCutRect.x;
                detection.c[1] += appliedCutRect.y;
                for (int i = 0; i < 4; i++) {
                    detection.p[i][0] += appliedCutRect.x;
                    detection.p[i][1] += appliedCutRect.y;
                }
            }

            // 找不到车时全图检测一次，但不更新参考点缓存
            if (!hasTagId(detections, context->options->vehicleId)) {
                gray = originalGray;
                image_u8_t fullImg = { gray.cols, gray.rows, gray.cols, gray.data };
                detections = detector.detectFiltered(&fullImg);
            }

            apriltag_detection_t vehicleDetection;
            bool foundVehicle = false;
            for (const auto& detection : detections) {
                if (detection.id == context->options->vehicleId) {
                    vehicleDetection = detection;
                    foundVehicle = true;
                    break;
                }
            }

            if (foundVehicle) {
                bool replaced = false;
                for (auto& cachedDetection : context->cachedDetections) {
                    if (cachedDetection.id == context->options->vehicleId) {
                        cachedDetection = vehicleDetection;
                        replaced = true;
                        break;
                    }
                }

                if (!replaced) {
                    context->cachedDetections.push_back(vehicleDetection);
                }

                detections = context->cachedDetections;
            }
        }

        VehiclePose measuredPose = CoordinateMapper::computeVehiclePose(
            detections,
            *context->options,
            useCutDetection
        );

        const long long nowTimestamp = getSteadyTimestamp();

        VehiclePose fusedPose = measuredPose;
        bool usedPrediction = false;

        if (measuredPose.valid) {
            appendPoseHistory(
                measuredPoseHistory,
                measuredPose,
                nowTimestamp,
                g_runtimeConfig.predictionHistoryFrames
            );
            detectedPoseTimestamps.push_back(nowTimestamp);
        } else {
            fusedPose = predictPoseFromHistory(
                measuredPoseHistory,
                nowTimestamp,
                g_runtimeConfig.predictionHistoryFrames,
                g_runtimeConfig.predictionMaxExtrapolationSeconds
            );
            usedPrediction = fusedPose.valid;
        }

        if (measuredPose.valid) {
            if (useCutDetection && !context->cutRect.empty()) {
                for (const auto& detection : detections) {
                    if (detection.id == context->options->vehicleId) {
                        const double cutW = static_cast<double>(context->cutRect.width);
                        const double cutH = static_cast<double>(context->cutRect.height);
                        const double cutX = detection.c[0] - cutW / 2.0;
                        const double cutY = detection.c[1] - cutH / 2.0;

                        // 切割检测成功时，仅平移切割框中心，保持框尺寸不变。
                        context->cutRect = constrainRectToImage(
                            cv::Rect(static_cast<int>(cutX),
                                     static_cast<int>(cutY),
                                     static_cast<int>(cutW),
                                     static_cast<int>(cutH)),
                            originalGray.size()
                        );
                        break;
                    }
                }
            }

            if (context->ignoreCornerFramesCounter > g_runtimeConfig.ignoreCornerFrames
                || context->cutRect.empty()) {
                context->cachedDetections = detections;
                for (auto detection : detections) {
                    if (detection.id == context->options->vehicleId) {
                        double cutW = gray.cols / 2.0;
                        double cutH = gray.rows / 2.0;
                        double cutX = detection.c[0] - cutW / 2;
                        double cutY = detection.c[1] - cutH / 2;
                        context->cutRect = constrainRectToImage(
                            cv::Rect(static_cast<int>(cutX),
                                     static_cast<int>(cutY),
                                     static_cast<int>(cutW),
                                     static_cast<int>(cutH)),
                            cv::Size(gray.cols, gray.rows)
                        );
                    }
                }
                context->ignoreCornerFramesCounter = 0;
            }
        }

        if (fusedPose.valid) {
            fusedPoseTimestamps.push_back(nowTimestamp);
            if (!context->poseQueue->enqueue(fusedPose)) {
                std::cout << "Failed to enqueue pose result." << std::endl;
            }
        }

        trimTimestampWindow(detectedPoseTimestamps, nowTimestamp, fpsWindowMs);
        trimTimestampWindow(fusedPoseTimestamps, nowTimestamp, fpsWindowMs);
        const double detectionFps = static_cast<double>(detectedPoseTimestamps.size());
        const double fusedFps = static_cast<double>(fusedPoseTimestamps.size());

        if (context->visualizationQueue != nullptr) {
            VisualizationFrame frame;
            frame.originalGray = std::move(originalGray);
            frame.detections = std::move(detections);
            frame.measuredPose = measuredPose;
            frame.fusedPose = fusedPose;
            frame.usedPrediction = usedPrediction;
            frame.detectionFps = detectionFps;
            frame.fusedFps = fusedFps;
            context->visualizationQueue->enqueue(std::move(frame));
        }

        if (context->debug)
        {
            long long endDetectionTime = getSteadyTimestamp();
            long long detectionDuration = endDetectionTime - startDetectionTime;
            if (detectionDuration > maxDetectionTime) {
                maxDetectionTime = detectionDuration;
            }
            std::cout << "Detection time: " << detectionDuration << " ms" << std::endl;
            if (endDetectionTime > prevDetectionTime + 1000) {
                std::cout << "Max detection time: " << maxDetectionTime << " ms" << std::endl;
                prevDetectionTime = endDetectionTime;
                maxDetectionTime = 0;
            }
        }

        context->ignoreCornerFramesCounter++;
    }
}
