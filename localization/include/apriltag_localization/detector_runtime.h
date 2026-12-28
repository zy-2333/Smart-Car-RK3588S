#ifndef DETECTOR_RUNTIME_H
#define DETECTOR_RUNTIME_H

#include <atomic>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

#include "apriltag_localization/coordinate_mapper.h"
#include "apriltag_localization/safe_queue.h"
#include "apriltag.h"

using ImageQueue = SafeQueue<cv::Mat, 3>;
using PoseQueue = SafeQueue<VehiclePose, 32>;

struct VisualizationFrame {
    cv::Mat originalGray;
    std::vector<apriltag_detection_t> detections;
    VehiclePose measuredPose;
    VehiclePose fusedPose;
    bool usedPrediction = false;
    double detectionFps = 0.0;
    double fusedFps = 0.0;
};

using VisualizationQueue = SafeQueue<VisualizationFrame, 5>;

struct DetectorContext {
    int cameraIndex = -1;
    ImageQueue* imageQueue = nullptr;
    PoseQueue* poseQueue = nullptr;
    VisualizationQueue* visualizationQueue = nullptr;
    const MapperOptions* options = nullptr;
    std::atomic<bool>* running = nullptr;
    int ignoreCornerFramesCounter = 0;
    cv::Rect cutRect;
    std::vector<apriltag_detection_t> cachedDetections;
    bool debug = false;
};

struct DetectorRuntimeConfig {
    int ignoreCornerFrames = 0;
    float quadDecimate = 1.5f;
    float quadSigma = 0.0f;
    bool refineEdges = false;
    int detectorThreads = 4;
    int maxHammingDistance = 0;
    float decisionMarginThreshold = 0.0f;
    int predictionHistoryFrames = 5;
    double predictionMaxExtrapolationSeconds = 1.0;
};

struct SendConfig {
    std::vector<PoseQueue*> poseQueueViews;
    std::string sendAddress;
    int sendPort = 0;
    std::atomic<bool>* running = nullptr;
    bool debug = false;
};

void configureDetectorRuntime(const DetectorRuntimeConfig& config);

void sendThread(SendConfig config);

void visualizationThread(
    std::vector<VisualizationQueue*> visualizationQueues,
    std::vector<int> cameraIndices,
    const MapperOptions* options,
    std::atomic<bool>* running
);

void detectThread(DetectorContext* context);

#endif
