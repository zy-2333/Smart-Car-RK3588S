/**
 * @brief 主文件
 * 文件内容：读取配置、初始化资源、启动线程与采集主循环
 */

#include <atomic>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <opencv2/opencv.hpp>
#ifdef CV_UTILS_LOGGING_HPP
#include <opencv2/core/utils/logging.hpp>
#endif

#include "apriltag_localization/camera_selection.h"
#include "apriltag_localization/config.h"
#include "apriltag_localization/detector_runtime.h"

namespace {

void fillRuntimeConfig(const FileConfig& fileConfig, DetectorRuntimeConfig& runtimeConfig)
{
    runtimeConfig.ignoreCornerFrames = fileConfig.cornerIgnoreFrames;
    runtimeConfig.quadDecimate = fileConfig.quadDecimate;
    runtimeConfig.quadSigma = fileConfig.quadSigma;
    runtimeConfig.refineEdges = fileConfig.refineEdges;
    runtimeConfig.detectorThreads = fileConfig.detectorThreads;
    runtimeConfig.maxHammingDistance = fileConfig.maxHammingDistance;
    runtimeConfig.decisionMarginThreshold = fileConfig.decisionMarginThreshold;
    runtimeConfig.predictionHistoryFrames = fileConfig.predictionHistoryFrames;
    runtimeConfig.predictionMaxExtrapolationSeconds =
        fileConfig.predictionMaxExtrapolationSeconds;
}

std::vector<int> resolveSelectedCameras(
    const FileConfig& fileConfig,
    const std::vector<int>& availableCameras
)
{
    if (fileConfig.askUserForCameras) {
        return selectCamerasInteractively(availableCameras);
    }
    if (fileConfig.useAllCameras) {
        return availableCameras;
    }
    return selectCamerasFromConfig(availableCameras, fileConfig.cameraIndices);
}

bool openSelectedCameras(const std::vector<int>& selectedCameras, std::vector<cv::VideoCapture>& captures)
{
    captures.clear();
    captures.reserve(selectedCameras.size());

    for (int cameraIndex : selectedCameras) {
        captures.emplace_back(cameraIndex);
        if (!captures.back().isOpened()) {
            std::cout << "Failed to open camera " << cameraIndex << std::endl;
            return false;
        }
    }

    return true;
}

void printOpenedCameras(const std::vector<int>& selectedCameras)
{
    std::cout << "Successfully opened cameras: ";
    for (std::size_t i = 0; i < selectedCameras.size(); ++i) {
        std::cout << selectedCameras[i];
        if (i + 1 < selectedCameras.size()) {
            std::cout << ", ";
        }
    }
    std::cout << std::endl;
}

void raisePriority()
{
    // 提升进程优先级
    // IDLE_PRIORITY_CLASS         低
    // BELOW_NORMAL_PRIORITY_CLASS 偏低
    // NORMAL_PRIORITY_CLASS       正常
    // ABOVE_NORMAL_PRIORITY_CLASS 偏高
    // HIGH_PRIORITY_CLASS         高
    // REALTIME_PRIORITY_CLASS     实时（慎用）
    HANDLE hProcess = GetCurrentProcess();
    SetPriorityClass(hProcess, HIGH_PRIORITY_CLASS);
    CloseHandle(hProcess);

    // 提升主线程优先级
    // THREAD_PRIORITY_HIGHEST 或 THREAD_PRIORITY_TIME_CRITICAL
    HANDLE hThread = GetCurrentThread();
    SetThreadPriority(hThread, THREAD_PRIORITY_HIGHEST);
    CloseHandle(hThread);
}

}

int main()
{
#if defined(CV_LOG_LEVEL_SILENT) && defined(CV_UTILS_LOGGING_HPP)
    cv::utils::logging::setLogLevel(cv::utils::logging::LOG_LEVEL_SILENT);
#endif
    raisePriority();

    FileConfig fileConfig;
    const std::vector<std::string> configCandidates = {"config.json", "../config.json"};
    std::string loadedConfigPath;
    if (!loadConfigFromCandidates(configCandidates, fileConfig, loadedConfigPath)) {
        return -1;
    }
    std::cout << "Loaded config from: " << loadedConfigPath << std::endl;

    DetectorRuntimeConfig runtimeConfig;
    fillRuntimeConfig(fileConfig, runtimeConfig);
    configureDetectorRuntime(runtimeConfig);

    std::vector<int> availableCameras = getAvailableCameras();
    if (availableCameras.empty()) {
        std::cout << "No available cameras. Please check device connections." << std::endl;
        return -1;
    }

    std::vector<int> selectedCameras = resolveSelectedCameras(fileConfig, availableCameras);
    if (selectedCameras.empty()) {
        std::cout << "No usable camera selected." << std::endl;
        return -1;
    }

    std::vector<cv::VideoCapture> captures;
    if (!openSelectedCameras(selectedCameras, captures)) {
        return -1;
    }
    for (auto& capture : captures)
    {
        // 最大缓存区设置为1，保持最新帧，避免处理过旧的帧数据。
        capture.set(cv::CAP_PROP_BUFFERSIZE, 1);
    }
    printOpenedCameras(selectedCameras);
    std::cout << "Press 'q' key to exit the program" << std::endl;

    MapperOptions options;
    options.referencePoints = fileConfig.referencePoints;
    options.vehicleId = fileConfig.vehicleId;
    options.minReferencePoints = fileConfig.minReferencePoints;

    const int requiredReferencePoints =
        options.minReferencePoints < 3 ? 3 : options.minReferencePoints;

    if (options.referencePoints.size() < static_cast<std::size_t>(requiredReferencePoints)) {
        std::cout << "Config error: at least " << requiredReferencePoints
                  << " reference points are required." << std::endl;
        return -1;
    }

    std::atomic<bool> running(true);

    std::vector<std::unique_ptr<ImageQueue>> imageQueues;
    std::vector<std::unique_ptr<PoseQueue>> poseQueues;
    std::vector<std::unique_ptr<VisualizationQueue>> visualizationQueues;
    std::vector<PoseQueue*> poseQueueViews;
    std::vector<VisualizationQueue*> visualizationQueueViews;
    std::vector<DetectorContext> contexts;
    std::vector<std::thread> detectThreads;

    imageQueues.reserve(selectedCameras.size());
    poseQueues.reserve(selectedCameras.size());
    visualizationQueues.reserve(selectedCameras.size());
    poseQueueViews.reserve(selectedCameras.size());
    visualizationQueueViews.reserve(selectedCameras.size());
    contexts.reserve(selectedCameras.size());
    detectThreads.reserve(selectedCameras.size());

    for (std::size_t i = 0; i < selectedCameras.size(); ++i) {
        imageQueues.emplace_back(std::make_unique<ImageQueue>());
        poseQueues.emplace_back(std::make_unique<PoseQueue>());
        visualizationQueues.emplace_back(std::make_unique<VisualizationQueue>());
        poseQueueViews.push_back(poseQueues.back().get());
        visualizationQueueViews.push_back(visualizationQueues.back().get());

        DetectorContext context;
        context.cameraIndex = selectedCameras[i];
        context.imageQueue = imageQueues.back().get();
        context.poseQueue = poseQueues.back().get();
        context.visualizationQueue = visualizationQueues.back().get();
        context.options = &options;
        context.running = &running;
        context.debug = fileConfig.debug;
        contexts.push_back(context);
    }

    SendConfig sendConfig;
    sendConfig.poseQueueViews = poseQueueViews;
    sendConfig.sendAddress = fileConfig.sendAddress;
    sendConfig.sendPort = fileConfig.sendPort;
    sendConfig.running = &running;
    sendConfig.debug = fileConfig.debug;

    std::thread sendT(sendThread, sendConfig);
    std::thread visualizeT(
        visualizationThread,
        visualizationQueueViews,
        selectedCameras,
        &options,
        &running
    );

    {
        for (std::size_t i = 0; i < contexts.size(); ++i) {
            detectThreads.emplace_back([&contexts, i]() {
                detectThread(&contexts[i]);
            });
        }
    }

    std::vector<cv::Mat> frames(selectedCameras.size());
    std::vector<cv::Mat> grayFrames(selectedCameras.size());

    auto getSteadyTimestamp = [] ()
    {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::steady_clock::now().time_since_epoch())
            .count();
    };

    long long prevTimestamp = getSteadyTimestamp();
    long long currTimestamp = 0;
    int frameCount = 0;

    while (running.load(std::memory_order_acquire)) {
        bool captureFailed = false;

        for (std::size_t i = 0; i < captures.size(); ++i) {
            captures[i] >> frames[i];
            if (frames[i].empty()) {
                std::cerr << "Error: Empty frame received from camera " << selectedCameras[i] << std::endl;
                captureFailed = true;
                break;
            }

            cv::cvtColor(frames[i], grayFrames[i], cv::COLOR_BGR2GRAY);
            if (!imageQueues[i]->enqueue(std::move(grayFrames[i]))) {
                // keep old behavior: ignore occasional queue overflow
            }
        }

        if (captureFailed) {
            break;
        }
    }

    running.store(false, std::memory_order_release);

    for (auto& detectT : detectThreads) {
        detectT.join();
    }
    sendT.join();
    visualizeT.join();

    for (auto& cap : captures) {
        cap.release();
    }
    cv::destroyAllWindows();

    return 0;
}
