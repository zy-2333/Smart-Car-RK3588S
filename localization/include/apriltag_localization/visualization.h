#ifndef VISUALIZATION_H
#define VISUALIZATION_H

#include <vector>

#include <opencv2/core.hpp>

#include "apriltag_localization/coordinate_mapper.h"
#include "apriltag.h"

cv::Mat renderCombinedView(
    const cv::Mat& originalImage,
    const std::vector<apriltag_detection_t>& detections,
    const VehiclePose& measuredPose,
    const VehiclePose& fusedPose,
    bool usedPrediction,
    double detectionFps,
    double fusedFps,
    const MapperOptions& options
);

#endif
