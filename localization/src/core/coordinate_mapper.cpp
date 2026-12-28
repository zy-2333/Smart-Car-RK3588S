#include "apriltag_localization/coordinate_mapper.h"
#include <iostream>
#include <cmath>
#include <unordered_map>

thread_local cv::Mat cacheTransform;

VehiclePose CoordinateMapper::computeVehiclePose(
    const std::vector<apriltag_detection_t>& detections,
    const MapperOptions& options,
    bool useCache
) {
    if (options.vehicleId < 0 || options.referencePoints.empty()) {
        return VehiclePose();
    }

    std::unordered_map<int, cv::Point2f> referencePointMap;
    referencePointMap.reserve(options.referencePoints.size());
    for (const auto& point : options.referencePoints) {
        referencePointMap[point.id] = point.realCoord;
    }

    const apriltag_detection_t* vehicle = nullptr;
    std::vector<cv::Point2f> srcPoints;
    std::vector<cv::Point2f> dstPoints;
    srcPoints.reserve(options.referencePoints.size());
    dstPoints.reserve(options.referencePoints.size());

    for (const auto& detection : detections) {
        if (detection.id == options.vehicleId) {
            vehicle = &detection;
            continue;
        }

        auto iter = referencePointMap.find(detection.id);
        if (iter == referencePointMap.end()) {
            continue;
        }

        srcPoints.emplace_back(
            static_cast<float>(detection.c[0]),
            static_cast<float>(detection.c[1])
        );
        dstPoints.emplace_back(iter->second);
    }

    const int requiredReferencePoints = (std::max)(3, options.minReferencePoints);
    if (!vehicle || static_cast<int>(srcPoints.size()) < requiredReferencePoints) {
        return VehiclePose();
    }
    
    std::vector<cv::Point2f> vehiclePointsIn, vehiclePointsOut;
    for (int i = 0; i < 4; i++) {
        vehiclePointsIn.emplace_back(static_cast<float>(vehicle->p[i][0]), static_cast<float>(vehicle->p[i][1]));
    }
    vehiclePointsIn.emplace_back((vehiclePointsIn[0] + vehiclePointsIn[1] + vehiclePointsIn[2] + vehiclePointsIn[3]) * 0.25f);

    if (srcPoints.size() == 3) {
        cv::Mat affine = cv::getAffineTransform(srcPoints, dstPoints);
        if (affine.empty() || !cv::checkRange(affine)) {
            std::cerr << "Could not compute affine matrix" << std::endl;
            return VehiclePose();
        }

        cv::transform(vehiclePointsIn, vehiclePointsOut, affine);
    } else {
        cv::Mat homography;
        if (useCache && !cacheTransform.empty())
        {
            homography = cacheTransform;
        }
        else
        {
            homography = cv::findHomography(srcPoints, dstPoints, cv::RANSAC);
            cacheTransform = homography;
        }
        if (homography.empty()) {
            std::cerr << "Could not compute homography matrix" << std::endl;
            return VehiclePose();
        }

        cv::perspectiveTransform(vehiclePointsIn, vehiclePointsOut, homography);
    }

    if (vehiclePointsOut.size() != 5) {
        return VehiclePose();
    }

    VehiclePose result;
    result.x = vehiclePointsOut[4].x;
    result.y = vehiclePointsOut[4].y;

    float xMin = (std::min)((std::min)(vehiclePointsOut[0].x, vehiclePointsOut[1].x), (std::min)(vehiclePointsOut[2].x, vehiclePointsOut[3].x));
    float xMax = (std::max)((std::max)(vehiclePointsOut[0].x, vehiclePointsOut[1].x), (std::max)(vehiclePointsOut[2].x, vehiclePointsOut[3].x));
    float yMin = (std::min)((std::min)(vehiclePointsOut[0].y, vehiclePointsOut[1].y), (std::min)(vehiclePointsOut[2].y, vehiclePointsOut[3].y));
    float yMax = (std::max)((std::max)(vehiclePointsOut[0].y, vehiclePointsOut[1].y), (std::max)(vehiclePointsOut[2].y, vehiclePointsOut[3].y));
    float deltaX = xMax - xMin;
    float deltaY = yMax - yMin;
    if (deltaX <= 1e-6f || deltaY <= 1e-6f) {
        return VehiclePose();
    }
    float targetSpan = (std::max)(deltaX, deltaY);
    float scaleX = targetSpan / deltaX;
    float scaleY = targetSpan / deltaY;
    float centerX = (xMin + xMax) / 2.0f;
    float centerY = (yMin + yMax) / 2.0f;
    for (int i = 0; i < 4; i++) {
        vehiclePointsOut[i].x = centerX + (vehiclePointsOut[i].x - centerX) * scaleX;
        vehiclePointsOut[i].y = centerY + (vehiclePointsOut[i].y - centerY) * scaleY;
    }
    
    cv::Point2f transformedFrontVector = vehiclePointsOut[2] + vehiclePointsOut[3] - vehiclePointsOut[0] - vehiclePointsOut[1];
    result.angle = atan2(transformedFrontVector.y, transformedFrontVector.x);
    
    result.valid = true;
    return result;
}

cv::Point2f CoordinateMapper::transformByHomography(const matd_t* H, float x, float y) {
    // Homography matrix H is 3x3:
    // [H00 H01 H02]
    // [H10 H11 H12]
    // [H20 H21 H22]
    // Apply: x' = (H00*x + H01*y + H02) / (H20*x + H21*y + H22)
    //        y' = (H10*x + H11*y + H12) / (H20*x + H21*y + H22)
    
    double w = H->data[2*3 + 0]*x + H->data[2*3 + 1]*y + H->data[2*3 + 2];
    if (w == 0) w = 1e-10; // Avoid division by zero
    
    double x_prime = (H->data[0*3 + 0]*x + H->data[0*3 + 1]*y + H->data[0*3 + 2]) / w;
    double y_prime = (H->data[1*3 + 0]*x + H->data[1*3 + 1]*y + H->data[1*3 + 2]) / w;
    
    return cv::Point2f(static_cast<float>(x_prime), static_cast<float>(y_prime));
}