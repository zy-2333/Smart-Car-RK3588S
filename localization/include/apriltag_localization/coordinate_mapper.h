/**
 * @brief 坐标转换器，负责将检测到的 AprilTag 坐标转换为车辆在实际环境中的坐标
 */

#ifndef COORDINATE_MAPPER_H
#define COORDINATE_MAPPER_H

#include <vector>
#include <opencv2/opencv.hpp>
#include "apriltag.h"

struct VehiclePose {
    double x;          
    double y;          
    double angle;     
    bool valid;       
    
    VehiclePose() : x(0), y(0), angle(0), valid(false) {}
};

struct ReferencePoint {
    int id;
    cv::Point2f realCoord;
};

struct MapperOptions {
    std::vector<ReferencePoint> referencePoints;
    int vehicleId = -1;
    int minReferencePoints = 3; // 最少需要多少个参考点才能计算坐标，3点时使用仿射变换
};

class CoordinateMapper {
public:
    /**
     * @brief 计算车辆在真实环境中的位姿
     * @param detections 检测到的 AprilTag 列表
     * @param options 配置选项
     * @return 车辆在真实环境中的坐标
     */
    static VehiclePose computeVehiclePose(
        const std::vector<apriltag_detection_t>& detections,
        const MapperOptions& options,
        bool useCache = false
    );
    
private:
    /**
     * @brief 使用单应矩阵将 AprilTag 坐标转换为真实环境坐标
     * @param H 单应矩阵
     * @param x AprilTag 在图像中的坐标 x
     * @param y AprilTag 在图像中的坐标 y
     * @return 真实环境坐标
     */
    static cv::Point2f transformByHomography(const matd_t* H, float x, float y);
};

#endif // COORDINATE_MAPPER_H