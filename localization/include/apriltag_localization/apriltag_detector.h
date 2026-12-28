/**
 * @file apriltag_detector.h
 * @brief apriltag检测器，负责检测图像中的 AprilTag 并过滤掉不符合条件的检测结果
 * @author zzj
 */

#ifndef APRILTAG_DETECTOR_H
#define APRILTAG_DETECTOR_H

#include <vector>
#include <string>
#include <cstring>  

extern "C" {
#include "apriltag.h"
#include "tag36h11.h"
#include "tag25h9.h"
#include "tag16h5.h"
// #include "tagCircle21h7.h"
// #include "tagCircle49h12.h"
#include "common/image_u8.h"
}

class AprilTagDetector {
public:
    static const bool USE_TAG36H11;    
    static const bool USE_TAG25H9;     
    static const bool USE_TAG16H5;    
    static const bool USE_TAG_CIRCLE21H7;  
    static const bool USE_TAG_CIRCLE49H12; 

    AprilTagDetector();
    ~AprilTagDetector();

    /**
     * @brief 设置最大汉明距离，超过该距离的检测结果将被过滤掉
     * @param maxHammingDistance 最大汉明距离，必须为非负整数
     */
    void setMaxHammingDistance(int maxHammingDistance);

    /**
     * @brief 设置最小 decision_margin，低于该值的检测结果将被过滤掉
     * @param minDecisionMargin 最小阈值，必须为非负数
     */
    void setMinDecisionMargin(float minDecisionMargin);
    
    void addAllowedId(int id);

    bool isAllowedId(int id) const;

    /**
     * @brief 设置参数
     * @param quad_decimate 图像缩放因子，apriltag_detector_t::quad_decimate
     * @param quad_sigma 高斯滤波器标准差，apriltag_detector_t::quad_sigma
     * @param nthreads 检测线程数，apriltag_detector_t::nthreads
     * @param debug debug模式，apriltag_detector_t::debug
     * @param refine_edges 边缘优化标志，apriltag_detector_t::refine_edges
     */
    void setParams(float quad_decimate, 
                   float quad_sigma, 
                   int nthreads, 
                   bool debug, 
                   bool refine_edges);

    /**
     * @brief 检测并过滤AprilTag
     * @param im 输入图像
     * @return 滤后的检测结果
     */
    std::vector<apriltag_detection_t> detectFiltered(image_u8_t *im);

private:
    apriltag_detector_t *detector;
    std::vector<int> allowedIds;
    int maxHammingDistance;
    float minDecisionMargin;
    
    void initTagFamilies();
};

#endif 