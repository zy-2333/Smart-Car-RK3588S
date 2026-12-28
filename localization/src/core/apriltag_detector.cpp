#include "apriltag_localization/apriltag_detector.h"
#include <iostream>

const bool AprilTagDetector::USE_TAG36H11 = false;    
const bool AprilTagDetector::USE_TAG25H9 = false;     
const bool AprilTagDetector::USE_TAG16H5 = true;    
const bool AprilTagDetector::USE_TAG_CIRCLE21H7 = false;  
const bool AprilTagDetector::USE_TAG_CIRCLE49H12 = false; 

AprilTagDetector::AprilTagDetector() : detector(nullptr), maxHammingDistance(0), minDecisionMargin(0.0f) {
    
    detector = apriltag_detector_create();
    if (!detector) {
        throw std::runtime_error("Failed to create AprilTag detector!");
    }

    initTagFamilies();

    // addAllowedId(CORNER_TOP_LEFT_ID);
    // addAllowedId(CORNER_TOP_RIGHT_ID);
    // addAllowedId(CORNER_BOTTOM_LEFT_ID);
    // addAllowedId(CORNER_BOTTOM_RIGHT_ID);
    // addAllowedId(VEHICLE_ID);
}

AprilTagDetector::~AprilTagDetector() {
    if (detector) {
        apriltag_detector_destroy(detector);
    }
}

void AprilTagDetector::setMaxHammingDistance(int maxHammingDistance) {
    if (maxHammingDistance < 0) {
        maxHammingDistance = 0;
    }
    this->maxHammingDistance = maxHammingDistance;
}

void AprilTagDetector::setMinDecisionMargin(float minDecisionMargin) {
    if (minDecisionMargin < 0.0f) {
        minDecisionMargin = 0.0f;
    }
    this->minDecisionMargin = minDecisionMargin;
}

void AprilTagDetector::initTagFamilies() {
    
    if (USE_TAG36H11) {
        apriltag_family_t *tf = tag36h11_create();
        apriltag_detector_add_family(detector, tf);
        std::cout << "Added tag36h11 family" << std::endl;
    }
    
    if (USE_TAG25H9) {
        apriltag_family_t *tf = tag25h9_create();
        apriltag_detector_add_family(detector, tf);
        std::cout << "Added tag25h9 family" << std::endl;
    }
    
    if (USE_TAG16H5) {
        apriltag_family_t *tf = tag16h5_create();
        apriltag_detector_add_family(detector, tf);
        std::cout << "Added tag16h5 family" << std::endl;
    }
    
    if (USE_TAG_CIRCLE21H7) {
        // apriltag_family_t *tf = tagCircle21h7_create();
        // apriltag_detector_add_family(detector, tf);
        std::cout << "Warning: tagCircle21h7 is disabled because it is missing from apriltag source." << std::endl;
    }
    
    if (USE_TAG_CIRCLE49H12) {
        // apriltag_family_t *tf = tagCircle49h12_create();
        // apriltag_detector_add_family(detector, tf);
        std::cout << "Warning: tagCircle49h12 is disabled because it is missing from apriltag source." << std::endl;
    }
}

void AprilTagDetector::addAllowedId(int id) {
    
    for (int existingId : allowedIds) {
        if (existingId == id) {
            return; 
        }
    }

    allowedIds.push_back(id);
}

bool AprilTagDetector::isAllowedId(int id) const {
    
    for (int allowedId : allowedIds) {
        if (allowedId == id) {
            return true;
        }
    }

    return false;
}

void AprilTagDetector::setParams(float quad_decimate, 
                                 float quad_sigma, 
                                 int nthreads, 
                                 bool debug, 
                                 bool refine_edges) {
    if (!detector) {
        return;
    }

    detector->quad_decimate = quad_decimate;
    detector->quad_sigma = quad_sigma;
    detector->nthreads = nthreads;
    detector->debug = debug;
    detector->refine_edges = refine_edges;
}

std::vector<apriltag_detection_t> AprilTagDetector::detectFiltered(image_u8_t *im) {

    if (!detector || !im) {
        return std::vector<apriltag_detection_t>();
    }

    zarray_t *detections = apriltag_detector_detect(detector, im);
    if (!detections) {
        return std::vector<apriltag_detection_t>();
    }

    std::vector<apriltag_detection_t> filtered_detections;

    for (int i = 0; i < zarray_size(detections); i++) {
        apriltag_detection_t *det;
        zarray_get(detections, i, &det);

        if (!isAllowedId(det->id)) {
            // if (det->hamming == 0) std::cout << "Detected tag with ID " << det->id << " is not an allowed ID. Skipping..." << std::endl;
            continue;
        }

        if (det->hamming > maxHammingDistance) {
            // std::cout << "Detected tag with ID " << det->id << " has hamming distance " << det->hamming 
            //           << ", which exceeds the maximum allowed value of " << maxHammingDistance << ". Skipping..." << std::endl;
            continue;
        }

        if (det->decision_margin < minDecisionMargin) {
            continue;
        }
        // std::cout << "Detected tag with ID " << det->id << std::endl;

        filtered_detections.push_back(*det);
    }

    apriltag_detections_destroy(detections);

    return filtered_detections;
}