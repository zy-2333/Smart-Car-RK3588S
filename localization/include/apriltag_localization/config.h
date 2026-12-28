#ifndef CONFIG_H
#define CONFIG_H

#include <string>
#include <vector>

#include "apriltag_localization/coordinate_mapper.h"

struct FileConfig {
    std::string sendAddress;
    int sendPort = 0;
    std::vector<int> cameraIndices;
    bool askUserForCameras = false;
    bool useAllCameras = false;
    float quadDecimate = 1.5f;
    float quadSigma = 0.0f;
    bool refineEdges = false;
    int detectorThreads = 4;
    int maxHammingDistance = 0;
    float decisionMarginThreshold = 0.0f;
    int cornerIgnoreFrames = 0;
    int predictionHistoryFrames = 5;
    double predictionMaxExtrapolationSeconds = 1.0;
    int vehicleId = -1;
    int minReferencePoints = 3;
    std::vector<ReferencePoint> referencePoints;
    bool debug = false;
};

bool loadConfigFromFile(const std::string& filePath, FileConfig& config);

bool loadConfigFromCandidates(
    const std::vector<std::string>& configCandidates,
    FileConfig& config,
    std::string& loadedConfigPath
);

#endif