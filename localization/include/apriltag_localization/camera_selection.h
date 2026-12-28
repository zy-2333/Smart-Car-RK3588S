#ifndef CAMERA_SELECTION_H
#define CAMERA_SELECTION_H

#include <vector>

std::vector<int> getAvailableCameras(int maxIndex = 10);

std::vector<int> selectCamerasFromConfig(
    const std::vector<int>& availableCameras,
    const std::vector<int>& configCameraIndices
);

std::vector<int> selectCamerasInteractively(const std::vector<int>& availableCameras);

#endif
