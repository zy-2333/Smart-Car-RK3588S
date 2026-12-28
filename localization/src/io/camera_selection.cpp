#include "apriltag_localization/camera_selection.h"

#include <iostream>
#include <set>
#include <sstream>
#include <string>

#include <opencv2/opencv.hpp>

namespace {

bool checkCamera(int index)
{
    cv::VideoCapture cap(index);
    bool isOpened = cap.isOpened();
    cap.release();
    return isOpened;
}

std::string trim(const std::string& text)
{
    const char* whitespace = " \t\r\n";
    std::size_t start = text.find_first_not_of(whitespace);
    if (start == std::string::npos) {
        return "";
    }
    std::size_t end = text.find_last_not_of(whitespace);
    return text.substr(start, end - start + 1);
}

}

std::vector<int> getAvailableCameras(int maxIndex)
{
    std::vector<int> cameras;

    std::cout << "Finding available cameras..." << std::endl;
    for (int i = 0; i < maxIndex; ++i) {
        if (checkCamera(i)) {
            cameras.push_back(i);
            std::cout << "Camera " << i << ": Available" << std::endl;
        } else {
            std::cout << "Camera " << i << ": Not Available" << std::endl;
        }
    }

    if (cameras.empty()) {
        std::cout << "No available cameras found!" << std::endl;
    }

    return cameras;
}

std::vector<int> selectCamerasFromConfig(
    const std::vector<int>& availableCameras,
    const std::vector<int>& configCameraIndices
)
{
    std::set<int> availableSet(availableCameras.begin(), availableCameras.end());
    std::vector<int> selected;
    for (int cameraIndex : configCameraIndices) {
        if (availableSet.count(cameraIndex) > 0) {
            selected.push_back(cameraIndex);
        } else {
            std::cout << "Camera " << cameraIndex << " is configured but not available. Ignored."
                      << std::endl;
        }
    }

    return selected;
}

std::vector<int> selectCamerasInteractively(const std::vector<int>& availableCameras)
{
    std::cout << "Please input camera indices separated by spaces (-1 means use all available cameras):"
              << std::endl;
    std::cout << "Available cameras: ";
    for (std::size_t i = 0; i < availableCameras.size(); ++i) {
        std::cout << availableCameras[i];
        if (i + 1 < availableCameras.size()) {
            std::cout << " ";
        }
    }
    std::cout << std::endl;

    std::string inputLine;
    if (!std::getline(std::cin, inputLine)) {
        return {};
    }
    inputLine = trim(inputLine);

    if (inputLine == "-1") {
        return availableCameras;
    }

    if (inputLine.empty()) {
        return {};
    }

    std::istringstream inputStream(inputLine);
    std::set<int> availableSet(availableCameras.begin(), availableCameras.end());
    std::set<int> uniqueSelected;
    std::vector<int> selected;
    int cameraIndex = -1;

    while (inputStream >> cameraIndex) {
        if (cameraIndex < 0) {
            std::cout << "Ignore invalid input camera index: " << cameraIndex << std::endl;
            continue;
        }

        if (availableSet.count(cameraIndex) == 0) {
            std::cout << "Camera " << cameraIndex << " is not available and will be ignored."
                      << std::endl;
            continue;
        }

        if (uniqueSelected.insert(cameraIndex).second) {
            selected.push_back(cameraIndex);
        }
    }

    return selected;
}
