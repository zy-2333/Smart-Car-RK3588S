#include "apriltag_localization/config.h"

#include <fstream>
#include <iostream>
#include <set>

#include "nlohmann/json.hpp"

bool loadConfigFromFile(const std::string& filePath, FileConfig& config)
{
    config = FileConfig();

    std::ifstream configFile(filePath);
    if (!configFile.is_open()) {
        std::cerr << "Failed to open config file: " << filePath << std::endl;
        return false;
    }

    nlohmann::json root;
    try {
        configFile >> root;
    } catch (const nlohmann::json::parse_error& e) {
        std::cerr << "Config parse error: " << e.what() << std::endl;
        return false;
    }

    if (!root.is_object()) {
        std::cerr << "Config format error: top-level JSON must be an object." << std::endl;
        return false;
    }

    try {
        const nlohmann::json* networkSection = nullptr;
        const nlohmann::json* cameraSection = nullptr;
        const nlohmann::json* localizationSection = nullptr;

        if (root.contains("network")) {
            const auto& network = root.at("network");
            if (!network.is_object()) {
                std::cerr << "Config format error: 'network' must be an object." << std::endl;
                return false;
            }
            networkSection = &network;
        }

        if (root.contains("camera")) {
            const auto& camera = root.at("camera");
            if (!camera.is_object()) {
                std::cerr << "Config format error: 'camera' must be an object." << std::endl;
                return false;
            }
            cameraSection = &camera;
        }

        if (root.contains("localization")) {
            const auto& localization = root.at("localization");
            if (!localization.is_object()) {
                std::cerr << "Config format error: 'localization' must be an object." << std::endl;
                return false;
            }
            localizationSection = &localization;
        }

        const nlohmann::json* sendConfig = nullptr;
        if (networkSection != nullptr && networkSection->contains("send")) {
            const auto& send = networkSection->at("send");
            if (!send.is_object()) {
                std::cerr << "Config format error: 'network.send' must be an object." << std::endl;
                return false;
            }
            sendConfig = &send;
        } else if (root.contains("send")) {
            const auto& send = root.at("send");
            if (!send.is_object()) {
                std::cerr << "Config format error: 'send' must be an object." << std::endl;
                return false;
            }
            sendConfig = &send;
        } else {
            std::cerr << "Config missing required field: 'network.send' (or legacy 'send')." << std::endl;
            return false;
        }

        config.sendAddress = sendConfig->at("address").get<std::string>();
        config.sendPort = sendConfig->at("port").get<int>();
        if (config.sendPort < 0 || config.sendPort > 65535) {
            std::cerr << "Config value error: network.send.port must be in [0, 65535]." << std::endl;
            return false;
        }

        const nlohmann::json* cameraIndices = nullptr;
        if (cameraSection != nullptr && cameraSection->contains("indices")) {
            cameraIndices = &cameraSection->at("indices");
        } else if (root.contains("camera_indices")) {
            cameraIndices = &root.at("camera_indices");
        }

        if (cameraIndices == nullptr) {
            config.askUserForCameras = true;
        } else {
            if (!cameraIndices->is_array()) {
                std::cerr << "Config format error: camera.indices (or legacy camera_indices) must be an array." << std::endl;
                return false;
            }

            if (cameraIndices->empty()) {
                config.askUserForCameras = true;
            } else if (cameraIndices->size() == 1
                && (*cameraIndices)[0].is_number_integer()
                && (*cameraIndices)[0].get<int>() == -1) {
                config.useAllCameras = true;
            } else {
                std::set<int> uniqueCameraIndices;
                for (const auto& cameraValue : *cameraIndices) {
                    if (!cameraValue.is_number_integer()) {
                        std::cerr << "Config format error: camera indices items must be integers." << std::endl;
                        return false;
                    }

                    int cameraIndex = cameraValue.get<int>();
                    if (cameraIndex < 0) {
                        std::cerr << "Config value error: negative camera index is not allowed (except [-1])." << std::endl;
                        return false;
                    }

                    if (uniqueCameraIndices.insert(cameraIndex).second) {
                        config.cameraIndices.push_back(cameraIndex);
                    }
                }
            }
        }

        const auto& detection = root.at("detection");
        if (!detection.is_object()) {
            std::cerr << "Config format error: 'detection' must be an object." << std::endl;
            return false;
        }

        config.quadDecimate = detection.at("quad_decimate").get<float>();
        if (detection.contains("quad_sigma")) {
            config.quadSigma = detection.at("quad_sigma").get<float>();
        }
        if (detection.contains("refine_edges")) {
            config.refineEdges = detection.at("refine_edges").get<bool>();
        }
        config.detectorThreads = detection.at("nthreads").get<int>();
        config.maxHammingDistance = detection.at("max_hamming_distance").get<int>();
        if (detection.contains("decision_margin_threshold")) {
            config.decisionMarginThreshold = detection.at("decision_margin_threshold").get<float>();
        }

        if (config.quadDecimate <= 0.0f) {
            std::cerr << "Config value error: detection.quad_decimate must be > 0." << std::endl;
            return false;
        }
        if (config.quadSigma < 0.0f) {
            std::cerr << "Config value error: detection.quad_sigma must be >= 0." << std::endl;
            return false;
        }
        if (config.detectorThreads <= 0) {
            std::cerr << "Config value error: detection.nthreads must be > 0." << std::endl;
            return false;
        }
        if (config.maxHammingDistance < 0) {
            std::cerr << "Config value error: detection.max_hamming_distance must be >= 0." << std::endl;
            return false;
        }
        if (config.decisionMarginThreshold < 0.0f) {
            std::cerr << "Config value error: detection.decision_margin_threshold must be >= 0." << std::endl;
            return false;
        }

        const nlohmann::json* ignoreCornerFramesConfig = nullptr;
        if (localizationSection != nullptr && localizationSection->contains("ignore_corner_frames")) {
            ignoreCornerFramesConfig = &localizationSection->at("ignore_corner_frames");
        } else if (detection.contains("ignore_corner_frames")) {
            ignoreCornerFramesConfig = &detection.at("ignore_corner_frames");
        }
        if (ignoreCornerFramesConfig != nullptr) {
            config.cornerIgnoreFrames = ignoreCornerFramesConfig->get<int>();
        }

        const nlohmann::json* predictionHistoryFramesConfig = nullptr;
        if (localizationSection != nullptr && localizationSection->contains("prediction_history_frames")) {
            predictionHistoryFramesConfig = &localizationSection->at("prediction_history_frames");
        } else if (detection.contains("prediction_history_frames")) {
            predictionHistoryFramesConfig = &detection.at("prediction_history_frames");
        }
        if (predictionHistoryFramesConfig != nullptr) {
            config.predictionHistoryFrames = predictionHistoryFramesConfig->get<int>();
        }

        const nlohmann::json* predictionMaxExtrapolationSecondsConfig = nullptr;
        if (localizationSection != nullptr
            && localizationSection->contains("prediction_max_extrapolation_seconds")) {
            predictionMaxExtrapolationSecondsConfig =
                &localizationSection->at("prediction_max_extrapolation_seconds");
        } else if (detection.contains("prediction_max_extrapolation_seconds")) {
            predictionMaxExtrapolationSecondsConfig =
                &detection.at("prediction_max_extrapolation_seconds");
        }
        if (predictionMaxExtrapolationSecondsConfig != nullptr) {
            config.predictionMaxExtrapolationSeconds =
                predictionMaxExtrapolationSecondsConfig->get<double>();
        }

        if (config.cornerIgnoreFrames < 0) {
            std::cerr << "Config value error: localization.ignore_corner_frames must be >= 0." << std::endl;
            return false;
        }
        if (config.predictionHistoryFrames < 2) {
            std::cerr << "Config value error: localization.prediction_history_frames must be >= 2." << std::endl;
            return false;
        }
        if (config.predictionMaxExtrapolationSeconds <= 0.0) {
            std::cerr << "Config value error: localization.prediction_max_extrapolation_seconds must be > 0." << std::endl;
            return false;
        }

        const nlohmann::json* vehicleIdConfig = nullptr;
        if (localizationSection != nullptr && localizationSection->contains("vehicle_id")) {
            vehicleIdConfig = &localizationSection->at("vehicle_id");
        } else if (root.contains("vehicle_id")) {
            vehicleIdConfig = &root.at("vehicle_id");
        } else {
            std::cerr << "Config missing required field: 'localization.vehicle_id' (or legacy 'vehicle_id')." << std::endl;
            return false;
        }

        config.vehicleId = vehicleIdConfig->get<int>();
        if (config.vehicleId < 0) {
            std::cerr << "Config value error: localization.vehicle_id must be a non-negative integer." << std::endl;
            return false;
        }

        const nlohmann::json* minReferencePoints = nullptr;
        if (localizationSection != nullptr && localizationSection->contains("min_reference_points")) {
            minReferencePoints = &localizationSection->at("min_reference_points");
        } else if (root.contains("min_reference_points")) {
            minReferencePoints = &root.at("min_reference_points");
        }
        if (minReferencePoints != nullptr) {
            if (!minReferencePoints->is_number_integer()) {
                std::cerr << "Config type error: min_reference_points must be an integer." << std::endl;
                return false;
            }
            config.minReferencePoints = minReferencePoints->get<int>();
        }
        if (config.minReferencePoints < 3) {
            std::cerr << "Config value error: min_reference_points must be >= 3." << std::endl;
            return false;
        }

        const nlohmann::json* referencePointsConfig = nullptr;
        if (localizationSection != nullptr && localizationSection->contains("reference_points")) {
            referencePointsConfig = &localizationSection->at("reference_points");
        } else if (root.contains("reference_points")) {
            referencePointsConfig = &root.at("reference_points");
        } else {
            std::cerr << "Config missing required field: 'localization.reference_points' (or legacy 'reference_points')." << std::endl;
            return false;
        }

        const auto& referencePoints = *referencePointsConfig;
        if (!referencePoints.is_array() || referencePoints.empty()) {
            std::cerr << "Config value error: localization.reference_points must be a non-empty array." << std::endl;
            return false;
        }

        for (const auto& pointValue : referencePoints) {
            if (!pointValue.is_array() || pointValue.size() != 3) {
                std::cerr << "Config format error: each item in reference_points must be [id, x, y]." << std::endl;
                return false;
            }

            if (!pointValue[0].is_number_integer() || !pointValue[1].is_number() || !pointValue[2].is_number()) {
                std::cerr << "Config type error: reference_points items must be [int, number, number]." << std::endl;
                return false;
            }

            ReferencePoint referencePoint;
            referencePoint.id = pointValue[0].get<int>();
            referencePoint.realCoord.x = pointValue[1].get<float>();
            referencePoint.realCoord.y = pointValue[2].get<float>();
            config.referencePoints.push_back(referencePoint);
        }

        if (static_cast<int>(config.referencePoints.size()) < config.minReferencePoints) {
            std::cerr << "Config value error: at least " << config.minReferencePoints
                      << " reference points are required." << std::endl;
            return false;
        }

        const auto& debug = root.value("debug", nlohmann::json::object());
        config.debug = debug.value("enabled", false);
    } catch (const nlohmann::json::out_of_range& e) {
        std::cerr << "Config missing required field: " << e.what() << std::endl;
        return false;
    } catch (const nlohmann::json::type_error& e) {
        std::cerr << "Config type error: " << e.what() << std::endl;
        return false;
    } catch (const std::exception& e) {
        std::cerr << "Config value error: " << e.what() << std::endl;
        return false;
    }

    return true;
}

bool loadConfigFromCandidates(
    const std::vector<std::string>& configCandidates,
    FileConfig& config,
    std::string& loadedConfigPath
)
{
    for (const std::string& configPath : configCandidates) {
        std::ifstream testFile(configPath);
        if (!testFile.good()) {
            continue;
        }
        testFile.close();

        if (!loadConfigFromFile(configPath, config)) {
            return false;
        }

        loadedConfigPath = configPath;
        return true;
    }

    std::cerr << "Config file not found. Expected config.json in current directory or parent directory." << std::endl;
    return false;
}
