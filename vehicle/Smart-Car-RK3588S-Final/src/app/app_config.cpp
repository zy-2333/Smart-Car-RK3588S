#include "app_config.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>

bool loadConfigFromFile(const std::string& path, nlohmann::json& config, std::string* errMsg)
{
    // 先保证文件可读，避免后续 JSON 解析报出不直观的错误。
    std::ifstream configFile(path);
    if (!configFile.is_open()) {
        if (errMsg != nullptr) {
            *errMsg = "无法打开配置文件: " + path;
        }
        return false;
    }

    // 使用 non-throw 方式解析，统一通过返回值和 errMsg 向上层报告错误。
    config = nlohmann::json::parse(configFile, nullptr, false);
    if (config.is_discarded()) {
        if (errMsg != nullptr) {
            *errMsg = "配置文件 JSON 解析失败: " + path;
        }
        return false;
    }

    if (!config.is_object()) {
        if (errMsg != nullptr) {
            *errMsg = "配置文件格式无效，顶层必须是对象: " + path;
        }
        return false;
    }

    return true;
}

std::string findConfigFile(const std::string& filename, int maxLevels)
{
    namespace fs = std::filesystem;

    // 从当前工作目录开始向上查找
    fs::path current = fs::current_path();

    for (int level = 0; level <= maxLevels; ++level) {
        fs::path candidate = current / filename;

        // 找到文件，返回完整路径
        if (fs::is_regular_file(candidate)) {
            return candidate.string();
        }

        // 已到达根目录，无法继续向上
        if (current == current.parent_path()) {
            break;
        }

        current = current.parent_path();
    }

    // 未找到
    return {};
}

std::vector<int> parseCoreIdsList(const nlohmann::json& coreIds)
{
    // 返回空列表表示使用 RKNN 自动分配核心。
    std::vector<int> coreList;

    if (!coreIds.is_array()) {
        std::cerr << "[WARN] core_ids should be an integer array, fallback to auto." << std::endl;
        return coreList;
    }

    for (const auto& core : coreIds)
    {
        if (!core.is_number_integer()) {
            std::cerr << "[WARN] core_ids contains non-integer, ignored." << std::endl;
            continue;
        }

        // 当前仅支持 3 个 NPU 核心编号：0/1/2。
        const int coreId = core.get<int>();
        if (coreId < 0 || coreId > 2) {
            std::cerr << "[WARN] core_ids only supports 0/1/2, ignored: " << coreId << std::endl;
            continue;
        }

        coreList.push_back(coreId);
    }

    return coreList;
}
