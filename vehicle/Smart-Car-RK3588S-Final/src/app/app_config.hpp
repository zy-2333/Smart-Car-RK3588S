#pragma once

#include <string>
#include <vector>

#include "nlohmann/json.hpp"

/**
 * @brief 从文件加载 JSON 配置。
 * @param path 配置文件路径
 * @param config 输出配置对象
 * @param errMsg 输出错误信息（可选）
 * @return true 加载成功
 * @return false 文件不可读或 JSON 非法
 */
bool loadConfigFromFile(const std::string& path, nlohmann::json& config, std::string* errMsg = nullptr);

/**
 * @brief 向上逐级查找配置文件。
 *
 * 从当前工作目录开始，逐级向父目录查找指定文件。
 * 适用于项目结构中配置文件位于项目根目录，但工作目录可能在子目录的情况。
 *
 * @param filename 配置文件名（如 "config.json"）
 * @param maxLevels 最大向上查找层数（0=仅当前目录）
 * @return 找到的文件完整路径，未找到返回空字符串
 */
std::string findConfigFile(const std::string& filename, int maxLevels = 3);

/**
 * @brief 解析 core_ids 配置列表。
 *
 * 返回空列表表示使用自动核心分配策略。
 */
std::vector<int> parseCoreIdsList(const nlohmann::json& coreIds);
