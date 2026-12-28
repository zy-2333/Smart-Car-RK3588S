#include <iostream>
#include <filesystem>
#include <fstream>
#include <regex>
#include <string>
#include <ctime>
#include <algorithm>
#include <cctype>
#include <limits>
#include "nlohmann/json.hpp"

namespace fs = std::filesystem;
using json = nlohmann::json;

// ---------- 时间戳解析 ----------
bool parse_filename_time(const std::string& filename, std::time_t& out_time) {
    std::regex pattern(R"(match_record_(\d{8})_(\d{6})\.json)");
    std::smatch match;
    if (!std::regex_match(filename, match, pattern))
        return false;

    std::string date_str = match[1].str();
    std::string time_str = match[2].str();

    int year   = std::stoi(date_str.substr(0, 4));
    int month  = std::stoi(date_str.substr(4, 2));
    int day    = std::stoi(date_str.substr(6, 2));
    int hour   = std::stoi(time_str.substr(0, 2));
    int minute = std::stoi(time_str.substr(2, 2));
    int second = std::stoi(time_str.substr(4, 2));

    std::tm tm = {};
    tm.tm_year = year - 1900;
    tm.tm_mon  = month - 1;
    tm.tm_mday = day;
    tm.tm_hour = hour;
    tm.tm_min  = minute;
    tm.tm_sec  = second;
    tm.tm_isdst = -1;

    std::time_t t = std::mktime(&tm);
    if (t == -1) return false;
    out_time = t;
    return true;
}

// ---------- 字符串辅助（大小写不敏感包含） ----------
bool contains_ignore_case(const std::string& haystack, const std::string& needle) {
    auto it = std::search(
        haystack.begin(), haystack.end(),
        needle.begin(), needle.end(),
        [](char ch1, char ch2) {
            return std::toupper(static_cast<unsigned char>(ch1)) ==
                   std::toupper(static_cast<unsigned char>(ch2));
        }
    );
    return it != haystack.end();
}

// ---------- 核心分析 ----------
double analyze_record(const std::string& json_path) {
    std::ifstream file(json_path);
    if (!file.is_open())
        throw std::runtime_error("无法打开文件: " + json_path);

    json data;
    file >> data;

    if (!data.contains("events") || !data["events"].is_array())
        throw std::runtime_error("JSON 格式错误: 缺少 events 数组");

    int coins = 0;
    int obstacles = 0;
    double base_time_s = 0.0;
    int max_lap = -1;

    for (const auto& event : data["events"]) {
        std::string type = event.value("type", "");
        std::string message = event.value("message", "");
        std::string data_name;
        if (event.contains("data") && event["data"].contains("name")) {
            data_name = event["data"]["name"].get<std::string>();
        }

        if (type == "COLLISION") {
            // --- 金币：message 包含“金币” 或 data.name 包含“coin” ---
            bool is_coin = contains_ignore_case(data_name, "coin");
            if (is_coin) {
                ++coins;
            }

            // --- 有效撞击：message 包含“撞击障碍” 且 data.name 包含 car 或 model ---
            bool is_obstacle = contains_ignore_case(data_name, "car") ||
                                contains_ignore_case(data_name, "model");
            if (is_obstacle) {
                ++obstacles;
            }
        }
        else if (type == "LAP_TIME") {
            // 获取圈数
            int lap = 0;
            if (event.contains("data") && event["data"].contains("lap")) {
                lap = event["data"]["lap"].get<int>();
            } else {
                std::regex lap_re(R"(第\s*(\d+)\s*圈)");
                std::smatch m;
                if (std::regex_search(message, m, lap_re))
                    lap = std::stoi(m[1].str());
            }

            if (lap > max_lap) {
                max_lap = lap;
                // 优先用 precise total_time_s
                if (event.contains("data") && event["data"].contains("total_time_s")) {
                    base_time_s = event["data"]["total_time_s"].get<double>();
                } else {
                    std::regex total_re(R"(总计\s*(\d+):(\d+\.\d+))");
                    std::smatch m;
                    if (std::regex_search(message, m, total_re)) {
                        int minutes = std::stoi(m[1].str());
                        double seconds = std::stod(m[2].str());
                        base_time_s = minutes * 60.0 + seconds;
                    }
                }
            }
        }
    }

    if (max_lap == -1)
        throw std::runtime_error("未找到任何 LAP_TIME 事件");

    double final_time = base_time_s + obstacles * 20.0 - coins * 3.0;

    // 输出详细结果
    std::cout << "========== 分析结果 ==========\n";
    std::cout << "文件: " << json_path << '\n';
    std::cout << "金币数量: " << coins << '\n';
    std::cout << "有效撞击次数: " << obstacles << '\n';
    std::cout << "基础总时间 (最后一圈): " << base_time_s << " 秒\n";
    std::cout << "最终成绩: " << final_time << " 秒\n";
    std::cout << "==============================\n";

    return final_time;
}

double main_analyze(const std::string& dir_path) {
    fs::path dir(dir_path);
    if (!fs::exists(dir) || !fs::is_directory(dir)) {
        throw std::runtime_error("提供的路径不存在或不是文件夹: " + dir_path);
    }

    std::time_t now = std::time(nullptr);
    std::string best_file;
    std::time_t best_time = 0;
    bool found = false;

    for (const auto& entry : fs::directory_iterator(dir)) {
        if (!entry.is_regular_file()) continue;

        std::string filename = entry.path().filename().string();
        std::time_t file_time;
        if (!parse_filename_time(filename, file_time)) continue;

        if (file_time <= now && file_time > best_time) {
            best_time = file_time;
            best_file = entry.path().string();
            found = true;
        }
    }

    if (!found) {
        throw std::runtime_error("未找到任何匹配的日志文件 (match_record_YYYYMMDD_HHMMSS.json)");
    }

    return analyze_record(best_file);
}