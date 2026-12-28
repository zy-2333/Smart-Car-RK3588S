#pragma once

#include "nlohmann/json.hpp"

struct AppContext;

// 任务直接初始化函数声明。
// 各任务在 config.json 的 tasks.<name> 下配置，enable=false 或未配置时函数内部自行跳过。
// 由 task_runtime.cpp 的 initTasks() 逐个手动调用（省略原注册表间接层）。
void initTask_ppyoloe_detect    (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_unet_seg          (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_read_frame        (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_show_frame        (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_decision          (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_udp_receiver      (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_sign_recognition  (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_web_monitor       (AppContext& ctx, const nlohmann::json& taskConfig);
void initTask_camera_setup      (AppContext& ctx, const nlohmann::json& taskConfig);
