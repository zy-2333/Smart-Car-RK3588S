/**
 * @file task_ppyoloe_detect.cpp
 * @brief PP-YOLOE+ 检测任务初始化
 *
 * 仅负责初始化 PP-YOLOE+ 推理池，检测结果由 decisionWorker 直接从 pool 非阻塞取用。
 * 当前唯一的检测任务（YOLOv8 检测任务已移除），
 * dispatchFrameToPipelines 与 decisionWorker Phase 1 均仅消费本池。
 */
#include "tasks.hpp"

#include <iostream>

#include "app/app_config.hpp"
#include "app/app_context.hpp"

void initTask_ppyoloe_detect(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: ppyoloe_detect" << std::endl;
        return;
    }

    detect::PPYoloeDetectPool::Options detectOptions;
    detectOptions.worker_count = task.value("worker_count", detectOptions.worker_count);
    detectOptions.max_pending = task.value("max_pending", detectOptions.max_pending);
    detectOptions.max_finished = task.value("max_finished", detectOptions.max_finished);
    detectOptions.conf_threshold = task.value("conf_threshold", detectOptions.conf_threshold);
    detectOptions.nms_threshold = task.value("nms_threshold", detectOptions.nms_threshold);
    detectOptions.return_latest_result = task.value("return_latest_result", detectOptions.return_latest_result);
    detectOptions.want_float_output = task.value("want_float_output", detectOptions.want_float_output);
    detectOptions.max_det_before_nms = task.value("max_det_before_nms", detectOptions.max_det_before_nms);
    detectOptions.nms_grid_size = task.value("nms_grid_size", detectOptions.nms_grid_size);
    detectOptions.core_ids = parseCoreIdsList(task.value("core_ids", nlohmann::json::array()));

    auto& detectContext = ctx.ppyoloeDetectContext;
    detectContext.enableRender = task.value("enable_render", detectContext.enableRender);

    const std::string modelPath = task.value("model_path", "../models/ppyoloe_s/model.rknn");
    const std::string classesPath = task.value("class_names_path", "../models/ppyoloe_s/label_list.txt");
    std::cout << "[PPYoloE] 初始化: model=" << modelPath << " classes=" << classesPath << std::endl;

    std::string errMsg;
    bool ok = detectContext.ppyoloeDetectPool.init(modelPath, classesPath, detectOptions, &errMsg);
    if (!ok) {
        std::cerr << "[PPYoloE] 初始化失败: " << errMsg << std::endl;
    } else {
        std::cout << "[PPYoloE] 初始化成功, worker=" << detectOptions.worker_count << std::endl;
    }
}
