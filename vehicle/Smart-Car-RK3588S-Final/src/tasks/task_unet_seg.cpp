/**
 * @file task_unet_seg.cpp
 * @brief U-Net 分割任务初始化
 *
 * 简化后仅负责初始化 U-Net 推理池和透视矩阵，不再启动 relay 中转线程。
 * 分割结果由 decisionWorker 直接从 pool 非阻塞取用（timeout=0），
 * 道路 mask 提取、中线提取、渲染也统一在 decisionWorker 中完成。
 *
 * 原 relay 线程（processUnetSegWorker）已删除，职责拆分：
 *   pool.get() + 中线提取 → decisionWorker 循环顶部
 *   渲染（掩码+中线+文字） → decisionWorker 统一渲染函数
 *   决策未启用时的控制指令 → 已删除（统一由 decision 任务发送）
 */
#include "tasks.hpp"

#include "app/app_config.hpp"
#include "app/app_context.hpp"

void initTask_unet_seg(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: unet_seg" << std::endl;
        return;
    }

    unet_seg::UnetSegPool::Options unetOptions;
    unetOptions.worker_count = task.value("worker_count", unetOptions.worker_count);
    unetOptions.max_pending = task.value("max_pending", unetOptions.max_pending);
    unetOptions.max_result_cache = task.value("max_finished", unetOptions.max_result_cache);
    unetOptions.return_latest_result = task.value("return_latest_result", unetOptions.return_latest_result);
    unetOptions.want_float_output = task.value("want_float_output", unetOptions.want_float_output);
    unetOptions.mask_threshold = task.value("mask_threshold", unetOptions.mask_threshold);
    unetOptions.enable_mask = task.value("enable_mask", unetOptions.enable_mask);
    unetOptions.max_masks_per_frame = task.value("max_masks_per_frame", unetOptions.max_masks_per_frame);
    unetOptions.min_mask_ratio = task.value("min_mask_ratio", unetOptions.min_mask_ratio);
    unetOptions.background_class_id = task.value("background_class_id", unetOptions.background_class_id);
    unetOptions.core_ids = parseCoreIdsList(task.value("core_ids", nlohmann::json::array()));

    auto& unetSegContext = ctx.unetSegContext;
    unetSegContext.enableRender = task.value("enable_render", unetSegContext.enableRender);
    unetSegContext.unetSegPool.init(
        task.value("model_path", "../models/unet_seg/model.rknn"),
        task.value("class_names_path", "../models/unet_seg/coco.names"),
        unetOptions
    );

    // 透视矩阵已移至 find_line 全局配置，由 initFindLine() 统一计算
    // 不再启动 relay 线程：decisionWorker 直接从 pool 取结果 + 提取中线 + 渲染
}
