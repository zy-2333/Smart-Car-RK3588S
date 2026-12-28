#pragma once

#include <opencv2/opencv.hpp>

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/**
 * @file rknn_ppyoloe_pool.hpp
 * @brief PP-YOLOE+ S RKNN 推理池（多 worker 线程池）
 *
 * 模型信息：
 *   - PPyoloe_S (plus_crn_s), INT8 量化
 *   - 输入：[1, 640, 640, 3] NHWC UINT8（RGB, letterbox 预处理）
 *   - 输出：9 路 = 3 个 FPN 分支 × [reg_dist(68ch), cls_score(Nch 动态), score_sum(1ch)]
 *   - DFL：17 bins × 4 坐标 = 68 通道
 *   - 类别：由 labels 文件动态决定，不在代码中硬编码
 *
 * 预处理（对齐 Python infer_rknn.py）：
 *   - letterbox 保持宽高比 + 黑边填充 → 640×640
 *   - BGR → RGB
 *   - 原始 uint8 [0,255]，不归一化
 *
 * 后处理（对齐 Python post_process）：
 *   - DFL softmax 解码 → 框坐标
 *   - 网格偏移 0.5（grid_cell_offset 固定）
 *   - score_sum 仅做快速预滤，不参与最终分数（与 Python np.ones_like 对齐）
 *   - 类内 NMS
 */

namespace detect {

/// 单个检测结果
struct Detection {
  int class_id = -1;
  float score = 0.0f;
  cv::Rect box;
  std::string class_name;
};

/// 单帧推理结果
struct InferResult {
  uint64_t id = 0;
  long long timestamp_ms = 0;
  std::string error;
  std::shared_ptr<cv::Mat> original_image;  // shared_ptr 避免后续传递中的深拷贝
  std::vector<Detection> detections;
};

/// PP-YOLOE+ 检测推理池
class PPYoloeDetectPool {
 public:
  struct Options {
    // ---- 推理池通用参数 ----
    size_t worker_count = 1;
    size_t max_pending = 3;
    size_t max_finished = 6;
    float conf_threshold = 0.25f;     // 对齐 Python OBJ_THRESH
    float nms_threshold = 0.45f;      // 对齐 Python NMS_THRESH
    bool return_latest_result = false;
    bool want_float_output = true;    // INT8→float 自动反量化
    std::vector<int> core_ids;

    // ---- 后处理性能优化 ----
    // NMS 前按 score 保留的最大框数，硬限制 O(N²) 最坏耗时（0 = 不限制）
    int max_det_before_nms = 100;
    // 网格 NMS 每边格子数（0 或 1 = 退化为朴素 NMS），共 grid² 个格子
    int nms_grid_size = 8;
  };

  PPYoloeDetectPool();
  ~PPYoloeDetectPool();

  PPYoloeDetectPool(const PPYoloeDetectPool&) = delete;
  PPYoloeDetectPool& operator=(const PPYoloeDetectPool&) = delete;

  /**
   * @brief 初始化推理池（使用默认 Options）
   * @param model_path   RKNN 模型路径
   * @param classes_path 类别标签文件路径（每行一个类名）
   * @param err_msg      错误信息输出（可选）
   * @return 初始化是否成功
   */
  bool init(const std::string& model_path,
            const std::string& classes_path,
            std::string* err_msg = nullptr);

  /**
   * @brief 初始化推理池（使用自定义 Options）
   */
  bool init(const std::string& model_path,
            const std::string& classes_path,
            const Options& options,
            std::string* err_msg = nullptr);

  /// 推理池是否已成功初始化
  bool isInitialized() const;

  /**
   * @brief 提交一帧图像到推理队列（move 语义，调用后图像变为空）
   * @param id    帧号（由调用方传入）
   * @param image 输入图像（BGR, move 语义，调用后图像变为空）
   * @return 提交是否成功
   */
  bool put(uint64_t id, cv::Mat&& image, std::string* err_msg = nullptr);

  /**
   * @brief 提交一帧图像到推理队列（共享语义，零拷贝分发）
   * @param id    帧号（由调用方传入）
   * @param image 输入图像（BGR, shared_ptr，多池共享同一图像数据，worker 仅只读）
   * @return 提交是否成功
   */
  bool put(uint64_t id, const std::shared_ptr<cv::Mat>& image, std::string* err_msg = nullptr);

  /**
   * @brief 取出一个已完成的推理结果
   * @param out        输出结果
   * @param timeout_ms 等待超时（-1 = 无限等待）
   * @return 是否成功取到结果
   */
  bool get(InferResult* out, int timeout_ms = -1);

  /// 在目标图像上绘制检测框
  static void draw(const InferResult& result, cv::Mat& target);

  /// 停止推理池，释放所有资源
  void shutdown();

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace detect
