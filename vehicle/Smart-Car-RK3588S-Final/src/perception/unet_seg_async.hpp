#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include <opencv2/opencv.hpp>

namespace unet_seg {

// 对齐 detect：结果结构体放在命名空间层级，而非类内部。

struct ClassMaskResult {
    int class_id = -1;
    std::string class_name;
    float pixel_ratio = 0.0f;
    float mean_score = 0.0f;
    int pixel_count = 0;
    cv::Mat mask;  // CV_8UC1, same size as source image
};

struct InferResult {
    uint64_t id = 0;
    long long timestamp_ms = 0;
    std::vector<ClassMaskResult> classes;
    cv::Mat class_map;      // CV_16UC1, same size as source image
    std::shared_ptr<cv::Mat> original_image; // shared_ptr 避免后续传递中的深拷贝
};

class UnetSegPool {
 public:
  struct Options {
    int worker_count = 1;
    size_t max_pending = 3;
    size_t max_result_cache = 6;
    bool return_latest_result = false;
    bool want_float_output = true;
    std::vector<int> core_ids;

    float mask_threshold = 0.45f;
    bool enable_mask = true;
    int max_masks_per_frame = 8;
    float min_mask_ratio = 0.001f;
    int background_class_id = 0;
  };

  UnetSegPool();
  ~UnetSegPool();

  UnetSegPool(const UnetSegPool&) = delete;
  UnetSegPool& operator=(const UnetSegPool&) = delete;

  void init(const std::string& model_path, const std::string& label_path);
  void init(const std::string& model_path, const std::string& label_path, const Options& options);

  bool isInitialized() const;

  bool put(uint64_t id, cv::Mat&& image);
  bool put(uint64_t id, const std::shared_ptr<cv::Mat>& image);
  bool get(InferResult& result, int timeout_ms = -1);

  static void draw(const InferResult& result, cv::Mat& target);

 private:
  class Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace unet_seg
