/**
 * @file rknn_ppyoloe_pool.cpp
 * @brief PP-YOLOE+ S RKNN 推理池（多 worker 线程池）
 *
 * 对齐 Python infer_rknn.py（已验证成功）的预处理和后处理逻辑：
 *   1. 预处理：letterbox（保持宽高比 + 黑边填充）+ BGR→RGB
 *   2. 输入：[1, 640, 640, 3] NHWC UINT8（原始像素，不归一化）
 *   3. 输出：9 路 = 3 个 FPN 分支 × [reg_dist(68ch), cls_score(7ch), score_sum(1ch)]
 *   4. DFL 解码：17 bins softmax 加权求和
 *   5. 框解码：grid_cell_offset=0.5, (col+0.5±dfl)*stride
 *   6. 分数：直接用 cls_max，不乘 score_sum（score_sum 仅作预滤）
 *   7. NMS：类内 NMS
 *   8. 坐标还原：un-letterbox（减 padding ÷ scale）
 *
 * 线程池架构与 YOLOv8 池一致：双锁（pending/finished 分离）、预分配缓冲帧间复用。
 */

#include "rknn_ppyoloe_pool.hpp"
#include "sigmoid_lut.hpp"
#include "utils/time_counter.hpp"

#include <rknn_api.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <exception>
#include <fstream>
#include <iostream>
#include <map>
#include <mutex>
#include <thread>
#include <utility>
#include <vector>

namespace detect {
namespace {

// ============================================================================
// 常量
// ============================================================================

constexpr int kModelInputSize = 640;       // 模型输入尺寸（固定 640×640）
constexpr float kGridCellOffset = 0.5f;    // 网格偏移（PP-YOLOE 标准）
constexpr int kDflBins = 17;               // DFL bin 数（68ch / 4坐标）
constexpr int kRegChannels = 68;           // reg_dist 通道数（4 × 17）
constexpr int kNumBranches = 3;            // FPN 分支数
constexpr int kOutputsPerBranch = 3;       // 每分支输出数：reg + cls + score_sum
constexpr int kTotalOutputs = 9;           // 总输出数

// ============================================================================
// 无分支数据读取函数指针（首帧锁定，热循环零分支，对齐 YOLOv8 ValueAtFunc 模式）
//
// 注意：HalfToFloat 定义在后文，因此 ValueAt_ChFirst_Half / ValueAt_ChLast_Half
// 的实现放在 HalfToFloat 之后。此处仅定义类型别名和 float 版本。
// ============================================================================

using ValueAtFunc = float (*)(const void* buf, int channels, int boxes, int c, int b);

static float ValueAt_ChFirst_Float(const void* buf, int, int boxes, int c, int b) {
  return static_cast<const float*>(buf)[c * boxes + b];
}
static float ValueAt_ChLast_Float(const void* buf, int channels, int boxes, int c, int b) {
  return static_cast<const float*>(buf)[b * channels + c];
}

// 这两个依赖 HalfToFloat，实现放在 HalfToFloat 定义之后
static float ValueAt_ChFirst_Half(const void* buf, int, int boxes, int c, int b);
static float ValueAt_ChLast_Half(const void* buf, int channels, int boxes, int c, int b);

// ============================================================================
// 推理任务
// ============================================================================

struct Task {
  uint64_t id = 0;
  std::shared_ptr<cv::Mat> image;   // shared_ptr：多池共享同一图像数据，零拷贝分发（worker 只读）
};

// ============================================================================
// 单分支检测头描述
// ============================================================================

struct BranchHead {
  const void* reg_buf = nullptr;        // reg_dist 数据指针（68 通道 DFL）
  const void* cls_buf = nullptr;        // cls_score 数据指针（7 通道）
  const void* score_sum_buf = nullptr;  // score_sum 数据指针（1 通道），可为空
  int stride = 0;                       // FPN 步长（8/16/32）
  int feature_h = 0;                    // 特征图高度
  int feature_w = 0;                    // 特征图宽度
  int num_anchors = 0;                  // feature_h × feature_w

  // 数据格式判定（首帧锁定）
  bool reg_is_float = true;
  bool cls_is_float = true;
  bool score_sum_is_float = true;
  bool reg_ch_first = true;
  bool cls_ch_first = true;
  bool score_sum_ch_first = true;

  // 无分支数据读取函数指针（首帧 ParseOutputBranches 时锁定，热循环零分支）
  ValueAtFunc reg_reader = nullptr;
  ValueAtFunc cls_reader = nullptr;
  ValueAtFunc score_sum_reader = nullptr;

  // 首帧采样判定：模型输出是否已含 sigmoid（首帧判定后帧间不变，消除热循环范围检查）
  bool score_sum_needs_sigmoid = false;
  bool cls_needs_sigmoid = false;
};

// ============================================================================
// Letterbox 结果
// ============================================================================

struct LetterboxInfo {
  float scale = 1.0f;   // 缩放因子
  int pad_x = 0;        // X 方向填充（像素）
  int pad_y = 0;        // Y 方向填充（像素）
};

// ============================================================================
// 工具函数
// ============================================================================

[[noreturn]] void Throw(const std::string& msg) { throw std::runtime_error(msg); }

rknn_core_mask CoreIdToMask(int core_id) {
  switch (core_id) {
    case 0: return RKNN_NPU_CORE_0;
    case 1: return RKNN_NPU_CORE_1;
    case 2: return RKNN_NPU_CORE_2;
    default: Throw("Invalid core id " + std::to_string(core_id) + ", only 0/1/2 are supported");
  }
}

std::vector<rknn_core_mask> BuildWorkerCoreMasks(size_t worker_count,
                                                  const std::vector<int>& core_ids) {
  std::vector<rknn_core_mask> masks(worker_count, RKNN_NPU_CORE_AUTO);
  if (core_ids.empty()) return masks;

  std::vector<rknn_core_mask> configured;
  configured.reserve(core_ids.size());
  for (int core_id : core_ids) {
    configured.push_back(CoreIdToMask(core_id));
  }
  for (size_t i = 0; i < worker_count; ++i) {
    masks[i] = configured[i % configured.size()];
  }
  return masks;
}

std::vector<unsigned char> ReadBinaryFile(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary);
  if (!ifs.is_open()) Throw("Cannot open file: " + path);
  ifs.seekg(0, std::ios::end);
  const std::streamsize size = ifs.tellg();
  if (size <= 0) Throw("Invalid file size: " + path);
  ifs.seekg(0, std::ios::beg);
  std::vector<unsigned char> data(static_cast<size_t>(size));
  if (!ifs.read(reinterpret_cast<char*>(data.data()), size))
    Throw("Failed to read file: " + path);
  return data;
}

std::vector<std::string> ReadLines(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) Throw("Cannot open classes file: " + path);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (!line.empty()) lines.push_back(line);
  }
  if (lines.empty()) Throw("Classes file is empty: " + path);
  return lines;
}

long long CurrentTimestampMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

// ============================================================================
// Letterbox 预处理：保持宽高比缩放 + 黑边填充（对齐 Python letter_box）
// ============================================================================

// dst 由调用方预分配为 640×640×3，帧间复用，零堆分配
void Letterbox(const cv::Mat& src, cv::Mat& dst, LetterboxInfo& info) {
  const float scale = std::min(static_cast<float>(kModelInputSize) / static_cast<float>(src.cols),
                               static_cast<float>(kModelInputSize) / static_cast<float>(src.rows));
  const int new_w = static_cast<int>(src.cols * scale);
  const int new_h = static_cast<int>(src.rows * scale);
  const int pad_x = (kModelInputSize - new_w) / 2;
  const int pad_y = (kModelInputSize - new_h) / 2;

  // 全黑填充覆盖上帧残留，然后缩放写入居中 ROI
  dst.setTo(cv::Scalar(0, 0, 0));
  cv::resize(src, dst(cv::Rect(pad_x, pad_y, new_w, new_h)),
             cv::Size(new_w, new_h), 0, 0, cv::INTER_LINEAR);

  info.scale = scale;
  info.pad_x = pad_x;
  info.pad_y = pad_y;
}

// ============================================================================
// DFL 解码：softmax 归一化 + 加权求和（对齐 Python dfl_numpy）
// ============================================================================

float DflDecode(const float* bins, int num_bins) {
  // 数值稳定性：减去最大值
  float max_val = bins[0];
  for (int i = 1; i < num_bins; ++i) {
    if (bins[i] > max_val) max_val = bins[i];
  }

  float sum_exp = 0.0f;
  float weighted_sum = 0.0f;
  for (int i = 0; i < num_bins; ++i) {
    const float e = exp_lut::eval(bins[i] - max_val);
    sum_exp += e;
    weighted_sum += static_cast<float>(i) * e;
  }
  return weighted_sum / sum_exp;
}

// ============================================================================
// IoU 计算（xyxy 格式）
// ============================================================================

float IoU(const cv::Rect& a, const cv::Rect& b) {
  const int inter_x1 = std::max(a.x, b.x);
  const int inter_y1 = std::max(a.y, b.y);
  const int inter_x2 = std::min(a.x + a.width, b.x + b.width);
  const int inter_y2 = std::min(a.y + a.height, b.y + b.height);
  const int inter_w = std::max(0, inter_x2 - inter_x1);
  const int inter_h = std::max(0, inter_y2 - inter_y1);
  const float inter_area = static_cast<float>(inter_w * inter_h);
  const float union_area = static_cast<float>(a.area() + b.area()) - inter_area;
  return union_area > 0.0f ? inter_area / union_area : 0.0f;
}

// ============================================================================
// float ↔ half 转换
// ============================================================================

uint16_t FloatToHalf(float value) {
  uint32_t bits = 0;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t sign = (bits >> 16) & 0x8000u;
  int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
  uint32_t mant = bits & 0x7FFFFFu;

  if (exp <= 0) {
    if (exp < -10) return static_cast<uint16_t>(sign);
    mant |= 0x800000u;
    return static_cast<uint16_t>(sign | (mant >> static_cast<uint32_t>(14 - exp)));
  }
  if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
  return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

float HalfToFloat(uint16_t half_bits) {
  const uint32_t sign = static_cast<uint32_t>(half_bits & 0x8000u) << 16;
  uint32_t exp = (half_bits & 0x7C00u) >> 10;
  uint32_t mant = half_bits & 0x03FFu;
  uint32_t f_bits;

  if (exp == 0) {
    if (mant == 0) {
      f_bits = sign;
    } else {
      exp = 1;
      while ((mant & 0x0400u) == 0) { mant <<= 1; --exp; }
      mant &= 0x03FFu;
      f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
  } else if (exp == 0x1Fu) {
    f_bits = sign | 0x7F800000u | (mant << 13);
  } else {
    f_bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
  }

  float out;
  std::memcpy(&out, &f_bits, sizeof(out));
  return out;
}

// ValueAtFunc half 版本实现（依赖 HalfToFloat，必须放在此处）
static float ValueAt_ChFirst_Half(const void* buf, int, int boxes, int c, int b) {
  return HalfToFloat(static_cast<const uint16_t*>(buf)[c * boxes + b]);
}
static float ValueAt_ChLast_Half(const void* buf, int channels, int boxes, int c, int b) {
  return HalfToFloat(static_cast<const uint16_t*>(buf)[b * channels + c]);
}

#ifdef __aarch64__
#include <arm_neon.h>

static void FloatToHalfBatch(const float* src, uint16_t* dst, int count) {
  int i = 0;
  for (; i + 7 < count; i += 8) {
    float32x4_t f0 = vld1q_f32(src + i);
    float32x4_t f1 = vld1q_f32(src + i + 4);
    float16x4_t h0 = vcvt_f16_f32(f0);
    float16x4_t h1 = vcvt_f16_f32(f1);
    vst1_u16(dst + i,     vreinterpret_u16_f16(h0));
    vst1_u16(dst + i + 4, vreinterpret_u16_f16(h1));
  }
  for (; i < count; ++i) dst[i] = FloatToHalf(src[i]);
}
#endif

// ============================================================================
// 张量维度工具
// ============================================================================

std::vector<int> NormalizeDims(const rknn_tensor_attr& attr) {
  std::vector<int> dims;
  dims.reserve(attr.n_dims);
  for (uint32_t i = 0; i < attr.n_dims; ++i) dims.push_back(attr.dims[i]);
  // 去掉 batch 维度（通常是 1）
  if (!dims.empty() && dims[0] == 1) dims.erase(dims.begin());
  return dims;
}

// ============================================================================
// 解析 9 路输出为 3 个 FPN 分支
//
// 已知输出格式：
//   每个分支 3 个张量，按 H×W 分组：
//     - reg_dist: [68, H, W]  DFL 分布（17 bins × 4 坐标）
//     - cls_score: [7, H, W]  分类分数（已含 sigmoid）
//     - score_sum: [1, H, W]  IoU 质量分（仅预滤用）
//   3 个分支对应 stride = 640/H ∈ {8, 16, 32}
//
// 按特征图尺寸 H 分组，每组内按通道数识别张量类型。
// ============================================================================

void ParseOutputBranches(const std::vector<rknn_tensor_attr>& out_attrs,
                         const std::vector<rknn_output>& outputs,
                         std::vector<BranchHead>* branches) {
  branches->clear();

  const int n_output = static_cast<int>(outputs.size());

  // 按特征图高度 H 分组
  // key = feature_h, value = 输出索引列表
  std::map<int, std::vector<int>> groups;

  for (int i = 0; i < n_output; ++i) {
    std::vector<int> dims = NormalizeDims(out_attrs[i]);

    // 尝试从维度中提取 H×W 特征图尺寸
    int channels = 0, h = 0, w = 0;

    if (dims.size() == 3) {
      // [C, H, W] 格式
      channels = dims[0];
      h = dims[1];
      w = dims[2];
    } else if (dims.size() == 2) {
      // [C, H*W] 格式：反推 H=W
      const int total = (dims[0] > dims[1]) ? dims[0] : dims[1];
      const int smaller = (dims[0] > dims[1]) ? dims[1] : dims[0];
      // 如果是 [channels, boxes]，则 channels 应该较小
      if (smaller <= kRegChannels) {
        channels = smaller;
        h = static_cast<int>(std::sqrt(static_cast<double>(total / smaller)));
        w = h;
      } else {
        continue;
      }
    } else {
      continue;
    }

    if (h <= 0 || w <= 0 || h != w) continue;  // 必须是正方形特征图
    if (channels <= 0) continue;                // 通道数必须为正（cls 通道数由模型决定，不做硬编码限制）

    groups[h].push_back(i);
  }

  // 对每组，识别三种张量
  for (auto& kv : groups) {
    const int fh = kv.first;
    const int stride = kModelInputSize / fh;
    if (stride <= 0) continue;

    BranchHead head;
    head.stride = stride;
    head.feature_h = fh;
    head.feature_w = fh;

    for (int idx : kv.second) {
      std::vector<int> dims = NormalizeDims(out_attrs[idx]);
      int channels = 0;

      if (dims.size() == 3) {
        channels = dims[0];
      } else if (dims.size() == 2) {
        channels = (dims[0] < dims[1]) ? dims[0] : dims[1];
      }

      const size_t elem_count = static_cast<size_t>(fh * fh) * static_cast<size_t>(channels);
      // 输出格式判定：不能依赖 outputs[idx].size —— want_float=0 + FLOAT16 时 size 是
      // 预分配缓冲容量（elems*4）而非实际 fp16 字节数（elems*2），会误判为 float 导致
      // Float reader 错读 fp16 数据（无检测框）。改为按 want_float + 输出静态类型判定：
      //   - want_float=1 → RKNN 统一输出 float32（量化反量化 / fp16 转 float）
      //   - want_float=0 → 保持模型原始输出类型：FLOAT32→float，FLOAT16→half
      const bool is_float = (outputs[idx].want_float != 0) ||
                            (out_attrs[idx].type == RKNN_TENSOR_FLOAT32);
      const bool ch_first = (dims.size() == 3) ? true :
                            (dims.size() == 2 && dims[0] == channels) ? true : false;

      switch (channels) {
        case kRegChannels:  // 68 → reg_dist（DFL 分布）
          head.reg_buf = outputs[idx].buf;
          head.reg_is_float = is_float;
          head.reg_ch_first = ch_first;
          head.num_anchors = fh * fh;
          head.reg_reader = head.reg_is_float
              ? (head.reg_ch_first ? ValueAt_ChFirst_Float : ValueAt_ChLast_Float)
              : (head.reg_ch_first ? ValueAt_ChFirst_Half : ValueAt_ChLast_Half);
          break;
        case 1:  // score_sum（IoU 质量分，仅预滤用）
          head.score_sum_buf = outputs[idx].buf;
          head.score_sum_is_float = is_float;
          head.score_sum_ch_first = ch_first;
          head.score_sum_reader = head.score_sum_is_float
              ? (head.score_sum_ch_first ? ValueAt_ChFirst_Float : ValueAt_ChLast_Float)
              : (head.score_sum_ch_first ? ValueAt_ChFirst_Half : ValueAt_ChLast_Half);
          break;
        default:  // 其他通道数 → cls_score（类别数由模型决定，不再硬编码为 7）
          head.cls_buf = outputs[idx].buf;
          head.cls_is_float = is_float;
          head.cls_ch_first = ch_first;
          head.cls_reader = head.cls_is_float
              ? (head.cls_ch_first ? ValueAt_ChFirst_Float : ValueAt_ChLast_Float)
              : (head.cls_ch_first ? ValueAt_ChFirst_Half : ValueAt_ChLast_Half);
          break;
      }
    }

    // 必须有 reg 和 cls
    if (head.reg_buf && head.cls_buf) {
      branches->push_back(head);
    }
  }

  // 按 stride 升序排列（小 stride → 大 stride）
  std::sort(branches->begin(), branches->end(),
            [](const BranchHead& a, const BranchHead& b) { return a.stride < b.stride; });
}

// ============================================================================
// 可视化：在目标图像上绘制检测框
// ============================================================================

void DrawDetections(const std::vector<Detection>& detections, cv::Mat& target) {
  if (target.empty()) throw std::runtime_error("draw target image is empty");

  for (const auto& d : detections) {
    cv::rectangle(target, d.box, cv::Scalar(0, 255, 0), 2);
    const std::string label = d.class_name + " " + cv::format("%.2f", d.score);
    int baseline = 0;
    const cv::Size ts = cv::getTextSize(label, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    const int tx = d.box.x;
    const int ty = std::max(0, d.box.y - ts.height - 4);
    cv::rectangle(target, cv::Rect(tx, ty, ts.width + 4, ts.height + baseline + 4),
                  cv::Scalar(0, 255, 0), cv::FILLED);
    cv::putText(target, label, cv::Point(tx + 2, ty + ts.height + 1),
                cv::FONT_HERSHEY_SIMPLEX, 0.5, cv::Scalar(0, 0, 0), 1);
  }
}

// =====================================================================================
// RknnEngine — 单 worker 持有的 RKNN 推理引擎
//
// 每帧推理流程：
//   letterbox(BGR) → BGR→RGB → rknn_run → 解析 3 分支 → DFL 解码 → 阈值过滤 → NMS → un-letterbox
// =====================================================================================

class RknnEngine {
 public:
  void init(const std::vector<unsigned char>& model_data,
            const std::vector<std::string>& class_names,
            float conf_threshold,
            float nms_threshold,
            bool want_float_output,
            rknn_core_mask core_mask,
            bool apply_core_mask,
            int max_det_before_nms,
            int nms_grid_size) {
    class_names_ = class_names;
    num_classes_ = static_cast<int>(class_names_.size());  // 类别数由标签文件动态决定
    conf_threshold_ = conf_threshold;
    nms_threshold_ = nms_threshold;
    want_float_output_ = want_float_output;
    max_det_before_nms_ = max_det_before_nms;
    nms_grid_size_ = nms_grid_size;

    // ---- 初始化 RKNN 上下文 ----
    int ret = rknn_init(&ctx_, const_cast<unsigned char*>(model_data.data()),
                        model_data.size(), 0, nullptr);
    if (ret < 0) Throw("rknn_init failed: " + std::to_string(ret));

    if (apply_core_mask) {
      ret = rknn_set_core_mask(ctx_, core_mask);
      if (ret < 0) Throw("rknn_set_core_mask failed: " + std::to_string(ret));
    }

    // ---- 查询输入/输出数量 ----
    ret = rknn_query(ctx_, RKNN_QUERY_IN_OUT_NUM, &io_num_, sizeof(io_num_));
    if (ret < 0 || io_num_.n_input != 1)
      Throw("RKNN_QUERY_IN_OUT_NUM failed or input count != 1");

    // ---- 查询输入属性 ----
    input_attr_ = {};
    input_attr_.index = 0;
    ret = rknn_query(ctx_, RKNN_QUERY_INPUT_ATTR, &input_attr_, sizeof(input_attr_));
    if (ret < 0) Throw("RKNN_QUERY_INPUT_ATTR failed");

    // ---- 查询输出属性 ----
    out_attrs_.assign(io_num_.n_output, {});
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
      out_attrs_[i].index = i;
      ret = rknn_query(ctx_, RKNN_QUERY_OUTPUT_ATTR, &out_attrs_[i], sizeof(rknn_tensor_attr));
      if (ret < 0) Throw("RKNN_QUERY_OUTPUT_ATTR failed");
    }

    // ---- 验证输出数量 ----
    if (io_num_.n_output != kTotalOutputs) {
      // 输出张量数量与预期不符，可能导致分支解析失败，已在 ParseOutputBranches 中兜底
    }

    outputs_.assign(io_num_.n_output, {});

    // ---- 预分配缓冲区 ----
    initWorkBuffers();
    initOutputBuffers();
    initNmsBuffers();
  }

  InferResult infer(uint64_t id, const std::shared_ptr<cv::Mat>& image) {
    InferResult result;
    result.id = id;
    result.timestamp_ms = CurrentTimestampMs();
    
    try {
      if (!image || image->empty()) Throw("Input image is empty");

      const int orig_cols = image->cols;
      const int orig_rows = image->rows;

      // ---- 解析模型输入尺寸 ----
      int model_h = 0, model_w = 0, model_c = 0;
      if (input_attr_.fmt == RKNN_TENSOR_NHWC) {
        model_h = input_attr_.dims[1];
        model_w = input_attr_.dims[2];
        model_c = input_attr_.dims[3];
      } else if (input_attr_.fmt == RKNN_TENSOR_NCHW) {
        model_c = input_attr_.dims[1];
        model_h = input_attr_.dims[2];
        model_w = input_attr_.dims[3];
      } else {
        Throw("Unsupported input format");
      }
      if (model_c != 3) Throw("Only 3-channel input is supported");

      // ---- 预处理：letterbox + BGR→RGB ----
      LetterboxInfo lb_info;
      Letterbox(*image, letterbox_buf_, lb_info);

      // BGR→RGB
      cv::cvtColor(letterbox_buf_, convert_buf_, cv::COLOR_BGR2RGB);
      const cv::Mat& input_mat = convert_buf_;

      // ---- 设置输入（NHWC UINT8） ----
      rknn_input input{};
      input.index = 0;
      input.pass_through = 0;
      input.fmt = RKNN_TENSOR_NHWC;  // cv::Mat 数据始终 NHWC 布局
      input.size = static_cast<uint32_t>(model_h * model_w * model_c);

      if (input_attr_.type == RKNN_TENSOR_UINT8) {
        // INT8 量化模型：原始 uint8 [0,255] 直传
        input.type = RKNN_TENSOR_UINT8;
        if (input_mat.isContinuous()) {
          input.buf = input_mat.data;
        } else {
          input_u8_.assign(input_mat.data, input_mat.data + input.size);
          input.buf = input_u8_.data();
        }
      } else if (input_attr_.type == RKNN_TENSOR_INT8) {
        // INT8 对称量化：pixel * 127/255 → [-128, 127]
        input.type = RKNN_TENSOR_INT8;
        const size_t count = static_cast<size_t>(model_h * model_w * model_c);
        input_int8_.resize(count);
        const float qscale = 127.0f / 255.0f;
        for (size_t i = 0; i < count; ++i)
          input_int8_[i] = static_cast<int8_t>(std::round(
              static_cast<float>(input_mat.data[i]) * qscale));
        input.buf = input_int8_.data();
      } else if (input_attr_.type == RKNN_TENSOR_FLOAT16) {
        input_mat.convertTo(float_buf_, CV_32FC3);
        const int count = model_h * model_w * model_c;
        const float* src = reinterpret_cast<const float*>(float_buf_.data);
#ifdef __aarch64__
        FloatToHalfBatch(src, input_f16_.data(), count);
#else
        for (int i = 0; i < count; ++i)
          input_f16_[static_cast<size_t>(i)] = FloatToHalf(src[i]);
#endif
        input.size = static_cast<uint32_t>(count * sizeof(uint16_t));
        input.type = RKNN_TENSOR_FLOAT16;
        input.buf = input_f16_.data();
      } else if (input_attr_.type == RKNN_TENSOR_FLOAT32) {
        input_mat.convertTo(float_buf_, CV_32FC3);
        input.size = static_cast<uint32_t>(model_h * model_w * model_c * sizeof(float));
        std::memcpy(input_f32_.data(), float_buf_.data, input.size);
        input.type = RKNN_TENSOR_FLOAT32;
        input.buf = input_f32_.data();
      } else {
        Throw("Unsupported input type: " + std::to_string(static_cast<int>(input_attr_.type)));
      }

      // ---- 推理 ----
      int ret = rknn_inputs_set(ctx_, 1, &input);
      if (ret < 0) Throw("rknn_inputs_set failed: " + std::to_string(ret));
      ret = rknn_run(ctx_, nullptr);
      if (ret < 0) Throw("rknn_run failed: " + std::to_string(ret));
      ret = rknn_outputs_get(ctx_, io_num_.n_output, outputs_.data(), nullptr);
      if (ret < 0) Throw("rknn_outputs_get failed: " + std::to_string(ret));

      // ---- 首帧：解析输出分支 ----
      if (branches_.empty()) {
        ParseOutputBranches(out_attrs_, outputs_, &branches_);
        if (branches_.empty())
          Throw("无法识别 PP-YOLOE+ 输出分支。预期 3 分支 × N 通道，请检查模型导出格式。");

        // 首帧采样：判定 score_sum / cls 输出是否已含 sigmoid（模型导出时固定，帧间不变）
        for (auto& bh : branches_) {
          if (bh.score_sum_buf) {
            const float sample = bh.score_sum_reader(bh.score_sum_buf, 1, bh.num_anchors, 0, 0);
            bh.score_sum_needs_sigmoid = (sample < 0.0f || sample > 1.0f);
          }
          if (bh.cls_buf) {
            const float sample = bh.cls_reader(bh.cls_buf, num_classes_, bh.num_anchors, 0, 0);
            bh.cls_needs_sigmoid = (sample < 0.0f || sample > 1.0f);
          }
        }
      }

      // ---- 多分支解码（对齐 Python post_process） ----
      decode_buf_.clear();  // 复用预分配缓冲区
      const int num_cls = num_classes_;  // 提升为局部变量，帧间不变

      for (size_t bi = 0; bi < branches_.size(); ++bi) {
        const BranchHead& bh = branches_[bi];

        const float scale = lb_info.scale;
        const int pad_x = lb_info.pad_x;
        const int pad_y = lb_info.pad_y;

        const int fw = bh.feature_w;
        const int num_anchors = bh.num_anchors;
        const int stride = bh.stride;
        const float conf_th = conf_threshold_;

        int col = -1, row = 0;
        for (int a = 0; a < num_anchors; ++a) {
          // 增量更新 col/row，避免每锚点整数除法和取模（~16800 次/帧）
          if (++col == fw) { col = 0; ++row; }

          // ---- score_sum 快速预滤（对齐 C++ postprocess.cc，无效锚点直接跳过） ----
          if (bh.score_sum_buf) {
            const float ss = bh.score_sum_reader(bh.score_sum_buf, 1, num_anchors, 0, a);
            const float ss_act = bh.score_sum_needs_sigmoid ? sigmoid_lut::eval(ss) : ss;
            if (ss_act < conf_th) continue;
          }

          // ---- DFL 解码 4 个坐标 ----
          float dfl_vals[4];
          for (int coord = 0; coord < 4; ++coord) {
            float bins[kDflBins];
            for (int bin = 0; bin < kDflBins; ++bin) {
              bins[bin] = bh.reg_reader(bh.reg_buf, kRegChannels, num_anchors,
                                        coord * kDflBins + bin, a);
            }
            dfl_vals[coord] = DflDecode(bins, kDflBins);
          }

          // ---- 框坐标解码（模型空间） ----
          const float anchor_x = static_cast<float>(col) + kGridCellOffset;
          const float anchor_y = static_cast<float>(row) + kGridCellOffset;
          const float x1_model = (anchor_x - dfl_vals[0]) * stride;  // left
          const float y1_model = (anchor_y - dfl_vals[1]) * stride;  // top
          const float x2_model = (anchor_x + dfl_vals[2]) * stride;  // right
          const float y2_model = (anchor_y + dfl_vals[3]) * stride;  // bottom

          // ---- un-letterbox：模型空间 → 原图空间 ----
          // Python: (boxes - [pad_x, pad_y, pad_x, pad_y]) / scale
          const float x1f = (x1_model - pad_x) / scale;
          const float y1f = (y1_model - pad_y) / scale;
          const float x2f = (x2_model - pad_x) / scale;
          const float y2f = (y2_model - pad_y) / scale;

          // ---- 分类分数（对齐 Python：直接用 cls_max，不乘 score_sum） ----
          int best_cls = -1;
          float best_score = 0.0f;
          for (int c = 0; c < num_cls; ++c) {
            const float raw = bh.cls_reader(bh.cls_buf, num_cls, num_anchors, c, a);
            const float score = bh.cls_needs_sigmoid ? sigmoid_lut::eval(raw) : raw;
            if (score > best_score) {
              best_score = score;
              best_cls = c;
            }
          }

          if (best_cls < 0 || best_score < conf_th) continue;

          // ---- 量化坐标 + 边界裁剪 ----
          int x1 = static_cast<int>(std::floor(x1f));
          int y1 = static_cast<int>(std::floor(y1f));
          int x2 = static_cast<int>(std::ceil(x2f));
          int y2 = static_cast<int>(std::ceil(y2f));
          x1 = std::clamp(x1, 0, orig_cols - 1);
          y1 = std::clamp(y1, 0, orig_rows - 1);
          x2 = std::clamp(x2, 0, orig_cols - 1);
          y2 = std::clamp(y2, 0, orig_rows - 1);

          const int bw = x2 - x1;
          const int bh = y2 - y1;
          if (bw <= 1 || bh <= 1) continue;

          Detection d;
          d.class_id = best_cls;
          d.score = best_score;
          d.box = cv::Rect(x1, y1, bw, bh);
          if (best_cls >= 0 && static_cast<size_t>(best_cls) < class_names_.size()) {
            d.class_name = class_names_[static_cast<size_t>(best_cls)];
          } else {
            d.class_name = "cls_" + std::to_string(best_cls);
          }
          decode_buf_.push_back(std::move(d));
        }
      }

      // ---- 释放 RKNN 输出 ----
      rknn_outputs_release(ctx_, io_num_.n_output, outputs_.data());

      if (decode_buf_.empty()) {
        result.detections.clear();
        result.original_image = image;
        return result;
      }

      // ---- Top-K 截断：限制进入 NMS 的框数，硬限制 O(N²) 最坏耗时 ----
      if (max_det_before_nms_ > 0 && static_cast<int>(decode_buf_.size()) > max_det_before_nms_) {
        std::nth_element(decode_buf_.begin(),
                         decode_buf_.begin() + max_det_before_nms_,
                         decode_buf_.end(),
                         [](const Detection& a, const Detection& b) { return a.score > b.score; });
        decode_buf_.resize(static_cast<size_t>(max_det_before_nms_));
      }

      // ---- 网格加速类内 NMS（工作容器帧间复用，输出保留索引后 move 元素） ----
      NmsGridInto(decode_buf_, nms_threshold_, orig_cols, orig_rows);
      result.detections.clear();
      result.detections.reserve(nms_kept_indices_.size());
      for (int idx : nms_kept_indices_) {
        result.detections.push_back(std::move(decode_buf_[static_cast<size_t>(idx)]));
      }

      result.original_image = image;

    } catch (const std::exception& e) {
      result.error = e.what();
      if (!result.original_image || result.original_image->empty()) {
        if (image) {
          // 异常路径：直接共享输入指针，避免深拷贝（对齐 YOLOv8 d5308d1）
          result.original_image = image;
        } else {
          result.original_image = std::make_shared<cv::Mat>(cv::Mat::zeros(1, 1, CV_8UC3));
        }
      }
    }

    return result;
  }

  ~RknnEngine() {
    if (ctx_ != 0) {
      rknn_destroy(ctx_);
      ctx_ = 0;
    }
  }

 private:
  // ---- 预分配推理工作缓冲区（帧间复用，消除每帧堆分配） ----
  void initWorkBuffers() {
    int model_h = 0, model_w = 0, model_c = 0;
    if (input_attr_.fmt == RKNN_TENSOR_NHWC) {
      model_h = input_attr_.dims[1];
      model_w = input_attr_.dims[2];
      model_c = input_attr_.dims[3];
    } else {
      model_c = input_attr_.dims[1];
      model_h = input_attr_.dims[2];
      model_w = input_attr_.dims[3];
    }

    // letterbox 输出为 640×640，预分配帧间复用
    letterbox_buf_ = cv::Mat(model_h, model_w, CV_8UC3);
    convert_buf_ = cv::Mat(model_h, model_w, CV_8UC3);

    if (input_attr_.type == RKNN_TENSOR_FLOAT16 || input_attr_.type == RKNN_TENSOR_FLOAT32) {
      float_buf_ = cv::Mat(model_h, model_w, CV_32FC3);
    }

    const size_t pixel_count = static_cast<size_t>(model_h) * model_w * model_c;
    if (input_attr_.type == RKNN_TENSOR_FLOAT16) {
      input_f16_.resize(pixel_count);
    } else if (input_attr_.type == RKNN_TENSOR_FLOAT32) {
      input_f32_.resize(pixel_count);
    } else if (input_attr_.type == RKNN_TENSOR_INT8) {
      input_int8_.resize(pixel_count);
    } else {
      input_u8_.resize(pixel_count);
    }

    // 解码缓冲区：预分配保守容量（实际锚点数 8400 ≪ 25600），帧间 clear() 复用
    decode_buf_.reserve(static_cast<size_t>(model_h * model_w / 16));
  }

  // ---- 预分配输出缓冲区（帧间复用，is_prealloc=1） ----
  void initOutputBuffers() {
    out_bufs_.resize(io_num_.n_output);
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
      int64_t elems = 1;
      for (uint32_t d = 0; d < out_attrs_[i].n_dims; ++d) {
        if (out_attrs_[i].dims[d] <= 0) { elems = -1; break; }
        elems *= out_attrs_[i].dims[d];
      }
      if (elems > 0) {
        out_bufs_[i].resize(static_cast<size_t>(elems) * sizeof(float));
      }
    }

    outputs_.resize(io_num_.n_output);
    for (uint32_t i = 0; i < io_num_.n_output; ++i) {
      outputs_[i].index = i;
      outputs_[i].want_float = want_float_output_ ? 1 : 0;
      if (!out_bufs_[i].empty()) {
        outputs_[i].buf = out_bufs_[i].data();
        outputs_[i].size = static_cast<uint32_t>(out_bufs_[i].size());
        outputs_[i].is_prealloc = 1;
      } else {
        outputs_[i].buf = nullptr;
        outputs_[i].size = 0;
        outputs_[i].is_prealloc = 0;
      }
    }
  }

  // ---- 预分配 NMS 工作容器（帧间复用，消除每帧堆分配） ----
  void initNmsBuffers() {
    // 按 Top-K 截断上限预分配容量；0 = 不限制时给保守默认值
    const size_t nms_reserve = (max_det_before_nms_ > 0)
        ? static_cast<size_t>(max_det_before_nms_) : 256;
    nms_order_.reserve(nms_reserve);
    nms_suppressed_.reserve(nms_reserve);
    nms_kept_indices_.reserve(nms_reserve);

    // 格子固定为 grid_size² 个，内部 reserve 减少首帧增长分配
    nms_cells_.assign(static_cast<size_t>(nms_grid_size_ * nms_grid_size_), {});
    for (auto& cell : nms_cells_) cell.reserve(16);
  }

  // ---- 网格加速类内 NMS（就地复用工作容器，输出保留索引到 nms_kept_indices_） ----
  // 语义与原自由函数 NmsGrid 完全一致：两框 IoU > 阈值 ⇒ 至少共享一个网格格子，
  // 将检测框按覆盖格子分桶，每框仅与同格子内的同类别框做 IoU 比较，
  // 将 O(N²) 降至近似 O(N×M)，M 为格子内平均框数（通常 ≪ N）。
  // grid_size ≤ 1 时退化为朴素 NMS。调用方据此从 decode_buf_ move 元素，零 string 拷贝。
  void NmsGridInto(const std::vector<Detection>& dets, float iou_threshold,
                   int img_width, int img_height) {
    const int n = static_cast<int>(dets.size());
    nms_kept_indices_.clear();
    if (n <= 1) {
      for (int i = 0; i < n; ++i) nms_kept_indices_.push_back(i);
      return;
    }

    // ---- 退化保护：grid_size ≤ 1 时退化为朴素 NMS ----
    if (nms_grid_size_ <= 1) {
      nms_order_.resize(n);
      for (int i = 0; i < n; ++i) nms_order_[i] = i;
      std::sort(nms_order_.begin(), nms_order_.end(),
                [&](int a, int b) { return dets[a].score > dets[b].score; });
      nms_suppressed_.assign(n, false);
      for (int i = 0; i < n; ++i) {
        const int idx_i = nms_order_[i];
        if (nms_suppressed_[idx_i]) continue;
        nms_kept_indices_.push_back(idx_i);
        for (int j = i + 1; j < n; ++j) {
          const int idx_j = nms_order_[j];
          if (nms_suppressed_[idx_j]) continue;
          if (dets[idx_i].class_id != dets[idx_j].class_id) continue;
          if (IoU(dets[idx_i].box, dets[idx_j].box) > iou_threshold) {
            nms_suppressed_[idx_j] = true;
          }
        }
      }
      return;
    }

    // ---- 1. 按分数降序排列，建立 score 顺序索引 ----
    nms_order_.resize(n);
    for (int i = 0; i < n; ++i) nms_order_[i] = i;
    std::sort(nms_order_.begin(), nms_order_.end(), [&](int a, int b) {
      return dets[a].score > dets[b].score;
    });

    // ---- 2. 网格参数 ----
    const float cell_w = static_cast<float>(img_width) / static_cast<float>(nms_grid_size_);
    const float cell_h = static_cast<float>(img_height) / static_cast<float>(nms_grid_size_);

    // ---- 3. 每框注册到其覆盖的所有格子 ----
    // cells[c] 存储落在该格子的检测框索引（按注册顺序，即 score 降序）
    for (auto& cell : nms_cells_) cell.clear();
    for (int i = 0; i < n; ++i) {
      const int idx = nms_order_[i];
      const auto& box = dets[idx].box;
      int cx1 = static_cast<int>(static_cast<float>(box.x) / cell_w);
      int cy1 = static_cast<int>(static_cast<float>(box.y) / cell_h);
      int cx2 = static_cast<int>(static_cast<float>(box.x + box.width) / cell_w);
      int cy2 = static_cast<int>(static_cast<float>(box.y + box.height) / cell_h);
      if (cx1 < 0) cx1 = 0;
      if (cy1 < 0) cy1 = 0;
      if (cx2 >= nms_grid_size_) cx2 = nms_grid_size_ - 1;
      if (cy2 >= nms_grid_size_) cy2 = nms_grid_size_ - 1;

      for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
          nms_cells_[static_cast<size_t>(cy * nms_grid_size_ + cx)].push_back(idx);
        }
      }
    }

    // ---- 4. 按 score 降序遍历，只在同格内做 IoU 抑制 ----
    nms_suppressed_.assign(n, false);
    for (int i = 0; i < n; ++i) {
      const int idx_i = nms_order_[i];
      if (nms_suppressed_[idx_i]) continue;

      const auto& box_i = dets[idx_i].box;
      const int cls_i = dets[idx_i].class_id;

      // 确定当前框覆盖的格子范围
      int cx1 = static_cast<int>(static_cast<float>(box_i.x) / cell_w);
      int cy1 = static_cast<int>(static_cast<float>(box_i.y) / cell_h);
      int cx2 = static_cast<int>(static_cast<float>(box_i.x + box_i.width) / cell_w);
      int cy2 = static_cast<int>(static_cast<float>(box_i.y + box_i.height) / cell_h);
      if (cx1 < 0) cx1 = 0;
      if (cy1 < 0) cy1 = 0;
      if (cx2 >= nms_grid_size_) cx2 = nms_grid_size_ - 1;
      if (cy2 >= nms_grid_size_) cy2 = nms_grid_size_ - 1;

      // 遍历当前框覆盖的所有格子，抑制其中同类低分框
      for (int cy = cy1; cy <= cy2; ++cy) {
        for (int cx = cx1; cx <= cx2; ++cx) {
          for (int idx_j : nms_cells_[static_cast<size_t>(cy * nms_grid_size_ + cx)]) {
            if (idx_j == idx_i || nms_suppressed_[idx_j]) continue;
            if (dets[idx_j].class_id != cls_i) continue;
            // 只抑制分数更低的框（cell 按 score 降序注册，但无法保证 idx_j 一定在 idx_i 之后）
            if (dets[idx_j].score > dets[idx_i].score) continue;
            if (IoU(box_i, dets[idx_j].box) > iou_threshold) {
              nms_suppressed_[idx_j] = true;
            }
          }
        }
      }

      nms_kept_indices_.push_back(idx_i);
    }
  }

  rknn_context ctx_ = 0;
  rknn_input_output_num io_num_{};
  rknn_tensor_attr input_attr_{};
  std::vector<rknn_tensor_attr> out_attrs_;

  // 输入缓冲区
  std::vector<float> input_f32_;
  std::vector<uint16_t> input_f16_;
  std::vector<uint8_t> input_u8_;
  std::vector<int8_t> input_int8_;

  // 预处理缓冲区
  cv::Mat letterbox_buf_;       // letterbox 输出（BGR，640×640，预分配帧间复用）
  cv::Mat convert_buf_;         // BGR→RGB 结果
  cv::Mat float_buf_;          // convertTo 浮点目标

  // 输出缓冲区
  std::vector<rknn_output> outputs_;
  std::vector<std::vector<uint8_t>> out_bufs_;

  // 参数
  std::vector<std::string> class_names_;
  int num_classes_ = 0;               // 类别数（从标签文件动态获取，不再硬编码）
  float conf_threshold_ = 0.25f;
  float nms_threshold_ = 0.45f;
  bool want_float_output_ = true;
  int max_det_before_nms_ = 100;    // NMS 前 Top-K 截断上限（0 = 不限制）
  int nms_grid_size_ = 8;           // 网格 NMS 每边格子数（≤1 = 退化朴素 NMS）

  // 首帧缓存：分支头（帧间不变）
  std::vector<BranchHead> branches_;

  // 预分配解码缓冲区（帧间 clear() 复用，消除每帧 vector 分配/释放）
  std::vector<Detection> decode_buf_;

  // ---- NMS 工作容器（initNmsBuffers 预分配，帧间 clear()/resize() 复用） ----
  std::vector<int> nms_order_;              // score 降序索引
  std::vector<bool> nms_suppressed_;        // 抑制标记
  std::vector<std::vector<int>> nms_cells_; // grid_size² 个格子，内部 reserve
  std::vector<int> nms_kept_indices_;       // NMS 保留索引输出
};

}  // namespace

// =====================================================================================
// PPYoloeDetectPool::Impl — 多 worker 线程池（与 YOLOv8 池架构一致）
// =====================================================================================

class PPYoloeDetectPool::Impl {
 public:
  bool init(const std::string& model_path,
            const std::string& classes_path,
            const PPYoloeDetectPool::Options& options,
            std::string* err_msg) {
    try {
      shutdown();
      if (options.worker_count == 0 || options.max_pending == 0 || options.max_finished == 0)
        Throw("options.worker_count/options.max_pending/options.max_finished must be > 0");
      if (options.conf_threshold <= 0.0f || options.conf_threshold > 1.0f)
        Throw("options.conf_threshold must be in (0, 1]");
      if (options.nms_threshold <= 0.0f || options.nms_threshold > 1.0f)
        Throw("options.nms_threshold must be in (0, 1]");

      model_data_ = ReadBinaryFile(model_path);
      class_names_ = ReadLines(classes_path);

      const std::vector<rknn_core_mask> worker_masks =
          BuildWorkerCoreMasks(options.worker_count, options.core_ids);
      const bool apply_core_mask = !options.core_ids.empty();

      max_pending_ = options.max_pending;
      max_finished_ = options.max_finished;
      return_latest_result_ = options.return_latest_result;
      stopping_ = false;
      last_consumed_id_ = 0;
      has_consumed_ = false;
      pending_.clear();
      finished_.clear();

      engines_.clear();
      engines_.resize(options.worker_count);
      for (size_t i = 0; i < options.worker_count; ++i) {
        engines_[i] = std::make_unique<RknnEngine>();
        engines_[i]->init(model_data_, class_names_,
                          options.conf_threshold, options.nms_threshold,
                          options.want_float_output,
                          worker_masks[i], apply_core_mask,
                          options.max_det_before_nms,
                          options.nms_grid_size);
      }

      workers_.clear();
      workers_.reserve(options.worker_count);
      for (size_t i = 0; i < options.worker_count; ++i) {
        workers_.emplace_back(&Impl::workerLoop, this, i);
      }
      initialized_ = true;
      return true;
    } catch (const std::exception& e) {
      if (err_msg != nullptr) *err_msg = e.what();
      shutdown();
      return false;
    }
  }

  bool isInitialized() { return initialized_.load(std::memory_order_acquire); }

  bool put(uint64_t id, cv::Mat&& image, std::string* err_msg) {
    // move 语义：包装为 shared_ptr 后走共享路径（零拷贝）
    return put(id, std::make_shared<cv::Mat>(std::move(image)), err_msg);
  }

  bool put(uint64_t id, const std::shared_ptr<cv::Mat>& image, std::string* err_msg) {
    if (!image || image->empty()) {
      if (err_msg != nullptr) *err_msg = "Input image is empty";
      return false;
    }
    Task task;
    task.id = id;
    task.image = image;
    bool ok = putTask(std::move(task), err_msg);
    return ok;
  }

  bool get(InferResult* out, int timeout_ms) {
    std::unique_lock<std::mutex> lock(mu_finished_);
    if (out == nullptr || !initialized_.load(std::memory_order_acquire)) return false;

    auto ready = [&]() { return !finished_.empty() || stopping_.load(std::memory_order_acquire); };

    if (timeout_ms < 0) {
      cv_result_.wait(lock, ready);
    } else if (!cv_result_.wait_for(lock, std::chrono::milliseconds(timeout_ms), ready)) {
      return false;
    }

    if (finished_.empty()) return false;

    if (return_latest_result_) {
      // latest 模式：取最新帧并清空缓存，适合低延迟可视化场景
      auto fit = std::prev(finished_.end());
      *out = std::move(fit->second);
      finished_.clear();
    } else {
      // FIFO 模式：按帧 ID 升序输出，保证结果时序稳定
      // 序列号感知 + 过期丢弃：跳过比上次消费帧还旧的迟到帧，避免多 worker 乱序消费
      while (!finished_.empty()) {
        auto fit = finished_.begin();
        if (has_consumed_ && fit->first < last_consumed_id_) {
          // 比上次消费的帧还旧，永远追不上，直接丢弃
          finished_.erase(fit);
          continue;
        }
        // 正常消费（含缺口帧：实时优先，不等待缺失帧）
        *out = std::move(fit->second);
        last_consumed_id_ = fit->first;
        has_consumed_ = true;
        finished_.erase(fit);
        return true;
      }
      return false;  // 所有已完成帧均已过期
    }
    return true;
  }

  void shutdown() {
    stopping_.store(true, std::memory_order_release);
    initialized_.store(false, std::memory_order_release);
    cv_pending_.notify_all();
    cv_result_.notify_all();

    for (auto& t : workers_) {
      if (t.joinable()) t.join();
    }
    workers_.clear();

    pending_.clear();
    finished_.clear();
    engines_.clear();
    model_data_.clear();
    class_names_.clear();
  }

 private:
  bool putTask(Task&& task, std::string* err_msg) {
    std::lock_guard<std::mutex> lock(mu_pending_);
    if (!initialized_.load(std::memory_order_acquire) ||
        stopping_.load(std::memory_order_acquire)) {
      if (err_msg != nullptr) *err_msg = "Pool is not initialized or is shutting down";
      return false;
    }
    while (pending_.size() >= max_pending_) pending_.pop_front();
    pending_.push_back(std::move(task));
    cv_pending_.notify_one();
    return true;
  }

  void workerLoop(size_t index) {
    while (true) {
      Task task;
      {
        std::unique_lock<std::mutex> lock(mu_pending_);
        cv_pending_.wait(lock, [&]() {
          return stopping_.load(std::memory_order_acquire) || !pending_.empty();
        });
        if (stopping_.load(std::memory_order_acquire) && pending_.empty()) return;
        task = std::move(pending_.front());
        pending_.pop_front();
      }

      InferResult result = engines_[index]->infer(task.id, task.image);

      {
        std::lock_guard<std::mutex> lock(mu_finished_);
        finished_[result.id] = std::move(result);
        while (finished_.size() > max_finished_) {
          auto it = finished_.begin();
          finished_.erase(it);
        }
      }
      cv_result_.notify_all();
    }
  }

  // 双锁设计：pending 侧和 finished 侧无共同临界区
  std::mutex mu_pending_;
  std::mutex mu_finished_;
  std::condition_variable cv_pending_;
  std::condition_variable cv_result_;

  std::atomic<bool> initialized_{false};
  std::atomic<bool> stopping_{false};
  bool return_latest_result_ = true;

  // 序列号追踪：FIFO 模式下用于跳过迟到过期帧，避免多 worker 乱序消费
  uint64_t last_consumed_id_ = 0;
  bool has_consumed_ = false;

  size_t max_pending_ = 32;
  size_t max_finished_ = 64;

  std::deque<Task> pending_;
  std::map<uint64_t, InferResult> finished_;

  std::vector<std::thread> workers_;
  std::vector<std::unique_ptr<RknnEngine>> engines_;

  std::vector<unsigned char> model_data_;
  std::vector<std::string> class_names_;
};

// =====================================================================================
// PPYoloeDetectPool 公共接口
// =====================================================================================

PPYoloeDetectPool::PPYoloeDetectPool() : impl_(std::make_unique<Impl>()) {}

PPYoloeDetectPool::~PPYoloeDetectPool() { impl_->shutdown(); }

bool PPYoloeDetectPool::init(const std::string& model_path,
                             const std::string& classes_path,
                             std::string* err_msg) {
  return impl_->init(model_path, classes_path, Options{}, err_msg);
}

bool PPYoloeDetectPool::init(const std::string& model_path,
                             const std::string& classes_path,
                             const Options& options,
                             std::string* err_msg) {
  return impl_->init(model_path, classes_path, options, err_msg);
}

bool PPYoloeDetectPool::isInitialized() const { return impl_->isInitialized(); }

bool PPYoloeDetectPool::put(uint64_t id, cv::Mat&& image, std::string* err_msg) {
  return impl_->put(id, std::move(image), err_msg);
}

bool PPYoloeDetectPool::put(uint64_t id, const std::shared_ptr<cv::Mat>& image, std::string* err_msg) {
  return impl_->put(id, image, err_msg);
}

bool PPYoloeDetectPool::get(InferResult* out, int timeout_ms) {
  return impl_->get(out, timeout_ms);
}

void PPYoloeDetectPool::draw(const InferResult& result, cv::Mat& target) {
  DrawDetections(result.detections, target);
}

void PPYoloeDetectPool::shutdown() { impl_->shutdown(); }

}  // namespace detect
