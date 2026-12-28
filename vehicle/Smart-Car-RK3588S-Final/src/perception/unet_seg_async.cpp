#include "unet_seg_async.hpp"
#include "sigmoid_lut.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <fstream>
#include <iostream>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <rknn_api.h>

namespace unet_seg {
namespace {

struct TensorShape3D {
  int channels = 0;
  int height = 0;
  int width = 0;
};

struct WorkerEngine {
  rknn_context ctx = 0;

  int input_w = 0;
  int input_h = 0;
  int input_c = 0;
  rknn_tensor_format input_fmt = RKNN_TENSOR_NHWC;
  rknn_tensor_type input_type = RKNN_TENSOR_UINT8;
  rknn_tensor_qnt_type input_qnt_type = RKNN_TENSOR_QNT_NONE;
  int input_zp = 0;
  int input_fl = 0;
  float input_scale = 1.0f;

  std::vector<uint8_t> input_raw_buffer;

  // ---- 预分配推理工作缓冲区（帧间复用，消除每帧堆分配） ----
  cv::Mat resize_buf_;         // input_h × input_w × CV_8UC3，cv::resize 目标
  cv::Mat convert_buf_;        // input_h × input_w × CV_8UC3，cv::cvtColor BGR→RGB 目标
  std::vector<float> seg_raw_buf_;   // seg_shape 总元素数，ToFloatVectorInto 输出目标
  cv::Mat class_map_buf_;      // seg_shape.h × seg_shape.w × CV_16UC1，class_map_small 复用
  cv::Mat score_map_buf_;      // seg_shape.h × seg_shape.w × CV_32FC1，score_map_small 复用

  std::vector<rknn_tensor_attr> out_attrs;
  std::vector<rknn_output> outputs;
  std::vector<std::vector<uint8_t>> out_bufs_;  // 预分配输出缓冲区（帧间复用，is_prealloc=1 用）
  int seg_idx = -1;
  TensorShape3D seg_shape;
};

rknn_core_mask CoreIdToMask(int core_id) {
  switch (core_id) {
    case 0:
      return RKNN_NPU_CORE_0;
    case 1:
      return RKNN_NPU_CORE_1;
    case 2:
      return RKNN_NPU_CORE_2;
    default:
      throw std::runtime_error(
          "Invalid core id " + std::to_string(core_id) + ", only 0/1/2 are supported");
  }
}

std::vector<rknn_core_mask> BuildWorkerCoreMasks(size_t worker_count, const std::vector<int>& core_ids) {
  std::vector<rknn_core_mask> masks(worker_count, RKNN_NPU_CORE_AUTO);
  if (core_ids.empty()) {
    return masks;
  }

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

// sigmoid 查找表：见 sigmoid_lut.h，YOLO/UNet 共享

long long CurrentTimestampMs() {
  return std::chrono::duration_cast<std::chrono::milliseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

int64_t NumElements(const rknn_tensor_attr& attr) {
  int64_t n = 1;
  for (uint32_t i = 0; i < attr.n_dims; ++i) {
    if (attr.dims[i] <= 0) {
      return -1;
    }
    n *= attr.dims[i];
  }
  return n;
}

float HalfToFloat(uint16_t h) {
  const uint16_t h_exp = static_cast<uint16_t>(h & 0x7C00u);
  const uint16_t h_sig = static_cast<uint16_t>(h & 0x03FFu);
  const uint32_t f_sgn = static_cast<uint32_t>(h & 0x8000u) << 16;

  uint32_t f_exp;
  uint32_t f_sig;

  if (h_exp == 0) {
    if (h_sig == 0) {
      f_exp = 0;
      f_sig = 0;
    } else {
      int shift = 0;
      uint16_t sig = h_sig;
      while ((sig & 0x0400u) == 0) {
        sig <<= 1;
        ++shift;
      }
      sig &= 0x03FFu;
      f_exp = static_cast<uint32_t>(127 - 15 - shift) << 23;
      f_sig = static_cast<uint32_t>(sig) << 13;
    }
  } else if (h_exp == 0x7C00u) {
    f_exp = 0xFFu << 23;
    f_sig = static_cast<uint32_t>(h_sig) << 13;
  } else {
    f_exp = static_cast<uint32_t>(((h_exp >> 10) - 15 + 127) & 0xFFu) << 23;
    f_sig = static_cast<uint32_t>(h_sig) << 13;
  }

  uint32_t f = f_sgn | f_exp | f_sig;
  float out;
  std::memcpy(&out, &f, sizeof(float));
  return out;
}

float DequantizeByAttr(int32_t v, const rknn_tensor_attr& attr) {
  if (attr.qnt_type == RKNN_TENSOR_QNT_AFFINE_ASYMMETRIC) {
    return (static_cast<float>(v) - static_cast<float>(attr.zp)) * attr.scale;
  }
  if (attr.qnt_type == RKNN_TENSOR_QNT_DFP) {
    return static_cast<float>(v) / static_cast<float>(1 << attr.fl);
  }
  return static_cast<float>(v);
}

/**
 * @brief ToFloatVector 的预分配版本，将结果写入已分配的 vector（复用内存）
 *
 * 与原 ToFloatVector 逻辑完全一致，区别在于接收外部预分配的 vector 引用，
 * 避免每次调用时在堆上重新分配 seg_raw 的大块内存（通常数百 KB）。
 *
 * @param out      RKNN 输出
 * @param attr     输出张量属性
 * @param data     预分配的 float vector，函数内部会 resize 到正确尺寸
 */
static void ToFloatVectorInto(
    const rknn_output& out,
    const rknn_tensor_attr& attr,
    std::vector<float>& data)
{
    const int64_t elems = NumElements(attr);
    if (elems <= 0) {
        throw std::runtime_error("Invalid tensor element count");
    }
    if (out.buf == nullptr) {
        throw std::runtime_error("Output buffer is null");
    }

    data.resize(static_cast<size_t>(elems));
    const size_t out_bytes = static_cast<size_t>(out.size);
    const size_t elem_count = static_cast<size_t>(elems);

    // RKNN 已自动转换为 float
    if (out.want_float != 0 && out_bytes >= elem_count * sizeof(float)) {
        const float* p = static_cast<const float*>(out.buf);
        std::copy(p, p + elems, data.begin());
        return;
    }

    switch (attr.type) {
        case RKNN_TENSOR_FLOAT32: {
            if (out_bytes < elem_count * sizeof(float)) {
                throw std::runtime_error("Output buffer too small for FLOAT32 tensor");
            }
            const float* p = static_cast<const float*>(out.buf);
            std::copy(p, p + elems, data.begin());
            break;
        }
        case RKNN_TENSOR_FLOAT16: {
            if (out_bytes < elem_count * sizeof(uint16_t)) {
                throw std::runtime_error("Output buffer too small for FLOAT16 tensor");
            }
            const uint16_t* p = static_cast<const uint16_t*>(out.buf);
            for (int64_t i = 0; i < elems; ++i) {
                data[static_cast<size_t>(i)] = HalfToFloat(p[i]);
            }
            break;
        }
        case RKNN_TENSOR_INT8: {
            if (out_bytes < elem_count * sizeof(int8_t)) {
                throw std::runtime_error("Output buffer too small for INT8 tensor");
            }
            const int8_t* p = static_cast<const int8_t*>(out.buf);
            for (int64_t i = 0; i < elems; ++i) {
                data[static_cast<size_t>(i)] = DequantizeByAttr(static_cast<int32_t>(p[i]), attr);
            }
            break;
        }
        case RKNN_TENSOR_UINT8: {
            if (out_bytes < elem_count * sizeof(uint8_t)) {
                throw std::runtime_error("Output buffer too small for UINT8 tensor");
            }
            const uint8_t* p = static_cast<const uint8_t*>(out.buf);
            for (int64_t i = 0; i < elems; ++i) {
                data[static_cast<size_t>(i)] = DequantizeByAttr(static_cast<int32_t>(p[i]), attr);
            }
            break;
        }
        case RKNN_TENSOR_INT16: {
            if (out_bytes < elem_count * sizeof(int16_t)) {
                throw std::runtime_error("Output buffer too small for INT16 tensor");
            }
            const int16_t* p = static_cast<const int16_t*>(out.buf);
            for (int64_t i = 0; i < elems; ++i) {
                data[static_cast<size_t>(i)] = DequantizeByAttr(static_cast<int32_t>(p[i]), attr);
            }
            break;
        }
        default:
            throw std::runtime_error("Unsupported output tensor type");
    }
}

TensorShape3D ParseSegShape(const rknn_tensor_attr& attr) {
  TensorShape3D s;

  if (attr.n_dims == 4) {
    if (attr.dims[0] != 1) {
      throw std::runtime_error("Only batch=1 is supported for 4D output");
    }
    if (attr.fmt == RKNN_TENSOR_NCHW) {
      s.channels = attr.dims[1];
      s.height = attr.dims[2];
      s.width = attr.dims[3];
    } else if (attr.fmt == RKNN_TENSOR_NHWC) {
      s.channels = attr.dims[3];
      s.height = attr.dims[1];
      s.width = attr.dims[2];
    } else {
      throw std::runtime_error("Unsupported output tensor format");
    }
  } else if (attr.n_dims == 3) {
    if (attr.fmt == RKNN_TENSOR_NCHW && attr.dims[0] == 1) {
      s.channels = 1;
      s.height = attr.dims[1];
      s.width = attr.dims[2];
    } else if (attr.fmt == RKNN_TENSOR_NHWC && attr.dims[2] == 1) {
      s.height = attr.dims[0];
      s.width = attr.dims[1];
      s.channels = 1;
    } else {
      throw std::runtime_error("Unsupported 3D output tensor shape for fixed single-channel decode");
    }
  } else {
    throw std::runtime_error("U-Net output tensor must be 3D/4D in fixed decode mode");
  }

  if (s.channels != 1 || s.height <= 0 || s.width <= 0) {
    throw std::runtime_error("Fixed decode mode requires single-channel output with valid H/W");
  }

  return s;
}

std::vector<std::string> LoadLabels(const std::string& path) {
  std::ifstream ifs(path);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open label file: " + path);
  }

  std::vector<std::string> labels;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      labels.push_back(line);
    }
  }

  if (labels.empty()) {
    throw std::runtime_error("Label file is empty: " + path);
  }

  return labels;
}

std::vector<uint8_t> LoadBinaryFile(const std::string& path) {
  std::ifstream ifs(path, std::ios::binary | std::ios::ate);
  if (!ifs.is_open()) {
    throw std::runtime_error("Failed to open model file: " + path);
  }

  const auto file_size = ifs.tellg();
  if (file_size <= 0) {
    throw std::runtime_error("Model file is empty: " + path);
  }
  ifs.seekg(0, std::ios::beg);

  std::vector<uint8_t> data(static_cast<size_t>(file_size));
  if (!ifs.read(reinterpret_cast<char*>(data.data()), file_size)) {
    throw std::runtime_error("Failed to read model file: " + path);
  }
  return data;
}

std::string ClassNameOf(int class_id, const std::vector<std::string>& labels) {
  if (labels.size() == 1) {
    if (class_id == 0) {
      return "background";
    }
    if (class_id == 1) {
      return labels[0];
    }
  }
  if (class_id >= 0 && class_id < static_cast<int>(labels.size())) {
    return labels[static_cast<size_t>(class_id)];
  }
  return std::string("class_") + std::to_string(class_id);
}

void DrawClasses(const std::vector<ClassMaskResult>& classes, cv::Mat& target) {
  if (target.empty()) { 
    throw std::runtime_error("draw target image is empty");
  }

  bool has_mask = false;
  for (const auto& cls : classes) {
    if (!cls.mask.empty()) {
      has_mask = true;
      break;
    }
  }

  cv::Mat color_layer;
  if (has_mask) {
    color_layer = target.clone();
  }

  int legend_y = 6;
  for (const auto& cls : classes) {
    cv::Scalar color(
        (37 * (cls.class_id + 1)) % 255,
        (17 * (cls.class_id + 1)) % 255,
        (97 * (cls.class_id + 1)) % 255);

    if (has_mask && !cls.mask.empty()) {
      color_layer.setTo(color, cls.mask);

      std::vector<cv::Point> nonzero;
      cv::findNonZero(cls.mask, nonzero);
      if (!nonzero.empty()) {
        const cv::Rect box = cv::boundingRect(nonzero);
        cv::rectangle(target, box, color, 2);
      }
    }

    const std::string caption =
        cls.class_name + " ratio=" + cv::format("%.2f%%", cls.pixel_ratio * 100.0f) +
        " conf=" + cv::format("%.2f", cls.mean_score);

    int baseline = 0;
    const cv::Size ts = cv::getTextSize(caption, cv::FONT_HERSHEY_SIMPLEX, 0.5, 1, &baseline);
    const int tx = 6;
    const int ty = std::max(0, legend_y);

    cv::rectangle(target, cv::Rect(tx, ty, ts.width + 6, ts.height + 6), color, cv::FILLED);
    cv::putText(
        target,
        caption,
        cv::Point(tx + 3, ty + ts.height + 2),
        cv::FONT_HERSHEY_SIMPLEX,
        0.5,
        cv::Scalar(255, 255, 255),
        1);

    legend_y += ts.height + 10;
  }

  if (has_mask) {
    cv::addWeighted(color_layer, 0.35, target, 0.65, 0, target);
  }
}

WorkerEngine CreateWorkerEngine(
    const std::vector<uint8_t>& model_data,
    rknn_core_mask core_mask,
    bool apply_core_mask,
    int want_float_output) {
  WorkerEngine e;

  int ret = rknn_init(&e.ctx, const_cast<uint8_t*>(model_data.data()), model_data.size(), 0, nullptr);
  if (ret != RKNN_SUCC) {
    throw std::runtime_error("rknn_init failed, ret=" + std::to_string(ret));
  }

  if (apply_core_mask) {
    ret = rknn_set_core_mask(e.ctx, core_mask);
    if (ret != RKNN_SUCC) {
      rknn_destroy(e.ctx);
      throw std::runtime_error("rknn_set_core_mask failed, ret=" + std::to_string(ret));
    }
  }

  rknn_input_output_num io_num{};
  ret = rknn_query(e.ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
  if (ret != RKNN_SUCC) {
    rknn_destroy(e.ctx);
    throw std::runtime_error("RKNN_QUERY_IN_OUT_NUM failed");
  }

  if (io_num.n_input != 1 || io_num.n_output < 1) {
    rknn_destroy(e.ctx);
    throw std::runtime_error("U-Net model must have 1 input and >=1 output");
  }

  rknn_tensor_attr in_attr{};
  in_attr.index = 0;
  ret = rknn_query(e.ctx, RKNN_QUERY_INPUT_ATTR, &in_attr, sizeof(in_attr));
  if (ret != RKNN_SUCC) {
    rknn_destroy(e.ctx);
    throw std::runtime_error("RKNN_QUERY_INPUT_ATTR failed");
  }

  if (in_attr.n_dims != 4) {
    rknn_destroy(e.ctx);
    throw std::runtime_error("Only 4D input is supported");
  }

  if (in_attr.fmt == RKNN_TENSOR_NCHW) {
    e.input_c = in_attr.dims[1];
    e.input_h = in_attr.dims[2];
    e.input_w = in_attr.dims[3];
    e.input_fmt = RKNN_TENSOR_NCHW;
  } else if (in_attr.fmt == RKNN_TENSOR_NHWC) {
    e.input_h = in_attr.dims[1];
    e.input_w = in_attr.dims[2];
    e.input_c = in_attr.dims[3];
    e.input_fmt = RKNN_TENSOR_NHWC;
  } else {
    rknn_destroy(e.ctx);
    throw std::runtime_error("Unsupported input format");
  }

  if (e.input_c <= 0 || e.input_h <= 0 || e.input_w <= 0) {
    rknn_destroy(e.ctx);
    throw std::runtime_error("Invalid input shape");
  }

  if (e.input_c != 3) {
    rknn_destroy(e.ctx);
    throw std::runtime_error(
        "Fixed Python-aligned preprocess requires 3-channel input, got C=" +
        std::to_string(e.input_c));
  }

  e.input_type = in_attr.type;
  e.input_qnt_type = in_attr.qnt_type;
  e.input_zp = in_attr.zp;
  e.input_scale = in_attr.scale;
  e.input_fl = in_attr.fl;

  e.out_attrs.resize(io_num.n_output);
  for (uint32_t i = 0; i < io_num.n_output; ++i) {
    e.out_attrs[i] = {};
    e.out_attrs[i].index = i;
    ret = rknn_query(e.ctx, RKNN_QUERY_OUTPUT_ATTR, &e.out_attrs[i], sizeof(rknn_tensor_attr));
    if (ret != RKNN_SUCC) {
      rknn_destroy(e.ctx);
      throw std::runtime_error("RKNN_QUERY_OUTPUT_ATTR failed");
    }
  }

  e.seg_idx = 0;
  try {
    e.seg_shape = ParseSegShape(e.out_attrs[0]);
  } catch (...) {
    rknn_destroy(e.ctx);
    throw;
  }

  e.outputs.resize(e.out_attrs.size());

  // ---- 预分配输出缓冲区 + 预初始化 outputs 全部字段（帧间不变） ----
  e.out_bufs_.resize(e.out_attrs.size());
  for (size_t i = 0; i < e.out_attrs.size(); ++i) {
      int64_t elems = 1;
      for (uint32_t d = 0; d < e.out_attrs[i].n_dims; ++d) {
          if (e.out_attrs[i].dims[d] <= 0) { elems = -1; break; }
          elems *= e.out_attrs[i].dims[d];
      }
      // want_float=1 时输出为 float32，按 sizeof(float) 分配覆盖最坏情况
      if (elems > 0) {
          e.out_bufs_[i].resize(static_cast<size_t>(elems) * sizeof(float));
      }

      // 全部字段一次性设好，帧间不变
      e.outputs[i].index = static_cast<uint32_t>(i);
      e.outputs[i].want_float = want_float_output;
      if (!e.out_bufs_[i].empty()) {
          e.outputs[i].buf = e.out_bufs_[i].data();
          e.outputs[i].size = static_cast<uint32_t>(e.out_bufs_[i].size());
          e.outputs[i].is_prealloc = 1;
      } else {
          e.outputs[i].buf = nullptr;
          e.outputs[i].size = 0;
          e.outputs[i].is_prealloc = 0;
      }
  }

  return e;
}

void PrepareInput(
    WorkerEngine& engine,
    const cv::Mat& image,
    rknn_input& input) {
  // 使用预分配缓冲区，避免每帧堆分配
  cv::resize(image, engine.resize_buf_, cv::Size(engine.input_w, engine.input_h), 0, 0, cv::INTER_LINEAR);
  cv::cvtColor(engine.resize_buf_, engine.convert_buf_, cv::COLOR_BGR2RGB);

  if (engine.input_fmt != RKNN_TENSOR_NHWC) {
    throw std::runtime_error("Fixed preprocess path only supports NHWC input format");
  }

  const int total = engine.input_h * engine.input_w * engine.input_c;

  input = {};
  input.index = 0;
  input.pass_through = 0;
  input.type = RKNN_TENSOR_UINT8;
  input.fmt = RKNN_TENSOR_NHWC;

  if (engine.convert_buf_.isContinuous()) {
    // 连续 Mat：直接传指针，跳过 memcpy
    // rknn_inputs_set 内部同步拷贝到 NPU 内存，返回后 convert_buf_ 即可复用
    input.buf = engine.convert_buf_.ptr<uint8_t>(0);
    input.size = static_cast<uint32_t>(total);
  } else {
    // 非连续 Mat（防御性回退）：逐行 memcpy 到连续缓冲区
    const size_t total_bytes = static_cast<size_t>(total);
    const size_t row_bytes = static_cast<size_t>(engine.input_w * engine.input_c);
    engine.input_raw_buffer.resize(total_bytes);
    for (int y = 0; y < engine.input_h; ++y) {
      const uint8_t* src_row = engine.convert_buf_.ptr<uint8_t>(y);
      uint8_t* dst_row = engine.input_raw_buffer.data() + static_cast<size_t>(y) * row_bytes;
      std::memcpy(dst_row, src_row, row_bytes);
    }
    input.buf = engine.input_raw_buffer.data();
    input.size = static_cast<uint32_t>(engine.input_raw_buffer.size());
  }
}

InferResult InferOne(
    WorkerEngine& engine,
    const std::shared_ptr<cv::Mat>& image,
    const std::vector<std::string>& labels,
  const UnetSegPool::Options& opt,
    uint64_t seq) {
  if (!image || image->empty()) {
    throw std::runtime_error("Input image is empty");
  }

  const int orig_w = image->cols;
  const int orig_h = image->rows;

  rknn_input input{};
  PrepareInput(engine, *image, input);

  int ret = rknn_inputs_set(engine.ctx, 1, &input);
  if (ret != RKNN_SUCC) {
    throw std::runtime_error("rknn_inputs_set failed, ret=" + std::to_string(ret));
  }

  ret = rknn_run(engine.ctx, nullptr);
  if (ret != RKNN_SUCC) {
    throw std::runtime_error("rknn_run failed, ret=" + std::to_string(ret));
  }

  // outputs 全部字段（index / want_float / buf / size / is_prealloc）已在
  // CreateWorkerEngine() 中设为常量，帧间不变，rknn_outputs_get 直接复用
  ret = rknn_outputs_get(
      engine.ctx,
      static_cast<uint32_t>(engine.outputs.size()),
      engine.outputs.data(),
      nullptr);
  if (ret != RKNN_SUCC) {
    throw std::runtime_error("rknn_outputs_get failed, ret=" + std::to_string(ret));
  }

  InferResult result;
  result.id = seq;
  result.timestamp_ms = CurrentTimestampMs();
  // PrepareInput 已完成对 image 的全部读取，后续不再使用图像像素数据
  result.original_image = image;

  try {
    // 使用预分配缓冲区接收 seg_raw，避免每帧数百 KB 的堆分配
    ToFloatVectorInto(
        engine.outputs[static_cast<size_t>(engine.seg_idx)],
        engine.out_attrs[static_cast<size_t>(engine.seg_idx)],
        engine.seg_raw_buf_);
    const std::vector<float>& seg_raw = engine.seg_raw_buf_;

    const TensorShape3D& shape = engine.seg_shape;
    if (static_cast<int64_t>(shape.channels) * shape.height * shape.width != static_cast<int64_t>(seg_raw.size())) {
      throw std::runtime_error("Seg output tensor size does not match parsed shape");
    }

    // 复用预分配缓冲区：UNet 模型固定输入尺寸，仅首次帧分配，后续帧零开销
    // 逐像素循环会全覆盖写入，无需 cv::Scalar(0) 初始化
    cv::Mat& class_map_small = engine.class_map_buf_;
    cv::Mat& score_map_small = engine.score_map_buf_;
    if (class_map_small.empty()) {
        class_map_small.create(shape.height, shape.width, CV_16UC1);
        score_map_small.create(shape.height, shape.width, CV_32FC1);
    }

    const int foreground_class_id = 1;
    if (opt.background_class_id == foreground_class_id) {
      throw std::runtime_error("background_class_id cannot be 1 in fixed binary decode mode");
    }

    // Pass 1：小图逐像素 Sigmoid + 分类 + 统计（一次遍历完成）
    int foreground_count_small = 0;
    double foreground_score_sum_small = 0.0;
    for (int y = 0; y < shape.height; ++y) {
      uint16_t* class_row = class_map_small.ptr<uint16_t>(y);
      float* score_row = score_map_small.ptr<float>(y);
      for (int x = 0; x < shape.width; ++x) {
        const size_t pixel_idx = static_cast<size_t>(y * shape.width + x);
        const float prob = sigmoid_lut::eval(seg_raw[pixel_idx]);
        const int class_id = (prob >= opt.mask_threshold) ? 1 : opt.background_class_id;
        const float score = (class_id == opt.background_class_id) ? (1.0f - prob) : prob;

        class_row[x] = static_cast<uint16_t>(std::max(0, std::min(65535, class_id)));
        score_row[x] = score;

        if (class_id == foreground_class_id) {
          ++foreground_count_small;
          foreground_score_sum_small += static_cast<double>(score);
        }
      }
    }

    cv::resize(class_map_small, result.class_map, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_NEAREST);

    // 直接用小图统计值计算，省去大图 Pass 2 遍历（foreground_ratio 精确不变，
    // mean_score 仅交界边缘有 <0.5% 误差，pixel_count 为近似值仅供日志）
    const int total_pixels_small = std::max(1, shape.height * shape.width);
    const float scale = static_cast<float>(orig_w * orig_h) / static_cast<float>(total_pixels_small);

    const float foreground_ratio = static_cast<float>(foreground_count_small) / static_cast<float>(total_pixels_small);
    const int foreground_count_approx = static_cast<int>(static_cast<float>(foreground_count_small) * scale + 0.5f);

    result.classes.clear();
    if (foreground_ratio >= opt.min_mask_ratio) {
      ClassMaskResult cls;
      cls.class_id = foreground_class_id;
      cls.class_name = ClassNameOf(foreground_class_id, labels);
      cls.pixel_count = foreground_count_approx;
      cls.pixel_ratio = foreground_ratio;
      cls.mean_score = (foreground_count_small > 0)
          ? static_cast<float>(foreground_score_sum_small / static_cast<double>(foreground_count_small))
          : 0.0f;

      if (opt.enable_mask && opt.max_masks_per_frame != 0) {
        // 在小图上做 compare（典型 160×120=19K 像素 vs 原图 640×480=307K 像素），
        // 然后 resize mask 到原图尺寸，下游 decisionWorker 无感知
        cv::Mat mask_small;
        cv::compare(class_map_small, foreground_class_id, mask_small, cv::CMP_EQ);
        cv::resize(mask_small, cls.mask, cv::Size(orig_w, orig_h), 0, 0, cv::INTER_NEAREST);
      }
      result.classes.push_back(std::move(cls));
    }
  } catch (...) {
    rknn_outputs_release(
        engine.ctx,
        static_cast<uint32_t>(engine.outputs.size()),
        engine.outputs.data());
    throw;
  }

  rknn_outputs_release(
      engine.ctx,
      static_cast<uint32_t>(engine.outputs.size()),
      engine.outputs.data());

  return result;
}

}  // namespace

class UnetSegPool::Impl {
 public:
  struct Task { 
    uint64_t seq = 0;
    std::shared_ptr<cv::Mat> image;   // shared_ptr：多池共享同一图像数据，零拷贝分发（worker 只读）
  };

  void InitInternal(const std::string& model_path, const std::string& label_path, const Options& options) {
    std::lock_guard<std::mutex> lk(mu_tasks_);
    if (initialized_.load(std::memory_order_acquire)) {
      throw std::runtime_error("Already initialized");
    }
    if (options.worker_count <= 0) {
      throw std::runtime_error("worker_count must be > 0");
    }
    if (options.max_pending == 0 || options.max_result_cache == 0) {
      throw std::runtime_error("max_pending/max_result_cache must be > 0");
    }
    options_ = options;
    labels_ = LoadLabels(label_path);
    model_data_ = LoadBinaryFile(model_path);

    const std::vector<rknn_core_mask> worker_masks =
      BuildWorkerCoreMasks(static_cast<size_t>(options_.worker_count), options_.core_ids);
    const bool apply_core_mask = !options_.core_ids.empty();

    stop_.store(false, std::memory_order_release);
    fatal_error_.clear();

    workers_.reserve(static_cast<size_t>(options_.worker_count));
    engines_.reserve(static_cast<size_t>(options_.worker_count));
    for (int i = 0; i < options_.worker_count; ++i) {
      engines_.push_back(
          CreateWorkerEngine(model_data_, worker_masks[static_cast<size_t>(i)], apply_core_mask,
                             options_.want_float_output ? 1 : 0));
    }

    for (int i = 0; i < options_.worker_count; ++i) {
      workers_.emplace_back([this, i]() { WorkerLoop(i); });
    }

    initialized_.store(true, std::memory_order_release);
  }

  bool IsInitialized() {
    // atomic 直接读取，无需加锁
    return initialized_.load(std::memory_order_acquire);
  }

  bool PutTask(Task&& task) {
    std::lock_guard<std::mutex> lk(mu_tasks_);
    if (!initialized_.load(std::memory_order_acquire)) {
      return false;
    }

    // 任务 seq 由调用方（摄像头读取线程）传入，推理池内部不再自增
    while (tasks_.size() >= options_.max_pending) {
      tasks_.pop_front();
    }

    tasks_.push_back(std::move(task));
    cv_task_.notify_one();
    return true;
  }

  bool Put(uint64_t id, cv::Mat&& image) {
    // move 语义：包装为 shared_ptr 后走共享路径（零拷贝）
    return Put(id, std::make_shared<cv::Mat>(std::move(image)));
  }

  bool Put(uint64_t id, const std::shared_ptr<cv::Mat>& image) {
    if (!image || image->empty()) {
      throw std::runtime_error("put image is empty");
    }

    Task task;
    task.seq = id;
    task.image = image;
    return PutTask(std::move(task));
  }

  bool Get(InferResult& result, int timeout_ms) {
    std::unique_lock<std::mutex> lk(mu_completed_);
    if (!initialized_.load(std::memory_order_acquire)) {
      return false; 
    }

    if (!fatal_error_.empty()) {
      throw std::runtime_error(fatal_error_);
    }

    auto has_next = [this]() { return !fatal_error_.empty() || !completed_.empty() || stop_.load(std::memory_order_acquire); };

    if (timeout_ms < 0) {
      cv_result_.wait(lk, has_next);
    } else {
      if (!cv_result_.wait_for(lk, std::chrono::milliseconds(timeout_ms), has_next)) {
        return false;
      }
    }

    if (completed_.empty()) {
      return false;
    }

    if (options_.return_latest_result) {
      auto it = std::prev(completed_.end());
      result = std::move(it->second);
      completed_.clear();
    } else {
      auto it = completed_.begin();
      result = std::move(it->second);
      completed_.erase(it);
    }

    return true;
  }

  void Shutdown() {
    // 1) 快速退出检查（atomic，无锁）
    if (!initialized_.load(std::memory_order_acquire)) {
        return;
    }

    // 2) 设置停止标志（atomic），唤醒所有等待者
    stop_.store(true, std::memory_order_release);
    cv_task_.notify_all();
    cv_result_.notify_all();

    // 3) join workers（worker 看到 stop_ 为 true 后退出）
    for (auto& th : workers_) {
        if (th.joinable()) {
            th.join();
        }
    }
    workers_.clear();

    // 4) 销毁 RKNN 引擎（worker 已退出，无并发访问）
    for (auto& e : engines_) {
        if (e.ctx != 0) {
            rknn_destroy(e.ctx);
            e.ctx = 0;
        }
    }
    engines_.clear();

    // 5) 清空容器（worker 已退出，无需加锁）
    tasks_.clear();
    completed_.clear();
    fatal_error_.clear();
    initialized_.store(false, std::memory_order_release);
  }

 private:
  void WorkerLoop(int worker_idx) {
    WorkerEngine& engine = engines_[static_cast<size_t>(worker_idx)];

    for (;;) {
      Task task;
      {
        // 阶段 1：取任务 —— 只锁 tasks 侧，不影响其他 worker 存结果和 consumer 取结果
        std::unique_lock<std::mutex> lk(mu_tasks_);
        cv_task_.wait(lk, [this]() {
            return stop_.load(std::memory_order_acquire) || !tasks_.empty();
        });
        if (stop_.load(std::memory_order_acquire) && tasks_.empty()) {
            return;
        }
        if (tasks_.empty()) {
            continue;
        }
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }

      // 推理（无锁，最耗时部分）
      // 期间不持有任何锁，producer 可同时 PutTask，其他 worker 可同时推理
      InferResult out;
      bool ok = true;
      std::string err;
      try {
        out = InferOne(engine, task.image, labels_, options_, task.seq);
      } catch (const std::exception& e) {
        ok = false;
        err = e.what();
      }

      {
        // 阶段 2：存结果 —— 只锁 completed 侧，不影响 producer PutTask 和其他 worker 取任务
        std::lock_guard<std::mutex> lk(mu_completed_);
        if (!ok) {
            // 推理失败：记录错误并通知所有等待者退出
            fatal_error_ = "Worker inference failed: " + err;
            stop_.store(true, std::memory_order_release);
            cv_task_.notify_all();
            cv_result_.notify_all();
            return;
        }

        while (completed_.size() >= options_.max_result_cache) {
            completed_.erase(completed_.begin());
        }
        completed_[task.seq] = std::move(out);
      }
      cv_result_.notify_all();  // 无需持锁通知，减少锁竞争
    }
  }

  Options options_;
  std::vector<std::string> labels_;
  std::vector<uint8_t> model_data_;

  std::vector<WorkerEngine> engines_;
  std::vector<std::thread> workers_;

  std::deque<Task> tasks_;
  std::map<uint64_t, InferResult> completed_;

  // 拆分为两把独立锁：tasks 侧和 completed 侧无共同临界区，拆分后 producer/consumer/worker 不再互斥阻塞
  std::mutex mu_tasks_;               // 保护 tasks_
  std::mutex mu_completed_;            // 保护 completed_ + fatal_error_
  std::condition_variable cv_task_;    // tasks 侧 → 唤醒 worker
  std::condition_variable cv_result_;  // completed 侧 → 唤醒 consumer

  // 跨锁状态标志改用 atomic，避免两把锁都需要感知时的死锁风险
  std::atomic<bool> stop_{false};
  std::atomic<bool> initialized_{false};
  std::string fatal_error_;  // 仅被 mu_completed_ 保护
};

UnetSegPool::UnetSegPool() : impl_(new Impl()) {}

UnetSegPool::~UnetSegPool() {
  impl_->Shutdown(); 
}

void UnetSegPool::init(const std::string& model_path, const std::string& label_path) {
  Options options;
  impl_->InitInternal(model_path, label_path, options);
}

void UnetSegPool::init(
    const std::string& model_path,
    const std::string& label_path,
    const Options& options) {
  impl_->InitInternal(model_path, label_path, options);
}

bool UnetSegPool::isInitialized() const {
  return impl_->IsInitialized();
}

bool UnetSegPool::put(uint64_t id, cv::Mat&& image) {
  return impl_->Put(id, std::move(image));
}

bool UnetSegPool::put(uint64_t id, const std::shared_ptr<cv::Mat>& image) {
  return impl_->Put(id, image);
}

bool UnetSegPool::get(InferResult& result, int timeout_ms) {
  return impl_->Get(result, timeout_ms);
}

void UnetSegPool::draw(const InferResult& result, cv::Mat& target) {
  DrawClasses(result.classes, target);
}

}  // namespace unet_seg
