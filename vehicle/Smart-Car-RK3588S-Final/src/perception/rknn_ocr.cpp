/**
 * @file rknn_ocr.cpp
 * @brief PaddleOCR RKNN 推理引擎实现
 *
 * 封装两阶段 OCR 管线，基于从 doc/rk_test_ocr/infer.cpp 移植的预处理/后处理逻辑。
 *
 * 管线流程：
 *   Stage 1（检测）: 原图 → 缩放+填充+归一化 → det.rknn 推理
 *                   → 阈值二值化 → findContours → minAreaRect → 四点框
 *   Stage 2（识别）: 逐框透视裁剪 → 缩放+填充+归一化 → rec.rknn 推理
 *                   → CTC 贪心解码 → 拼接文字
 *
 * 设计决策：
 *   - 同步调用（无内部线程池），适合按需触发的偶发场景。
 *   - 每个 RKNN 上下文独占一个 NPU 核心（det / rec 分开）。
 *   - 输出张量形状在 init 时查询并缓存，避免硬编码。
 *   - 遵循 RAII：OcrEngine 析构时自动释放 NPU 资源。
 */

#include "rknn_ocr.hpp"

#include <algorithm>
#include <cstring>
#include <ctime>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <sys/stat.h>
#include <vector>

#include <rknn_api.h>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

namespace ocr {
namespace {

// ============================================================
// 轻量日志宏
// ============================================================
#define OCR_LOG(msg)  std::cout << "[OCR] " << msg << std::endl
#define OCR_ERR(msg)  std::cerr << "[OCR][ERROR] " << msg << std::endl

// ============================================================
// 内部数据结构
// ============================================================

/**
 * @brief 四点检测框（原图坐标系）
 */
struct DetBox {
    float pts[4][2];  // 顺时针或逆时针四点
};

/**
 * @brief 单个 RKNN 模型上下文（det 或 rec 分别持有一个）
 *
 * 封装 rknn_init → rknn_query（输入/输出属性） → 推理 → rknn_destroy 生命周期。
 * 输出使用预分配缓冲区（is_prealloc=1），NPU 直接写入，无需 memcpy。
 */
struct ModelCtx {
    rknn_context ctx = 0;

    // ---- 输入属性 ----
    int input_w = 0;
    int input_h = 0;
    int input_c = 0;
    rknn_tensor_type   input_type   = RKNN_TENSOR_UINT8;
    rknn_tensor_format input_fmt    = RKNN_TENSOR_NHWC;
    size_t             input_size   = 0;   // 单次推理输入字节数

    // ---- 输出属性（仅支持单输出张量的模型） ----
    int    output_h        = 0;
    int    output_w        = 0;
    int    output_c        = 0;
    size_t output_n_elems  = 0;   // 输出张量总元素数
    size_t output_n_bytes  = 0;   // 输出张量总字节数（FP32 推理）

    // ---- 预分配输出（is_prealloc=1，NPU 直接写入，无 memcpy） ----
    rknn_output out_attrib_;  // 持久化输出属性，帧间复用，buf 指向 OcrEngine::Impl 的输出缓冲区

    /**
     * @brief 加载 RKNN 模型并初始化 NPU 上下文
     *
     * @param modelPath  模型文件路径
     * @param coreMask   NPU 核心掩码（RKNN_NPU_CORE_0 / _1 / _2）
     * @return true 成功
     */
    bool load(const std::string& modelPath, rknn_core_mask coreMask) {
        // ---- 1. 将模型文件读入内存 ----
        FILE* fp = fopen(modelPath.c_str(), "rb");
        if (!fp) {
            OCR_ERR("无法打开模型: " << modelPath);
            return false;
        }
        fseek(fp, 0, SEEK_END);
        size_t size = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        std::vector<unsigned char> modelData(size);
        if (fread(modelData.data(), 1, size, fp) != size) {
            OCR_ERR("读取模型数据失败: " << modelPath);
            fclose(fp);
            return false;
        }
        fclose(fp);

        // ---- 2. 初始化 RKNN 上下文 ----
        int ret = rknn_init(&ctx, modelData.data(), size, 0, nullptr);
        if (ret < 0) {
            OCR_ERR("rknn_init 失败: " << modelPath << " ret=" << ret);
            return false;
        }

        // ---- 3. 设置 NPU 核心 ----
        ret = rknn_set_core_mask(ctx, coreMask);
        if (ret < 0) {
            OCR_ERR("rknn_set_core_mask 失败 ret=" << ret);
        }

        // ---- 4. 查询输入/输出信息 ----
        rknn_input_output_num ioNum;
        ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &ioNum, sizeof(ioNum));
        if (ret < 0) {
            OCR_ERR("获取 IO 数量失败 ret=" << ret);
            return false;
        }

        // 输入属性
        rknn_tensor_attr inputAttr;
        memset(&inputAttr, 0, sizeof(inputAttr));
        inputAttr.index = 0;
        ret = rknn_query(ctx, RKNN_QUERY_INPUT_ATTR, &inputAttr, sizeof(inputAttr));
        if (ret < 0) {
            OCR_ERR("获取输入属性失败 ret=" << ret);
            return false;
        }

        input_type = inputAttr.type;
        input_fmt  = inputAttr.fmt;

        // ---- 根据模型实际数据格式解析 C/H/W ----
        // det / rec 两个 PaddleOCR 模型均为 NHWC 格式（dims=[1,H,W,3]），
        // 但此处不硬编码格式假设，统一按 fmt 字段分发解析。
        if (input_fmt == RKNN_TENSOR_NHWC) {
            // NHWC: dims = [N, H, W, C]（n_dims=4）或 [H, W, C]（n_dims=3）
            if (inputAttr.n_dims == 4) {
                input_h = inputAttr.dims[1];
                input_w = inputAttr.dims[2];
                input_c = inputAttr.dims[3];
            } else {  // n_dims == 3
                input_h = inputAttr.dims[0];
                input_w = inputAttr.dims[1];
                input_c = inputAttr.dims[2];
            }
        } else {
            // NCHW（默认）: dims = [C, H, W]（n_dims=3）或 [N, C, H, W]（n_dims=4）
            if (inputAttr.n_dims == 4) {
                input_c = inputAttr.dims[1];
                input_h = inputAttr.dims[2];
                input_w = inputAttr.dims[3];
            } else {  // n_dims == 3
                input_c = inputAttr.dims[0];
                input_h = inputAttr.dims[1];
                input_w = inputAttr.dims[2];
            }
        }
        input_size = input_w * input_h * input_c * sizeof(float);  // 统一 FP32 输入

        // 输出属性
        rknn_tensor_attr outputAttr;
        memset(&outputAttr, 0, sizeof(outputAttr));
        outputAttr.index = 0;
        ret = rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &outputAttr, sizeof(outputAttr));
        if (ret < 0) {
            OCR_ERR("获取输出属性失败 ret=" << ret);
            return false;
        }

        // det 模型输出: [1, 1, size, size]  (1×1×H×W)
        // rec 模型输出: [1, seq_len, num_classes] (1×80×6625)
        const uint32_t ndim = outputAttr.n_dims;
        if (ndim >= 1) output_c = outputAttr.dims[0];  // 最外层通常为 1（batch）
        if (ndim >= 2) output_h = outputAttr.dims[1];  // det: size,  rec: seq_len
        if (ndim >= 3) output_w = outputAttr.dims[2];  // det: size,  rec: num_classes
        if (ndim == 4) {
            // det 实际形状: [1, 1, size, size]，dims[1] 才是 H
            output_h = outputAttr.dims[2];
            output_w = outputAttr.dims[3];
        }

        output_n_elems = 1;
        for (uint32_t i = 0; i < ndim; ++i) {
            output_n_elems *= outputAttr.dims[i];
        }
        output_n_bytes = output_n_elems * sizeof(float);

        return true;
    }

    /**
     * @brief 执行一次 RKNN 推理（输出由预分配缓冲区承载，无额外拷贝）
     *
     * 输出通过 out_attrib_（is_prealloc=1）直接写入调用方预分配的缓冲区，
     * 无需 memcpy，消除 NPU→CPU 的数据搬运开销。
     *
     * @param inputData  输入数据（FP32 NHWC 格式，大小 = input_size）
     * @return true 成功
     */
    bool infer(const float* inputData) {
        // ---- 设置输入 ----
        rknn_input inputs[1];
        memset(inputs, 0, sizeof(inputs));
        inputs[0].index        = 0;
        inputs[0].type         = RKNN_TENSOR_FLOAT32;
        inputs[0].fmt          = RKNN_TENSOR_NHWC;  // PaddleOCR 模型归一化仅支持 NHWC src layout
        inputs[0].size         = input_size;
        inputs[0].buf          = const_cast<float*>(inputData);
        inputs[0].pass_through = 0;

        int ret = rknn_inputs_set(ctx, 1, inputs);
        if (ret < 0) {
            OCR_ERR("设置输入失败 ret=" << ret);
            return false;
        }

        // ---- 执行推理 ----
        ret = rknn_run(ctx, nullptr);
        if (ret < 0) {
            OCR_ERR("推理失败 ret=" << ret);
            return false;
        }

        // ---- 获取输出（is_prealloc=1，NPU 直接写入预分配缓冲区，无需 memcpy / memset） ----
        ret = rknn_outputs_get(ctx, 1, &out_attrib_, nullptr);
        if (ret < 0) {
            OCR_ERR("获取输出失败 ret=" << ret);
            return false;
        }
        return true;
    }

    ~ModelCtx() {
        if (ctx) {
            rknn_destroy(ctx);
            ctx = 0;
        }
    }
};

}  // namespace (anonymous)

// ============================================================
// OcrEngine::Impl — PIMPL 内部实现
// ============================================================

class OcrEngine::Impl {
 public:
    // ---- 模型 / 配置 ----
    Config cfg_;
    ModelCtx detModel_;
    ModelCtx recModel_;

    // ---- 识别字典 ----
    // dict_[0] = "blank" (CTC 空白标记)
    // dict_[1..N-2] = 从 ppocr_keys_v1.txt 加载的字符
    // dict_[N-1] = " " (空格占位符)
    std::vector<std::string> dict_;

    // ---- 推理缓冲区（按需分配，避免每次 recognize 重复 new/delete） ----
    std::vector<float> detInputBuf_;    // det 输入
    std::vector<float> detOutputBuf_;   // det 输出
    std::vector<float> recInputBuf_;    // rec 输入
    std::vector<float> recOutputBuf_;   // rec 输出

    // ---- 预处理临时 Mat（帧间复用，消除每帧分配抖动） ----
    cv::Mat detResized_;   // det 缩放中间结果
    cv::Mat detPadded_;    // det 填充中间结果
    cv::Mat recResized_;   // rec 缩放中间结果
    cv::Mat recPadded_;    // rec 填充中间结果

    bool initialized_ = false;

    // ============================================================
    // 初始化
    // ============================================================

    bool init(const Config& cfg) {
        cfg_ = cfg;

        // ---- 1. 加载检测模型 ----
        rknn_core_mask detCoreMask;
        switch (cfg_.detCore) {
            case 0:  detCoreMask = RKNN_NPU_CORE_0; break;
            case 1:  detCoreMask = RKNN_NPU_CORE_1; break;
            case 2:  detCoreMask = RKNN_NPU_CORE_2; break;
            default: detCoreMask = RKNN_NPU_CORE_AUTO; break;
        }

        if (!detModel_.load(cfg_.detModelPath, detCoreMask)) {
            OCR_ERR("加载检测模型失败");
            return false;
        }

        // ---- 2. 加载识别模型 ----
        rknn_core_mask recCoreMask;
        switch (cfg_.recCore) {
            case 0:  recCoreMask = RKNN_NPU_CORE_0; break;
            case 1:  recCoreMask = RKNN_NPU_CORE_1; break;
            case 2:  recCoreMask = RKNN_NPU_CORE_2; break;
            default: recCoreMask = RKNN_NPU_CORE_AUTO; break;
        }

        if (!recModel_.load(cfg_.recModelPath, recCoreMask)) {
            OCR_ERR("加载识别模型失败");
            return false;
        }

        // ---- 3. 加载字符字典 ----
        if (!loadDict(cfg_.dictPath)) {
            OCR_ERR("加载字符字典失败");
            return false;
        }

        // ---- 4. 预分配推理缓冲区 ----
        // det 输入: inputSize × inputSize × 3
        detInputBuf_.resize(detModel_.input_h * detModel_.input_w * detModel_.input_c);
        // det 输出: 按查询到的形状分配
        detOutputBuf_.resize(detModel_.output_n_elems);

        // rec 输入: recInputH × recInputW × 3
        recInputBuf_.resize(recModel_.input_h * recModel_.input_w * recModel_.input_c);
        // rec 输出: 按查询到的形状分配
        recOutputBuf_.resize(recModel_.output_n_elems);

        // ---- 5. 配置预分配输出属性（is_prealloc=1，NPU 直接写入输出缓冲区，无 memcpy） ----
        // det 输出
        memset(&detModel_.out_attrib_, 0, sizeof(detModel_.out_attrib_));
        detModel_.out_attrib_.index       = 0;
        detModel_.out_attrib_.want_float  = 1;
        detModel_.out_attrib_.buf         = detOutputBuf_.data();
        detModel_.out_attrib_.size        = static_cast<uint32_t>(detOutputBuf_.size() * sizeof(float));
        detModel_.out_attrib_.is_prealloc = 1;

        // rec 输出
        memset(&recModel_.out_attrib_, 0, sizeof(recModel_.out_attrib_));
        recModel_.out_attrib_.index       = 0;
        recModel_.out_attrib_.want_float  = 1;
        recModel_.out_attrib_.buf         = recOutputBuf_.data();
        recModel_.out_attrib_.size        = static_cast<uint32_t>(recOutputBuf_.size() * sizeof(float));
        recModel_.out_attrib_.is_prealloc = 1;

        initialized_ = true;
        OCR_LOG("OCR 引擎初始化完成");
        OCR_LOG("  检测模型: " << cfg_.detModelPath
                << " (输入 " << detModel_.input_w << "x" << detModel_.input_h
                << "x" << detModel_.input_c
                << ", fmt=" << (detModel_.input_fmt == RKNN_TENSOR_NHWC ? "NHWC" : "NCHW") << ")");
        OCR_LOG("  识别模型: " << cfg_.recModelPath
                << " (输入 " << recModel_.input_w << "x" << recModel_.input_h
                << "x" << recModel_.input_c
                << ", fmt=" << (recModel_.input_fmt == RKNN_TENSOR_NHWC ? "NHWC" : "NCHW") << ")");
        OCR_LOG("  字典条目: " << dict_.size());

        return true;
    }

    bool isInitialized() const { return initialized_; }

    // ============================================================
    // 对外核心接口：完整 OCR 管线
    // ============================================================

    std::vector<OcrTextBox> recognize(const cv::Mat& image) {
        std::vector<OcrTextBox> results;

        if (!initialized_ || image.empty()) {
            return results;
        }

        // ---- 预处理：HSV S 通道提取白字、去除蓝底 ----
        cv::Mat processed;
        cv::Mat sMask;  // S 通道蒙版（供调试保存）
        if (cfg_.preprocessEnable) {
            processed = preprocessSignImage(image, &sMask);
        }
        const cv::Mat& inputImage = cfg_.preprocessEnable ? processed : image;

        // ---- 调试：保存预处理中间产物（S通道蒙版 + 预处理结果 + 放大效果） ----
        if (cfg_.debugVisualize && cfg_.preprocessEnable
            && !cfg_.debugOutputDir.empty() && !image.empty()) {
            std::time_t now = std::time(nullptr);
            char ts[32];
            std::strftime(ts, sizeof(ts), "%m%d_%H%M%S", std::localtime(&now));
            const std::string prefix = cfg_.debugOutputDir + "/ocr_pre_";
            cv::imwrite(prefix + "smask_"     + ts + ".png", sMask);
            cv::imwrite(prefix + "processed_" + ts + ".png", processed);
            const int detSize = detModel_.input_w;
            cv::Mat upscaled;
            cv::resize(processed, upscaled, cv::Size(detSize, detSize),
                       0, 0, cv::INTER_CUBIC);
            cv::imwrite(prefix + "upscaled_" + ts + ".png", upscaled);
            OCR_LOG("预处理调试图像已保存: " << prefix << "smask/processed/upscaled_"
                    << ts << ".png");
        }

        // ---- Stage 1: 文字检测 ----
        float ratio = detPreprocess(inputImage);
        if (!detModel_.infer(detInputBuf_.data())) {
            OCR_ERR("Stage1 检测推理失败，跳过本帧");
            return results;
        }
        std::vector<DetBox> boxes = detPostprocess(inputImage.rows, inputImage.cols, ratio);

        if (boxes.empty()) {
            OCR_LOG("Stage1 检测: 未检测到文字区域");
            return results;
        }

        // ---- 按 Y 坐标从上到下排序（阅读顺序） ----
        std::sort(boxes.begin(), boxes.end(), [](const DetBox& a, const DetBox& b) {
            float ya = (a.pts[0][1] + a.pts[2][1]) * 0.5f;
            float yb = (b.pts[0][1] + b.pts[2][1]) * 0.5f;
            return ya < yb;
        });

        // ---- 检测框外扩（从中心等比放大，给 rec 更多上下文） ----
        if (cfg_.detBoxExpand > 0.0f) {
            expandDetBoxes(boxes, cfg_.detBoxExpand,
                           inputImage.cols, inputImage.rows);
        }

        // ---- Stage 2: 逐框文字识别 ----
        for (size_t bi = 0; bi < boxes.size(); ++bi) {
            const auto& box = boxes[bi];
            cv::Mat crop = cropImage(inputImage, box);
            if (crop.empty()) {
                OCR_LOG("Stage2 裁剪: 框#" << bi << " 裁剪结果为空，跳过");
                continue;
            }

            recPreprocess(crop);
            if (!recModel_.infer(recInputBuf_.data())) {
                OCR_ERR("Stage2 识别推理失败，框#" << bi << " 跳过");
                continue;
            }
            std::string text = recPostprocess();

            if (!text.empty()) {
                OcrTextBox tb;
                tb.text = text;
                memcpy(tb.pts, box.pts, sizeof(tb.pts));
                results.push_back(tb);
            } else {
                // 输出诊断信息：框尺寸 + rec 输出最大置信度
                float maxConf = 0.0f;
                const int seqLen = recModel_.output_h;
                const int numClasses = recModel_.output_w;
                for (int t = 0; t < seqLen; ++t) {
                    for (int c = 1; c < numClasses; ++c) {
                        float val = recOutputBuf_[t * numClasses + c];
                        if (val > maxConf) maxConf = val;
                    }
                }
                OCR_LOG("Stage2 识别: 框#" << bi
                        << " 未识别到文字 (尺寸≈" << crop.cols << "x" << crop.rows
                        << ", maxConf=" << maxConf << ")");
            }
        }

        // ---- 调试可视化：绘制所有检测框 + 识别文字，保存到 output/ ----
        if (cfg_.debugVisualize && !cfg_.debugOutputDir.empty() && !image.empty()) {
            drawDebugVisualization(image, boxes, results);
        }

        return results;
    }

    void release() {
        initialized_ = false;
        // ModelCtx 析构时自动调用 rknn_destroy
    }

 private:
    // ============================================================
    // 字符字典加载
    // ============================================================

    /**
     * @brief 从 ppocr_keys_v1.txt 加载识别字符字典
     *
     * 字典格式:
     *   - 首元素 "blank" 对应 CTC 空白标记（输出类别 0）
     *   - 逐行读取字符，每行一个（如 "0", "A", "中"）
     *   - 末尾追加 " " 空格占位符（匹配模型输出类别数）
     *
     * @param path  字典文件路径
     * @return true 成功
     */
    bool loadDict(const std::string& path) {
        dict_.clear();
        dict_.push_back("blank");  // 类别 0 = CTC blank

        std::ifstream f(path);
        if (!f.is_open()) {
            OCR_ERR("无法打开字典: " << path);
            return false;
        }

        std::string line;
        while (std::getline(f, line)) {
            if (!line.empty()) {
                dict_.push_back(line);
            }
        }

        // 追加空格占位符（PP-OCR 字典尾部惯例）
        dict_.push_back(" ");

        return true;
    }

    // ============================================================
    // 路牌图像预处理（提取白字、去除蓝底）
    // ============================================================

    /**
     * @brief HSV S 通道颜色过滤：提取白字、去除蓝底
     *
     * 核心思路：白字和蓝底的区别是【颜色】而非【亮度】。
     * HSV 的 S（饱和度）通道天然分离二者且与亮度无关：
     *   - 白色：S ≈ 0（消色差，无色彩成分）
     *   - 蓝色：S >> 60（纯色，饱和度高）
     * 因此 S 通道一刀切即可在任意光照下正确分割。
     *
     * 处理流程：
     *   1. BGR → HSV
     *   2. 提取 S 通道 → GaussianBlur 平滑
     *   3. inRange(S < sMax) → 二值蒙版
     *   4. 蒙版应用到原图 BGR → 白字保留，其余变黑
     *
     * 为何放弃二值化/CLAHE/Otsu：
     *   低分辨率（~60×20）极暗场景下灰度直方图呈单峰，
     *   Otsu 无法找到分割点一刀切全黑。CLAHE 虽然能部分
     *   拉伸但参数敏感且效果不稳定。S 通道一刀切简单直接，
     *   物理上白和蓝的饱和度差异不随亮度变化。
     *
     * @param bgr  输入图像（BGR 格式，尺寸不变）
     * @param outMask  可选，输出 S 通道蒙版（255=白字，0=非白字）
     * @return 预处理后的 BGR 图像（白字保留，其余变黑，尺寸不变）
     */
    cv::Mat preprocessSignImage(const cv::Mat& bgr, cv::Mat* outMask = nullptr) {
        // ---- 1. BGR → HSV ----
        cv::Mat hsv;
        cv::cvtColor(bgr, hsv, cv::COLOR_BGR2HSV);

        // ---- 2. 提取 S 通道（饱和度，0~255） ----
        // OpenCV HSV: H∈[0,179], S∈[0,255], V∈[0,255]
        std::vector<cv::Mat> channels;
        cv::split(hsv, channels);
        cv::Mat& sChannel = channels[1];  // S 通道

        // ---- 3. S 通道高斯模糊（去椒盐噪点、平滑蒙版边缘） ----
        if (cfg_.preprocessBlurSize > 0) {
            cv::GaussianBlur(sChannel, sChannel,
                cv::Size(cfg_.preprocessBlurSize, cfg_.preprocessBlurSize), 0);
        }

        // ---- 4. S < sMax → 白色蒙版 ----
        // 白色像素 S 接近 0，蓝色 S > 100，取 60 为安全分界线。
        // 使用 THRESH_BINARY_INV 因为我们要 S<=sMax 的像素为 255（inRange 更直读）。
        cv::Mat mask;
        cv::threshold(sChannel, mask, cfg_.preprocessSMax, 255,
                      cv::THRESH_BINARY_INV);

        // ---- 5. 蒙版应用到原图 ----
        cv::Mat result;
        bgr.copyTo(result, mask);
        // 不满足蒙版的像素自动变为 (0,0,0) 黑色

        // 输出蒙版（供调试保存）
        if (outMask) {
            *outMask = mask;
        }
        return result;
    }

    // ============================================================
    // Stage 1 — 检测预处理 / 后处理
    // ============================================================

    /**
     * @brief 检测模型预处理：等比例缩放 + 零填充 + BGR→RGB+FP32+归一化（单遍融合）
     *
     * 将 BGR(UINT8)→RGB(FP32) 通道交换、类型转换、归一化三步融合为一次遍历，
     * 直接写入 detInputBuf_，消除中间 rgb Mat 分配和 memcpy。
     * 临时 Mat（detResized_/detPadded_）帧间复用，仅尺寸变化时重新分配。
     *
     * @param image  输入 BGR 图片
     * @return 缩放比例（原图→模型输入）
     */
    float detPreprocess(const cv::Mat& image) {
        const int size = detModel_.input_w;  // 检测模型宽=高

        // ---- 1. 计算等比例缩放尺寸 ----
        float ratio = static_cast<float>(size) / std::max(image.cols, image.rows);
        int newW = static_cast<int>(image.cols * ratio);
        int newH = static_cast<int>(image.rows * ratio);

        // ---- 2. 缩放（帧间复用 detResized_，尺寸不变时不重新分配） ----
        cv::resize(image, detResized_, cv::Size(newW, newH), 0, 0, cv::INTER_CUBIC);

        // ---- 3. 右下侧零填充到 size×size（帧间复用 detPadded_） ----
        cv::copyMakeBorder(detResized_, detPadded_, 0, size - newH, 0, size - newW,
                          cv::BORDER_CONSTANT, cv::Scalar(0, 0, 0));

        // ---- 4. BGR(UINT8) → RGB(FP32) + 归一化 → detInputBuf_（单遍融合，直接写入） ----
        const uint8_t* src = detPadded_.ptr<uint8_t>(0);
        const float meanR = cfg_.detMean[0], meanG = cfg_.detMean[1], meanB = cfg_.detMean[2];
        const float stdR  = cfg_.detStd[0],  stdG  = cfg_.detStd[1],  stdB  = cfg_.detStd[2];
        const int n = size * size;
        for (int i = 0; i < n; ++i) {
            // NHWC 交错布局：R, G, B
            // OpenCV BGR → RGB: src[i*3+2]=R, src[i*3+1]=G, src[i*3+0]=B
            detInputBuf_[i * 3 + 0] = (static_cast<float>(src[i * 3 + 2]) - meanR) / stdR;
            detInputBuf_[i * 3 + 1] = (static_cast<float>(src[i * 3 + 1]) - meanG) / stdG;
            detInputBuf_[i * 3 + 2] = (static_cast<float>(src[i * 3 + 0]) - meanB) / stdB;
        }

        return ratio;
    }

    /**
     * @brief 检测模型后处理：阈值二值化 → 轮廓提取 → 旋转矩形 → 四点坐标
     *
     * @param imgH   原图高度
     * @param imgW   原图宽度
     * @param ratio  缩放比例（detPreprocess 返回值）
     * @return 四点检测框列表（坐标已还原到原图空间）
     */
    std::vector<DetBox> detPostprocess(int imgH, int imgW, float ratio) {
        std::vector<DetBox> boxes;

        const int size = detModel_.input_w;

        // ---- 1. 阈值二值化（输出为 FP32 单通道概率图） ----
        cv::Mat pred(size, size, CV_32F, detOutputBuf_.data());
        cv::Mat binary;
        cv::threshold(pred, binary, cfg_.detThresh, 255, cv::THRESH_BINARY);
        binary.convertTo(binary, CV_8U);

        // ---- 2. 轮廓提取（仅外部轮廓） ----
        std::vector<std::vector<cv::Point>> contours;
        cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

        // ---- 3. 轮廓 → 最小外接旋转矩形 → 四点坐标 ----
        for (const auto& cnt : contours) {
            // 面积过滤
            if (cv::contourArea(cnt) < static_cast<double>(cfg_.detMinArea)) {
                continue;
            }

            cv::RotatedRect rect = cv::minAreaRect(cnt);
            cv::Point2f pts[4];
            rect.points(pts);

            // 还原到原图坐标（模型输入坐标 ÷ ratio）
            DetBox box;
            for (int i = 0; i < 4; ++i) {
                box.pts[i][0] = pts[i].x / ratio;
                box.pts[i][1] = pts[i].y / ratio;
            }
            boxes.push_back(box);
        }

        return boxes;
    }

    /**
     * @brief 以框高度为基准，上下左右等像素外扩所有检测框
     *
     * 将四点框转为 RotatedRect → 取短边作为"字高" →
     * expandPx = 字高 × ratio → 长宽各加 2×expandPx →
     * 转回四点坐标。保证上下和左右扩同样像素宽度。
     * 结果 clamp 到图像边界内。
     *
     * @param boxes    待外扩的检测框（原地修改）
     * @param ratio    外扩比例（相对于框高度，0.05 = 字高×5%）
     * @param imgW     原图宽度
     * @param imgH     原图高度
     */
    void expandDetBoxes(std::vector<DetBox>& boxes, float ratio,
                        int imgW, int imgH) {
        for (auto& box : boxes) {
            // ---- 1. 四点 → RotatedRect ----
            std::vector<cv::Point2f> pts(4);
            for (int j = 0; j < 4; ++j) {
                pts[j] = cv::Point2f(box.pts[j][0], box.pts[j][1]);
            }
            cv::RotatedRect rect = cv::minAreaRect(pts);

            // ---- 2. 以短边为字高，计算外扩像素数 ----
            float boxH = std::min(rect.size.width, rect.size.height);
            float expandPx = boxH * ratio;

            // ---- 3. 长宽各扩 2×expandPx（上下左右等量） ----
            rect.size.width  += 2.0f * expandPx;
            rect.size.height += 2.0f * expandPx;

            // ---- 4. 转回四点，clamp 到图像边界 ----
            cv::Point2f newPts[4];
            rect.points(newPts);
            for (int j = 0; j < 4; ++j) {
                float nx = newPts[j].x;
                float ny = newPts[j].y;
                if (nx < 0.0f)       nx = 0.0f;
                if (nx > imgW - 1.0f) nx = imgW - 1.0f;
                if (ny < 0.0f)       ny = 0.0f;
                if (ny > imgH - 1.0f) ny = imgH - 1.0f;
                box.pts[j][0] = nx;
                box.pts[j][1] = ny;
            }
        }
    }

    // ============================================================
    // Stage 2 — 裁剪 / 识别预处理 / 后处理
    // ============================================================

    /**
     * @brief 根据四点坐标透视裁剪文字区域（几何排序版）
     *
     * 将任意顺序的四点检测框矫正为水平矩形。
     *
     * 关键改进：不依赖 RotatedRect::points() 的点序（随 minAreaRect 的
     * angle 表示变化），而是按 Y 分上下边 → 按 X 分左右点，统一重排为
     * [TL, TR, BR, BL] 后再做透视变换。
     *
     * @param image  原图（BGR）
     * @param box    四点检测框（原图坐标系，点序任意）
     * @return 裁剪并矫正后的文字区域图像
     */
    cv::Mat cropImage(const cv::Mat& image, const DetBox& box) {
        // ---- 1. 收集四点 ----
        cv::Point2f src[4];
        for (int i = 0; i < 4; ++i) {
            src[i] = cv::Point2f(box.pts[i][0], box.pts[i][1]);
        }

        // ---- 2. 按 X 坐标排序（左->右） ----
        std::vector<cv::Point2f> pts(src, src + 4);
        
        std::sort(pts.begin(), pts.end(),
            [](const cv::Point2f& a, const cv::Point2f& b) { return a.x < b.x; });

        // 上两点按 Y 排 → TL, BL
        cv::Point2f left[2] = { pts[0], pts[1] };
        if (left[0].y > left[1].y) std::swap(left[0], left[1]);

        // 下两点按 Y 排 → TR, BR
        cv::Point2f right[2] = { pts[2], pts[3] };
        if (right[0].y > right[1].y) std::swap(right[0], right[1]);

        cv::Point2f orderedSrc[4] = {
            left[0],  // TL
            right[0],  // TR
            right[1],  // BR
            left[1]   // BL
        };

        // ---- 3. 宽 = 顶边 / 底边中较长者，高 = 左边 / 右边中较长者 ----
        // 对于水平文字：顶边+底边 = 实际宽度，左边+右边 = 实际高度
        int dstW = static_cast<int>(std::max(
            cv::norm(left[0] - right[0]),   // 顶边 = 实际宽度
            cv::norm(left[1] - right[1]))); // 底边 = 实际宽度

        int dstH = static_cast<int>(std::max(
            cv::norm(left[0] - left[1]),   // 左边 = 实际高度
            cv::norm(right[0] - right[1]))); // 右边 = 实际高度

        if (dstW <= 0 || dstH <= 0) {
            return cv::Mat();
        }

        // ---- 4. 目标四点：水平矩形 [TL, TR, BR, BL] ----
        cv::Point2f dst[4] = {
            {0.0f, 0.0f},
            {static_cast<float>(dstW), 0.0f},
            {static_cast<float>(dstW), static_cast<float>(dstH)},
            {0.0f, static_cast<float>(dstH)}
        };

        cv::Mat M = cv::getPerspectiveTransform(orderedSrc, dst);
        cv::Mat crop;
        cv::warpPerspective(image, crop, M, cv::Size(dstW, dstH));
        return crop;
    }

    /**
     * @brief 识别模型预处理：等比例缩放 + 右侧零填充 + BGR→RGB+FP32+归一化（单遍融合）
     *
     * 高度固定为 recInputH，宽度等比例缩放后不超过 recInputW。
     * 将 BGR(UINT8)→RGB(FP32) 通道交换、类型转换、归一化三步融合为一次遍历，
     * 直接写入 recInputBuf_，消除中间 rgb Mat 分配和 memcpy。
     * 临时 Mat（recResized_/recPadded_）帧间复用。
     *
     * @param image  文字区域裁剪图像（BGR）
     */
    void recPreprocess(const cv::Mat& image) {
        const int h = recModel_.input_h;  // 目标高度
        const int w = recModel_.input_w;  // 最大宽度

        // ---- 1. 等比例缩放到目标高度（帧间复用 recResized_） ----
        float ratio = static_cast<float>(h) / image.rows;
        int newW = std::min(static_cast<int>(image.cols * ratio), w);

        cv::resize(image, recResized_, cv::Size(newW, h), 0, 0, cv::INTER_CUBIC);

        // ---- 2. 右侧零填充到固定宽度（帧间复用 recPadded_） ----
        recPadded_ = cv::Mat(h, w, CV_8UC3, cv::Scalar(0, 0, 0));
        recResized_.copyTo(recPadded_(cv::Rect(0, 0, newW, h)));

        // ---- 3. BGR(UINT8) → RGB(FP32) + 归一化 → recInputBuf_（单遍融合，直接写入） ----
        const uint8_t* src = recPadded_.ptr<uint8_t>(0);
        const float meanR = cfg_.recMean[0], meanG = cfg_.recMean[1], meanB = cfg_.recMean[2];
        const float stdR  = cfg_.recStd[0],  stdG  = cfg_.recStd[1],  stdB  = cfg_.recStd[2];
        const int n = h * w;
        for (int i = 0; i < n; ++i) {
            recInputBuf_[i * 3 + 0] = (static_cast<float>(src[i * 3 + 2]) - meanR) / stdR;
            recInputBuf_[i * 3 + 1] = (static_cast<float>(src[i * 3 + 1]) - meanG) / stdG;
            recInputBuf_[i * 3 + 2] = (static_cast<float>(src[i * 3 + 0]) - meanB) / stdB;
        }
    }

    /**
     * @brief 识别模型后处理：CTC 贪心解码
     *
     * 对每个时间步取 argmax，过滤重复字符和 blank（类别 0），
     * 拼接为识别结果文字。
     *
     * @return 解码后的文字字符串
     */
    std::string recPostprocess() {
        // 输出形状: [1, seq_len, num_classes]，输出缓冲区按 NCHW 排列
        const int seqLen      = recModel_.output_h;  // 时间步数（通常 80）
        const int numClasses  = recModel_.output_w;  // 类别数（通常 6625）

        std::string text;
        int lastIdx = 0;  // 上一时间步的类别索引（0 = blank）

        for (int t = 0; t < seqLen; ++t) {
            // ---- 当前时间步 argmax ----
            int maxIdx = 0;
            float maxVal = recOutputBuf_[t * numClasses];
            for (int c = 1; c < numClasses; ++c) {
                float val = recOutputBuf_[t * numClasses + c];
                if (val > maxVal) {
                    maxVal = val;
                    maxIdx = c;
                }
            }

            // ---- CTC 去重：非 blank 且非重复字符 ----
            if (maxIdx != 0 && maxIdx != lastIdx) {
                if (maxIdx < static_cast<int>(dict_.size())) {
                    text += dict_[maxIdx];
                }
            }
            lastIdx = maxIdx;
        }

        return text;
    }

    // ============================================================
    // 调试可视化
    // ============================================================

    /**
     * @brief 将检测框绘制到原图上，保存为 PNG 文件
     *
     * - 所有检测框以绿色四边形绘制 + 黄色编号
     * - 识别文字不标注在图上，改为拼接到文件名中
     * - 文件名格式: debug_output_dir/ocr_debug_<时间戳>_<识别文字>.png
     *
     * @param image   原始输入图片（BGR，只读）
     * @param boxes   所有检测框（Stage 1 输出）
     * @param results 含识别文字的框列表（Stage 2 输出，是 boxes 的子集）
     */
    void drawDebugVisualization(const cv::Mat& image,
                                const std::vector<DetBox>& boxes,
                                const std::vector<OcrTextBox>& results) {
        // ---- 目录由 sign_recognition 任务初始化时预先创建，此处直接使用 ----

        // ---- 1. 拼接识别文字（用于文件名） ----
        std::string ocrText;
        for (size_t i = 0; i < results.size(); ++i) {
            if (i > 0) ocrText += "_";
            ocrText += results[i].text;
        }
        // 替换文件名非法字符
        for (char& c : ocrText) {
            if (c == '/' || c == '\\' || c == ':' || c == '*' ||
                c == '?' || c == '"' || c == '<' || c == '>' || c == '|')
                c = '_';
        }

        // ---- 3. 生成带时间戳 + 识别文字的文件名 ----
        std::time_t now = std::time(nullptr);
        char tsBuf[32];
        std::strftime(tsBuf, sizeof(tsBuf), "%m%d_%H%M%S", std::localtime(&now));
        std::string filePath = cfg_.debugOutputDir + "/ocr_debug_" + tsBuf
                             + (ocrText.empty() ? "" : "_" + ocrText) + ".png";

        // ---- 4. 绘制到拷贝图上（仅检测框 + 编号，不标注文字） ----
        cv::Mat vis;
        image.copyTo(vis);

        for (size_t i = 0; i < boxes.size(); ++i) {
            const auto& box = boxes[i];
            cv::Point ptsArr[4];
            for (int j = 0; j < 4; ++j) {
                ptsArr[j] = cv::Point(static_cast<int>(box.pts[j][0]),
                                      static_cast<int>(box.pts[j][1]));
            }
            // 绘制四边形边框（绿色，线宽 2）
            for (int j = 0; j < 4; ++j) {
                cv::line(vis, ptsArr[j], ptsArr[(j + 1) % 4],
                         cv::Scalar(0, 255, 0), 2);
            }
            // 左上角标注框编号（黄色）
            cv::putText(vis, "#" + std::to_string(i),
                        ptsArr[0] + cv::Point(0, -8),
                        cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(0, 255, 255), 2);
        }

        // ---- 5. 保存 ----
        cv::imwrite(filePath, vis);
        OCR_LOG("调试可视化已保存: " << filePath
                << " (检测框=" << boxes.size()
                << ", 识别=" << results.size() << ")");
    }
};

// ============================================================
// OcrEngine 公共接口（委托给 Impl）
// ============================================================

OcrEngine::OcrEngine() : impl_(std::make_unique<Impl>()) {}
OcrEngine::~OcrEngine() = default;

bool OcrEngine::init(const Config& cfg) {
    return impl_->init(cfg);
}

bool OcrEngine::isInitialized() const {
    return impl_->isInitialized();
}

std::vector<OcrTextBox> OcrEngine::recognize(const cv::Mat& image) {
    return impl_->recognize(image);
}

void OcrEngine::release() {
    impl_->release();
}

}  // namespace ocr
