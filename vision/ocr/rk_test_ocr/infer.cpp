/**
 * PaddleOCR RK3588S NPU推理 — C++版本
 * 编译: g++ -O2 infer.cpp -o infer_cpp \
 *       -I/usr/include/opencv4 -I/usr/include/rknpu2 \
 *       -lopencv_core -lopencv_imgproc -lopencv_imgcodecs \
 *       -lrknnrt -lpthread
 */

// ============================================================
// ++++++++++  可修改参数区  ++++++++++
// ============================================================

// 模型文件路径
const char* MODEL_DIR  = "./models";
const char* DET_MODEL  = "./models/det.rknn";     // 文字检测模型
const char* REC_MODEL  = "./models/rec.rknn";     // 文字识别模型
const char* DICT_FILE  = "./models/ppocr_keys_v1.txt"; // 字符字典

// 检测参数
const int   DET_INPUT_SIZE = 480;    // 检测模型输入尺寸 (宽=高)
float       DET_THRESH     = 0.3f;   // 检测阈值 (0-1, 越小检出越多)
const int   DET_MIN_AREA   = 100;    // 最小文字区域面积

// 识别参数
const int   REC_INPUT_H    = 48;     // 识别模型输入高度
const int   REC_INPUT_W    = 320;    // 识别模型输入宽度

// NPU核心分配 (0/1/2)
const int   DET_CORE = 0;            // 检测NPU核心
const int   REC_CORE = 1;            // 识别NPU核心

// 归一化参数
const float DET_MEAN[3] = {123.675f, 116.28f,  103.53f};
const float DET_STD[3]  = {58.395f,  57.12f,   57.375f};
const float REC_MEAN[3] = {127.5f,   127.5f,   127.5f};
const float REC_STD[3]  = {127.5f,   127.5f,   127.5f};

// 结果保存目录
const char* RESULT_DIR = "./results";

// ============================================================
// ++++++++++  参数区结束  ++++++++++
// ============================================================

#include <iostream>
#include <fstream>
#include <vector>
#include <string>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <sys/stat.h>

#include "rknn_api.h"
#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"
#include "opencv2/imgcodecs.hpp"

// 轻量日志
#define LOG(msg)  std::cout << msg << std::endl;
#define ERR(msg)  std::cerr << "[ERROR] " << msg << std::endl;

// ============================================================
// 识别字典
// ============================================================
std::vector<std::string> load_dict(const char* path) {
    std::vector<std::string> dict = {"blank"};
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (!line.empty()) dict.push_back(line);
    }
    dict.push_back(" ");
    return dict;
}

// ============================================================
// RKNN 模型管理
// ============================================================
struct RKNNModel {
    rknn_context ctx = 0;
    rknn_input_output_num io_num;
    rknn_tensor_attr* input_attrs = nullptr;
    rknn_tensor_attr* output_attrs = nullptr;

    ~RKNNModel() {
        if (ctx) {
            rknn_destroy(ctx);
            free(input_attrs);
            free(output_attrs);
        }
    }

    bool load(const char* path, int core_mask) {
        int ret;

        // 加载模型
        FILE* fp = fopen(path, "rb");
        if (!fp) { ERR("无法打开模型: " << path); return false; }
        fseek(fp, 0, SEEK_END);
        size_t size = ftell(fp);
        fseek(fp, 0, SEEK_SET);
        unsigned char* model_data = (unsigned char*)malloc(size);
        fread(model_data, 1, size, fp);
        fclose(fp);

        ret = rknn_init(&ctx, model_data, size, 0, NULL);
        free(model_data);
        if (ret < 0) { ERR("rknn_init失败: " << ret); return false; }

        // 设置NPU核心
        rknn_set_core_mask(ctx, (rknn_core_mask)core_mask);

        // 获取输入输出信息
        ret = rknn_query(ctx, RKNN_QUERY_IN_OUT_NUM, &io_num, sizeof(io_num));
        if (ret < 0) { ERR("获取IO数量失败"); return false; }

        input_attrs  = (rknn_tensor_attr*)malloc(io_num.n_input  * sizeof(rknn_tensor_attr));
        output_attrs = (rknn_tensor_attr*)malloc(io_num.n_output * sizeof(rknn_tensor_attr));

        memset(input_attrs,  0, io_num.n_input  * sizeof(rknn_tensor_attr));
        memset(output_attrs, 0, io_num.n_output * sizeof(rknn_tensor_attr));
        for (uint32_t i = 0; i < io_num.n_input;  i++) { input_attrs[i].index  = i; rknn_query(ctx, RKNN_QUERY_INPUT_ATTR,  &input_attrs[i],  sizeof(rknn_tensor_attr)); }
        for (uint32_t i = 0; i < io_num.n_output; i++) { output_attrs[i].index = i; rknn_query(ctx, RKNN_QUERY_OUTPUT_ATTR, &output_attrs[i], sizeof(rknn_tensor_attr)); }

        return true;
    }

    bool infer(float* input_data, size_t input_size, float* output_data, size_t output_size) {
        rknn_input inputs[1];
        memset(inputs, 0, sizeof(inputs));
        inputs[0].index        = 0;
        inputs[0].type         = RKNN_TENSOR_FLOAT32;
        inputs[0].fmt          = RKNN_TENSOR_NCHW;
        inputs[0].size         = input_size;
        inputs[0].buf          = input_data;
        inputs[0].pass_through = 0;

        int ret = rknn_inputs_set(ctx, 1, inputs);
        if (ret < 0) { ERR("设置输入失败: " << ret); return false; }

        ret = rknn_run(ctx, NULL);
        if (ret < 0) { ERR("推理失败: " << ret); return false; }

        rknn_output outputs[1];
        memset(outputs, 0, sizeof(outputs));
        outputs[0].want_float = 1;
        ret = rknn_outputs_get(ctx, 1, outputs, NULL);
        if (ret < 0) { ERR("获取输出失败: " << ret); return false; }

        memcpy(output_data, outputs[0].buf, output_size);
        rknn_outputs_release(ctx, 1, outputs);
        return true;
    }
};

// ============================================================
// 预处理 / 后处理
// ============================================================

// 检测预处理: 缩放+填充+归一化 (NCHW)
void det_preprocess(const cv::Mat& image, float* output) {
    int size = DET_INPUT_SIZE;
    float ratio = (float)size / std::max(image.cols, image.rows);
    int new_w = (int)(image.cols * ratio);
    int new_h = (int)(image.rows * ratio);

    cv::Mat resized, padded;
    cv::resize(image, resized, cv::Size(new_w, new_h));
    cv::copyMakeBorder(resized, padded, 0, size - new_h, 0, size - new_w, cv::BORDER_CONSTANT, cv::Scalar(0,0,0));

    // RGB -> CHW 归一化
    padded.convertTo(padded, CV_32FC3);
    std::vector<cv::Mat> channels(3);
    cv::split(padded, channels);
    for (int c = 0; c < 3; c++) {
        channels[c] = (channels[c] - DET_MEAN[c]) / DET_STD[c];
    }
    cv::Mat chw(3, size * size, CV_32F, output);
    for (int c = 0; c < 3; c++) {
        memcpy(output + c * size * size, channels[c].data, size * size * sizeof(float));
    }
}

// 检测后处理: 找轮廓→文字框
struct Box { float pts[4][2]; };
std::vector<Box> det_postprocess(float* output, int h, int w, float ratio) {
    int size = DET_INPUT_SIZE;
    cv::Mat pred(size, size, CV_32F, output);
    cv::Mat binary;
    cv::threshold(pred, binary, DET_THRESH, 255, cv::THRESH_BINARY);
    binary.convertTo(binary, CV_8U);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(binary, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    std::vector<Box> boxes;
    for (auto& cnt : contours) {
        if (cv::contourArea(cnt) < DET_MIN_AREA) continue;
        cv::RotatedRect rect = cv::minAreaRect(cnt);
        cv::Point2f pts[4];
        rect.points(pts);
        Box box;
        for (int i = 0; i < 4; i++) {
            box.pts[i][0] = pts[i].x / ratio;
            box.pts[i][1] = pts[i].y / ratio;
        }
        boxes.push_back(box);
    }
    return boxes;
}

// 裁剪文字区域
cv::Mat crop_image(const cv::Mat& image, const Box& box) {
    cv::Point2f src[4], dst[4];
    for (int i = 0; i < 4; i++) {
        src[i] = cv::Point2f(box.pts[i][0], box.pts[i][1]);
    }
    float w0 = cv::norm(src[0] - src[1]), w1 = cv::norm(src[2] - src[3]);
    float h0 = cv::norm(src[0] - src[3]), h1 = cv::norm(src[1] - src[2]);
    int width  = (int)std::max(w0, w1);
    int height = (int)std::max(h0, h1);
    dst[0] = cv::Point2f(0, 0);
    dst[1] = cv::Point2f(width, 0);
    dst[2] = cv::Point2f(width, height);
    dst[3] = cv::Point2f(0, height);

    cv::Mat M = cv::getPerspectiveTransform(src, dst);
    cv::Mat crop;
    cv::warpPerspective(image, crop, M, cv::Size(width, height));
    return crop;
}

// 识别预处理
void rec_preprocess(const cv::Mat& image, float* output) {
    int h = REC_INPUT_H, w = REC_INPUT_W;
    float ratio = (float)h / image.rows;
    int new_w = std::min((int)(image.cols * ratio), w);
    cv::Mat resized;
    cv::resize(image, resized, cv::Size(new_w, h));
    cv::Mat padded(h, w, CV_8UC3, cv::Scalar(0,0,0));
    resized.copyTo(padded(cv::Rect(0, 0, new_w, h)));

    padded.convertTo(padded, CV_32FC3);
    std::vector<cv::Mat> chs(3);
    cv::split(padded, chs);
    for (int c = 0; c < 3; c++) {
        chs[c] = (chs[c] - REC_MEAN[c]) / REC_STD[c];
    }
    for (int c = 0; c < 3; c++) {
        memcpy(output + c * h * w, chs[c].data, h * w * sizeof(float));
    }
}

// 识别后处理: CTC贪心解码
std::string rec_postprocess(float* output, int seq_len, int num_classes,
                             const std::vector<std::string>& dict) {
    std::string text;
    int last_idx = 0;
    for (int t = 0; t < seq_len; t++) {
        int idx = 0;
        float max_val = output[t * num_classes];
        for (int c = 1; c < num_classes; c++) {
            if (output[t * num_classes + c] > max_val) {
                max_val = output[t * num_classes + c];
                idx = c;
            }
        }
        if (idx != 0 && idx != last_idx && idx < (int)dict.size()) {
            text += dict[idx];
        }
        last_idx = idx;
    }
    return text;
}

// 保存结果
void save_result(const std::string& img_path, const std::vector<std::string>& texts,
                 double elapsed_ms) {
    mkdir(RESULT_DIR, 0755);
    size_t pos = img_path.find_last_of("/\\");
    std::string name = (pos != std::string::npos) ? img_path.substr(pos+1) : img_path;
    std::string out_path = std::string(RESULT_DIR) + "/" + name + ".txt";

    std::ofstream f(out_path);
    f << "图片: " << name << std::endl;
    f << "耗时: " << elapsed_ms << "ms" << std::endl;
    f << std::string(60, '-') << std::endl;
    for (size_t i = 0; i < texts.size(); i++) {
        f << "[" << i+1 << "] " << texts[i] << std::endl;
    }
    f << std::string(60, '-') << std::endl;
    f.close();
    LOG("结果已保存: " << out_path);
}

// ============================================================
// 主流程
// ============================================================
int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "用法: " << argv[0] << " <图片路径>" << std::endl;
        return 1;
    }
    const char* img_path = argv[1];

    // 加载模型
    LOG("==============================================================");
    LOG("PaddleOCR RKNN C++ 推理");
    LOG("==============================================================");

    RKNNModel det_model, rec_model;
    if (!det_model.load(DET_MODEL, DET_CORE)) { ERR("加载det失败"); return 1; }
    if (!rec_model.load(REC_MODEL, REC_CORE)) { ERR("加载rec失败"); return 1; }

    std::vector<std::string> dict = load_dict(DICT_FILE);
    LOG("模型加载完成");

    // 读取图片
    cv::Mat image = cv::imread(img_path);
    if (image.empty()) { ERR("无法读取: " << img_path); return 1; }
    LOG("处理: " << img_path << " (" << image.cols << "x" << image.rows << ")");

    auto t0 = std::chrono::high_resolution_clock::now();

    // === 检测 ===
    int det_size = DET_INPUT_SIZE * DET_INPUT_SIZE * 3;
    float* det_input  = new float[det_size];
    float* det_output = new float[1 * 1 * DET_INPUT_SIZE * DET_INPUT_SIZE];

    float ratio = (float)DET_INPUT_SIZE / std::max(image.cols, image.rows);
    det_preprocess(image, det_input);
    det_model.infer(det_input, det_size * sizeof(float), det_output,
                    1 * 1 * DET_INPUT_SIZE * DET_INPUT_SIZE * sizeof(float));
    auto boxes = det_postprocess(det_output, image.rows, image.cols, ratio);

    // 按y坐标排序
    std::sort(boxes.begin(), boxes.end(), [](const Box& a, const Box& b) {
        float ya = (a.pts[0][1] + a.pts[2][1]) / 2;
        float yb = (b.pts[0][1] + b.pts[2][1]) / 2;
        return ya < yb;
    });

    delete[] det_input;
    delete[] det_output;

    // === 识别 ===
    int rec_size = REC_INPUT_H * REC_INPUT_W * 3;
    float* rec_input  = new float[rec_size];
    float* rec_output = new float[80 * 6625];  // seq_len * num_classes

    std::vector<std::string> results;
    for (auto& box : boxes) {
        cv::Mat crop = crop_image(image, box);
        if (crop.empty()) continue;
        rec_preprocess(crop, rec_input);
        rec_model.infer(rec_input, rec_size * sizeof(float), rec_output, 80 * 6625 * sizeof(float));
        std::string text = rec_postprocess(rec_output, 80, 6625, dict);
        results.push_back(text);
    }

    delete[] rec_input;
    delete[] rec_output;

    auto t1 = std::chrono::high_resolution_clock::now();
    double elapsed = std::chrono::duration<double, std::milli>(t1 - t0).count();

    // 输出
    LOG("识别结果 (耗时: " << elapsed << "ms):");
    LOG(std::string(60, '-'));
    for (size_t i = 0; i < results.size(); i++) {
        std::cout << "[" << i+1 << "] " << results[i] << std::endl;
    }
    LOG(std::string(60, '-'));

    save_result(img_path, results, elapsed);

    return 0;
}
