#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

namespace ocr {

/**
 * @brief OCR 文字识别结果
 *
 * 每个 TextBox 对应原图中一个被检测到的文字区域，
 * text 字段为 CTC 贪心解码得到的识别文字。
 */
struct OcrTextBox {
    std::string text;        // 识别出的文字
    float pts[4][2];         // 四角点坐标（原图坐标系）
};

/**
 * @brief PaddleOCR RKNN 推理引擎（同步、单实例）
 *
 * 封装两阶段 OCR 管线：
 *   Stage 1 — 文字检测（det.rknn）：全图 → 二值化掩码 → 轮廓提取旋转框
 *   Stage 2 — 文字识别（rec.rknn）：逐框透视裁剪 → 归一化 → CTC 贪心解码
 *
 * 设计为同步调用（无内部线程池），适合按需触发的偶发场景
 * （如检测到路牌后调用一次 OCR），而非逐帧连续推理。
 *
 * 使用示例
 * -------
 *   ocr::OcrEngine engine;
 *   ocr::OcrEngine::Config cfg;
 *   cfg.detModelPath = "models/ocr/det.rknn";
 *   cfg.recModelPath = "models/ocr/rec.rknn";
 *   cfg.dictPath     = "models/ocr/ppocr_keys_v1.txt";
 *   engine.init(cfg);
 *
 *   cv::Mat image = cv::imread("sign.jpg");
 *   std::vector<ocr::OcrTextBox> results = engine.recognize(image);
 *   for (auto& box : results) {
 *       std::cout << box.text << std::endl;
 *   }
 *
 *   engine.release();
 */
class OcrEngine {
 public:
    // ============================================================
    // 可修改参数 — 配置结构体
    // ============================================================
    struct Config {
        // ---- 模型 / 字典路径 ----
        std::string detModelPath;              // 文字检测模型 (det.rknn)
        std::string recModelPath;              // 文字识别模型 (rec.rknn)
        std::string dictPath;                  // 字符字典 (ppocr_keys_v1.txt)

        // ---- 检测参数 ----
        int detInputSize  = 480;               // 检测模型输入尺寸（宽 = 高）
        float detThresh   = 0.3f;              // 检测阈值 (0~1, 越小检出越多)
        int detMinArea    = 100;               // 最小文字区域面积 (px²)
        float detBoxExpand = 0.05f;            // 检测框外扩比例 (0=不扩, 0.05=扩大5%)

        // ---- 识别参数 ----
        int recInputH     = 48;                // 识别模型输入高度
        int recInputW     = 320;               // 识别模型输入宽度

        // ---- NPU 核心分配（0 / 1 / 2） ----
        int detCore = 0;                       // 检测模型使用的 NPU 核心
        int recCore = 1;                       // 识别模型使用的 NPU 核心

        // ---- 归一化参数（通常无需修改） ----
        float detMean[3] = {123.675f, 116.28f, 103.53f};
        float detStd[3]  = {58.395f, 57.12f, 57.375f};
        float recMean[3] = {127.5f, 127.5f, 127.5f};
        float recStd[3]  = {127.5f, 127.5f, 127.5f};

        // ---- 路牌图像预处理（HSV S通道提取白字、去除蓝底） ----
        // 在 OCR 管线入口处对图像做基于饱和度的颜色过滤：
        //   BGR→HSV→S通道→GaussianBlur→inRange(S<阈值)→蒙版应用
        // 原理：白色 S≈0（无色彩），蓝色 S 高（>>60）。S 通道是色彩属性，
        // 与亮度无关，暗光下白字的 S 仍然≈0，蓝底的 S 仍然很高。
        // 无需二值化、CLAHE、Otsu——直接 S 阈值一刀切。
        bool preprocessEnable   = false;  // 是否启用预处理
        int  preprocessSMax     = 60;     // 白色最大饱和度(0~255)，越小越严格
                                          //   白字通常 S<30，蓝底 S>100
                                          //   晴天文字反光时适当调大(80~100)
        int  preprocessBlurSize = 3;      // S 通道高斯模糊核(奇数)，0=不模糊
                                          //   平滑 S 通道可减少蒙版锯齿

        // ---- 调试可视化 ----
        // true=每次 recognize() 调用将检测框+识别文字绘制到原图上保存
        bool debugVisualize    = false;
        std::string debugOutputDir = "output";  // 调试图片保存目录
    };

    OcrEngine();
    ~OcrEngine();

    // 禁止拷贝（持有 NPU 资源）
    OcrEngine(const OcrEngine&) = delete;
    OcrEngine& operator=(const OcrEngine&) = delete;

    /**
     * @brief 初始化 OCR 引擎：加载 det / rec 两个 RKNN 模型 + 字符字典
     * @param cfg  配置参数
     * @return true 成功, false 失败（可通过日志查看原因）
     */
    bool init(const Config& cfg);

    /**
     * @brief 是否已初始化完成
     */
    bool isInitialized() const;

    /**
     * @brief 对单张图片执行完整 OCR 管线（检测 → 排序 → 逐框识别）
     * @param image  输入图片（BGR 格式）
     * @return 识别出的文字框列表（按从上到下排序），失败返回空 vector
     */
    std::vector<OcrTextBox> recognize(const cv::Mat& image);

    /**
     * @brief 释放 NPU 资源（rknn_destroy）
     */
    void release();

 private:
    class Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace ocr
