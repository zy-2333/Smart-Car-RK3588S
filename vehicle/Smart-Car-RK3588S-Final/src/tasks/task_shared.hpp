#pragma once

#include <chrono>
#include <cstdint>
#include <queue>
#include <string>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/videoio.hpp>

#include <nlohmann/json.hpp>

struct AppContext;

class FpsCounter {
  public:
    FpsCounter(int deltaTimeMs = 1000);
    void update();
    int get() const;

  private:
    int deltaMs = 1000;
    std::queue<long long> timestampPool;
};

// ============================================================
// 帧率控制视频流保存器
// ============================================================
// 基于实际挂钟时间的帧写入调度器，封装 cv::VideoWriter。
// 多余时丢弃帧，不足时重复最后一帧补帧，确保写入帧率与实际时间严格对齐。
//
// 使用方式：
//   FpsControlledWriter writer;
//   writer.open("output.mp4", 30, cv::Size(640, 480));
//   while (...) {
//       writer.write(frame);  // 内部自动丢弃/补帧，调用方无需关心帧率
//   }
//   writer.release();
class FpsControlledWriter {
  public:
    // 打开视频文件（内部 fourcc 固定为 mp4v，彩色输出）
    bool open(const std::string& filename, int fps, cv::Size size);

    // 写入一帧：可能被丢弃（帧过多），也可能重复写入多次补帧（帧不足）
    void write(const cv::Mat& frame);

    // 关闭视频文件
    void release();

    // 文件是否已成功打开
    bool isOpened() const;

  private:
    cv::VideoWriter writer;
    int saveFps = 30;
    std::chrono::steady_clock::time_point startTime;
    int64_t writtenCount = 0;
    bool started = false;
};

long long getTimestamp();
std::string getCurrentDateTime();

void dispatchFrameToPipelines(AppContext* ctx, cv::Mat frame);
std::vector<cv::Point2f> parsePerspectivePoints(
    const nlohmann::json& pointsJson,
    const std::vector<cv::Point2f>& fallback
);

bool isRight();

// 计算转向输出并发送控制指令（图像空间路径）
// 从 control::getSpeed() 读取基础速度，直接调用 control::computeControlOutputByPath
void computeOutputAndSend(
  AppContext* ctx, const cv::Size imageSize, 
  const std::vector<cv::Point2f>& imagePath, 
  float errorNearXThreshold = 0.0f,
  float speedFactor = 1.0f,
  float rotateKGain = 0.0f,
  double tsMs = 0
);

// ============================================================
// 设置当前线程的 CPU 亲和性与调度优先级（仅 Linux 生效）
// niceIncrement: nice 值增量，负值 = 提高优先级（默认 -10）
// pinToBigCore:  true  = 绑定到大核（A76），避免被挤到小核（A55）
// ============================================================
void setThreadPriority(int niceIncrement = -10, bool pinToBigCore = true);
