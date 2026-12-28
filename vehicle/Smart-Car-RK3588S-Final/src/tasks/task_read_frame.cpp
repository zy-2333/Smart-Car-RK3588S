#include "tasks.hpp"

#include <chrono>
#include <cstdint>
#include <iostream>
#include <thread>
#include <filesystem>

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <opencv2/opencv.hpp>

#include "app/app_context.hpp"
#include "task_shared.hpp"

namespace {

void readSharedMemoryFrameWorker(AppContext* ctx)
{
    // ============================================================
    // 提高帧读取线程优先级：绑到 A76 大核并降低 nice 值，
    // 避免被推理/渲染等 CPU 密集型线程抢占，确保帧源稳定。
    // ============================================================
    // setThreadPriority(-20, false);

    const char* shmName = "/shm_ar_video";
    const int shmHeaderSize = 16;

    int shmFd = -1;
    void* shmPtr = nullptr;
    off_t shmSize = 0;

    std::cout << "[INFO] 正在连接共享内存" << std::endl;
    while (ctx->isRunning.load(std::memory_order_acquire))
    {
        shmFd = shm_open(shmName, O_RDONLY, 0666);
        if (shmFd >= 0) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::seconds(1));
    }

    if (shmFd < 0) {
        return;
    }

    shmSize = lseek(shmFd, 0, SEEK_END);
    lseek(shmFd, 0, SEEK_SET);

    shmPtr = mmap(nullptr, shmSize, PROT_READ, MAP_SHARED, shmFd, 0);
    if (shmPtr == MAP_FAILED)
    {
        close(shmFd);
        std::cerr << "[WARN] MMAP 失败" << std::endl;
        return;
    }

    std::cout << "[INFO] SHM连接成功" << std::endl;

    std::uint64_t lastFid = 0;

    FpsControlledWriter writer;
    if (ctx->readFrameConfig.enableSave)
    {
        const std::string saveDir = ctx->readFrameConfig.saveDir + "/";
        const std::string saveFileName = saveDir + getCurrentDateTime() + "-original.mp4";
        std::filesystem::create_directories(saveDir);
        if (!writer.open(saveFileName, ctx->readFrameConfig.saveFps, cv::Size(640, 480))) {
            std::cerr << "[WARN] 打开存储路径失败" << std::endl;
        }
    }

    while (ctx->isRunning.load(std::memory_order_acquire))
    {
        std::uint8_t* header = static_cast<std::uint8_t*>(shmPtr);
        std::uint64_t fid = *reinterpret_cast<std::uint64_t*>(header);
        int w = *reinterpret_cast<int*>(header + 8);
        int h = *reinterpret_cast<int*>(header + 12);

        if (fid == lastFid)
        {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
            continue;
        }

        lastFid = fid;

        std::uint8_t* imgData = static_cast<std::uint8_t*>(shmPtr) + shmHeaderSize;
        cv::Mat frameMapped(h, w, CV_8UC3, imgData);

        // 合并 clone + RGB→BGR 为一次分配：cvtColor 异源调用自动分配 dst
        // 避免 clone() + 原地 cvtColor 可能产生的内部临时缓冲区
        cv::Mat frame;
        cv::cvtColor(frameMapped, frame, cv::COLOR_RGB2BGR);
        if (ctx->readFrameConfig.flipVertical) {
            cv::flip(frame, frame, 0);
        }

        if (ctx->readFrameConfig.enableSave && writer.isOpened() && !frame.empty())
        {
            cv::Mat saveFrame;
            cv::resize(frame, saveFrame, cv::Size(640, 480), cv::INTER_LINEAR);
            writer.write(saveFrame);
        }

        dispatchFrameToPipelines(ctx, std::move(frame));
    }

    munmap(shmPtr, shmSize);
    close(shmFd);

    if (writer.isOpened())
    {
        writer.release();
    }
}

}  // namespace

void initTask_read_frame(AppContext& ctx, const nlohmann::json& task)
{
    // enable=false 或缺省配置时跳过初始化
    if (!task.value("enable", false)) {
        std::cerr << "[WARN] Task disabled: read_frame" << std::endl;
        return;
    }

    auto& readFrameConfig = ctx.readFrameConfig;
    readFrameConfig.flipVertical = task.value("flip_vertical", readFrameConfig.flipVertical);

    const auto saveJson = task.value("save", nlohmann::json::object());
    readFrameConfig.enableSave = saveJson.value("enable", readFrameConfig.enableSave);
    readFrameConfig.saveDir = saveJson.value("save_dir", readFrameConfig.saveDir);
    readFrameConfig.saveFps = saveJson.value("save_fps", readFrameConfig.saveFps);

    ctx.threads.emplace_back(readSharedMemoryFrameWorker, &ctx);
}
