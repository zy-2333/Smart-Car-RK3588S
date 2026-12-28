// 一个用于快速记录时间的计时器，初始化时启动，结束时自动打印总耗时（毫秒）。
#pragma once

#include <chrono>
#include <iostream>

// TimeCounter，存储毫秒时间，允许计时、暂停、获取、打印
class TimeCounter {
public:
    TimeCounter(const std::string& name = "") : name_(name), startMs_(nowMs()), paused_(false) {}

    // 静态取时：返回当前单调时钟(steady_clock)的毫秒时间戳。
    // 外部可在同一时刻取一次，喂给多个计数器使用，保证帧内时间一致，避免重复取时
    static long long nowMs() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }    
    // 暂停：累计已走毫秒。可传入外部时间戳 nowMs，避免内部重复取时
    void pause() { pause(nowMs()); }
    void pause(long long nowMs) {
        if (!paused_) {
            elapsed_ += nowMs - startMs_;
            paused_ = true;
        }
    }
    // 恢复：记录恢复时刻。可传入外部时间戳 nowMs，避免内部重复取时
    void resume() { resume(nowMs()); }
    void resume(long long nowMs) {
        if (paused_) {
            startMs_ = nowMs;
            paused_ = false;
        }
    }
    // 重启：清零并重新计时。可传入外部时间戳 nowMs，避免内部重复取时
    void restart() { restart(nowMs()); }
    void restart(long long nowMs) {
        startMs_ = nowMs;
        elapsed_ = 0;
        paused_ = false;
    }
    // 获取已走毫秒：暂停中返回累计值，否则加算当前运行段。可传入外部时间戳 nowMs
    long long elapsed() const { return elapsed(nowMs()); }
    long long elapsed(long long nowMs) const {
        if (paused_) {
            return elapsed_;
        } else {
            return elapsed_ + (nowMs - startMs_);
        }
    }
    bool paused() const {
        return paused_;
    }
    void print() const {
        std::cout << name_ << " elapsed time: " << elapsed() << " ms" << std::endl;
    }
private:
    std::string name_;
    long long startMs_ = 0;  // 开始（或恢复）时刻的毫秒时间戳
    long long elapsed_ = 0;  // 已累计的毫秒数（不含当前运行段）
    bool paused_;
};