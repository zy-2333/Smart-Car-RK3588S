/**
 * @brief 线程安全队列
 * @details 基于互斥锁实现，支持固定容量与自动丢弃旧数据
 */

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <mutex>
#include <utility>
#include <functional>

/**
 * @brief 线程安全队列
 * @details 线程安全队列，使用互斥锁保护
 * @tparam T 队列元素类型
 */
template <typename T>
class SafeQueue {
public:
    /**
     * @brief 构造函数
     * @param max_size 队列最大长度（至少为1）
     */
    explicit SafeQueue(std::size_t max_size) : max_size_(max_size == 0 ? 1 : max_size) {}

    /**
     * @brief 入队
     * @param val 待入队元素
     * @return 是否成功入队
     */
    bool enqueue(const T& val)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (queue_.size() >= max_size_) {
            queue_.pop_front();
        }

        queue_.push_back(val);
        cv_.notify_one();  // 唤醒一个阻塞在 dequeueWait 上的消费者
        return true;
    }

    /**
     * @brief 出队
     * @param val 待出队元素
     * @return 是否成功出队
     */
    bool dequeue(T& val)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (queue_.empty()) {
            return false;
        }

        val = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    /**
     * @brief 阻塞出队（事件驱动等待）
     * @param val 出队元素
     * @param timeout_ms 超时毫秒数，无数据时最多等这么久
     * @return 是否成功出队（超时返回 false）
     * @details 内部用 condition_variable::wait_for：有数据时内核立即唤醒（延迟为 0），
     *          无数据时线程挂起直到超时。替代 dequeue() + sleep() 轮询模式，消除 CPU 空转。
     */
    bool dequeueWait(T& val, int timeout_ms)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        if (!cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                          [this]() { return !queue_.empty(); })) {
            return false;
        }
        val = std::move(queue_.front());
        queue_.pop_front();
        return true;
    }

    bool enqueueOrder(T& val, const std::function<bool(const T&, const T&)> comp)
    {
        std::lock_guard<std::mutex> lock(mutex_);

        if (queue_.size() >= max_size_) {
            queue_.pop_front();
        }
        
        auto pos = std::lower_bound(queue_.begin(), queue_.end(), val, comp);
        queue_.insert(pos, val);
        cv_.notify_one();

        return true;
    }

private:
    std::deque<T> queue_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::size_t max_size_;
};