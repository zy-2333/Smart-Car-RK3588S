#ifndef SAFE_QUEUE_H
#define SAFE_QUEUE_H

#include <mutex>
#include <utility>

template <typename T, int SIZE = 1024>
class SafeQueue {
public:
    explicit SafeQueue(int max_retries = 100);

    bool enqueue(const T& val);
    bool enqueue(T&& val);
    bool dequeue(T& val);

private:
    T _buf[SIZE];
    int _head;
    int _tail;
    int _count;
    std::mutex _mutex;
};

template <typename T, int SIZE>
SafeQueue<T, SIZE>::SafeQueue(int max_retries)
    : _head(0), _tail(0), _count(0)
{
    (void)max_retries;
}

template <typename T, int SIZE>
bool SafeQueue<T, SIZE>::enqueue(const T& val) 
{
    std::lock_guard<std::mutex> lock(_mutex);

    if (_count == SIZE) {
        _tail = (_tail + 1) % SIZE;
        _count--;
    }

    _buf[_head] = val;
    _head = (_head + 1) % SIZE;
    _count++;
    return true;
}

template <typename T, int SIZE>
bool SafeQueue<T, SIZE>::enqueue(T&& val)
{
    std::lock_guard<std::mutex> lock(_mutex);

    if (_count == SIZE) {
        _tail = (_tail + 1) % SIZE;
        _count--;
    }

    _buf[_head] = std::move(val);
    _head = (_head + 1) % SIZE;
    _count++;
    return true;
}

template <typename T, int SIZE>
bool SafeQueue<T, SIZE>::dequeue(T& val) {
    std::lock_guard<std::mutex> lock(_mutex);

    if (_count == 0) {
        return false;
    }

    val = std::move(_buf[_tail]);
    _tail = (_tail + 1) % SIZE;
    _count--;
    return true;
}

#endif