/**
 * @brief 小车主程序入口
 *
 * main 仅负责转发到 runApp，具体初始化与线程调度在 app 层完成。
 */

#include "app.hpp"

int main()
{
    return runApp(nullptr);
}
