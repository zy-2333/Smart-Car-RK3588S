/**
 * @brief UART 传输模块接口
 * @details 提供串口链路的配置、开关、监听与发送能力。
 */

#pragma once

#include <string>

#include "moodycamel/blockingconcurrentqueue.h"

/**
 * @brief 测试用，检测串口列表，让用户选择串口名称
 * @return 用户选择的串口名称，若没有可用的串口，返回空串
 */
std::string selectUartPortName();

/**
 * @brief 配置 UART 传输参数
 * @param portName 串口名
 * @param baudRate 波特率
*/
void configureUartTransport(std::string portName, int baudRate);

/**
 * @brief 打开 UART 传输链路
 * @return 打开成功返回 true，否则返回 false
 */
bool openUartTransport();

/**
 * @brief 关闭 UART 传输链路
 * @return 关闭成功返回 true，否则返回 false
 */
bool closeUartTransport();

/**
 * @brief 查询 UART 传输链路是否已打开
 * @return 已打开返回 true，否则返回 false
 */
bool isUartTransportOpen();

/**
 * @brief 启动 UART 接收监听
 * @details 启动前必须先完成配置并成功打开 UART。
 * @param recvQueue 接收队列
 * @return 启动成功返回true，失败返回false
 */
bool startUartTransportListen(moodycamel::BlockingConcurrentQueue<std::string> *recvQueue);

/**
 * @brief 停止 UART 接收监听
 */
void stopUartTransportListen();

/**
 * @brief 通过 UART 发送文本
 * @details 发送前必须先完成配置并成功打开 UART。
 * @param str 待发送文本
 * @return 发送成功返回发送的字节数，失败返回-1
 */
int sendUartText(std::string str);