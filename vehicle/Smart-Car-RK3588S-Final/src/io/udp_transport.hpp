/**
 * @brief UDP 传输模块接口
 * @details 提供 UDP 链路的配置、开关、监听与纯文本发送能力。
 */
#pragma once

#include <string>

#include "moodycamel/blockingconcurrentqueue.h"

/**
 * @brief 配置 UDP 传输参数
 * @param sendEndpoint 发送端目标地址，格式 ip:port
 * @param recvEndpoint 接收监听地址，格式 ip:port
 * @param listenEnabled 是否启用接收监听
 * @return 配置成功返回 true，否则返回 false
 */
bool configureUdpTransport(
    const std::string& sendEndpoint,
    const std::string& recvEndpoint,
    bool listenEnabled);

/**
 * @brief 打开 UDP 传输链路
 * @return 打开成功返回 true，否则返回 false
 */
bool openUdpTransport();

/**
 * @brief 关闭 UDP 传输链路
 * @return 关闭成功返回 true，否则返回 false
 */
bool closeUdpTransport();

/**
 * @brief 查询 UDP 传输链路是否已打开
 * @return 已打开返回 true，否则返回 false
 */
bool isUdpTransportOpen();

/**
 * @brief 启动 UDP 接收监听
 * @param recvQueue 接收队列
 * @return 启动成功返回 true，否则返回 false
 */
bool startUdpTransportListen(moodycamel::BlockingConcurrentQueue<std::string>* recvQueue);

/**
 * @brief 停止 UDP 接收监听
 */
void stopUdpTransportListen();

/**
 * @brief 通过 UDP 发送纯文本
 * @param text 待发送文本
 * @return 发送成功返回发送字节数，失败返回 -1
 */
int sendUdpText(const std::string& text);
