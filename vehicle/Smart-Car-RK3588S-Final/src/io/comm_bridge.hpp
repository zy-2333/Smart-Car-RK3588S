#pragma once

#include <string>

#include "nlohmann/json.hpp"

#include "moodycamel/blockingconcurrentqueue.h"

enum class CommBridgeMode {
	None = 0,
	Uart,
	Udp
};

/**
 * @brief 初始化通信桥，解析配置并准备通信资源
 * @param rootConfig 包含通信桥配置的JSON对象
 * @return bool 初始化是否成功
 */
bool initCommBridge(const nlohmann::json& rootConfig);

/**
 * @brief 打开通信桥，开始接收和发送数据
 * @return bool 打开是否成功
 */
bool openCommBridge();

/**
 * @brief 关闭通信桥，释放资源
 * @return bool 关闭是否成功
 */
bool closeCommBridge();

/**
 * @brief 检查通信桥是否打开
 * @return bool 是否打开
 */
bool isCommBridgeOpen();

/**
 * @brief 启动通信桥监听，接收数据并放入队列
 * @param recvQueue 队列指针
 * @return bool 启动是否成功
 */
bool startCommBridgeListen(moodycamel::BlockingConcurrentQueue<std::string>* recvQueue);

/**
 * @brief 停止通信桥监听
 */
void stopCommBridgeListen();

/**
 * @brief 发送数据
 * @param text 要发送的数据
 * @return int 发送的字节数
 */
int sendCommBridgeText(std::string text);

/**
 * @brief 获取通信桥监听状态
 * @return bool 监听状态
 */
bool isCommBridgeListenEnabled();

/**
 * @brief 获取通信桥模式
 * @return CommBridgeMode 通信桥模式
 */
CommBridgeMode getCommBridgeMode();

/**
 * @brief 获取是否打印发送值
 * @return bool 是否打印发送值
 */
bool isCommBridgePrintSend();

/**
 * @brief 获取是否打印接收值
 * @return bool 是否打印接收值
 */
bool isCommBridgePrintRecv();
