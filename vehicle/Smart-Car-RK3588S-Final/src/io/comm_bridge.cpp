#include "comm_bridge.hpp"

#include <algorithm>
#include <cctype>
#include <iostream>
#include <utility>

#include "uart.hpp"
#include "udp_transport.hpp"

namespace {

struct UartConfig {
	std::string portName;
	int baudRate = 921600;
};

// 通信桥的全局状态：由 init/open/close 控制生命周期。
CommBridgeMode g_mode = CommBridgeMode::None;
bool g_enabled = false;
bool g_isOpen = false;
bool g_listenEnabled = false;
bool g_printSend = false;
bool g_printRecv = false;

UartConfig g_uartConfig;

std::string toLowerCopy(std::string value)
{
	std::transform(
		value.begin(),
		value.end(),
		value.begin(),
		[](unsigned char c) { return static_cast<char>(std::tolower(c)); });
	return value;
}

bool parseBridgeConfig(const nlohmann::json& rootConfig)
{
	// 每次重新解析都先回到默认状态，避免残留旧配置。
	g_enabled = false;
	g_mode = CommBridgeMode::None;
	g_listenEnabled = false;
	g_uartConfig = UartConfig{};

	// 未配置 comm_bridge 视为"功能关闭"，不是错误。
	if (!rootConfig.contains("comm_bridge")) {
		return true;
	}

	auto bridgeConfig = rootConfig.value("comm_bridge", nlohmann::json::object());
	if (!bridgeConfig.is_object()) {
		std::cerr << "[ERROR] comm_bridge should be an object." << std::endl;
		return false;
	}

	const std::string mode = toLowerCopy(bridgeConfig.value("mode", ""));

	// 是否打印发送 / 接收数据，默认关闭
	g_printSend = bridgeConfig.value("print_send", false);
	g_printRecv = bridgeConfig.value("print_recv", false);

	if (mode == "uart")
	{
		// UART 模式：发送和监听都走串口传输层。
		const nlohmann::json uartConfig = bridgeConfig.value("uart", nlohmann::json::object());

		g_enabled = true;
		g_mode = CommBridgeMode::Uart;
		g_uartConfig.portName = uartConfig.value("port_name", "");
		g_uartConfig.baudRate = uartConfig.value("baud_rate", 921600);
		g_listenEnabled = uartConfig.value("listen", false);
		return true;
	}
	else if (mode == "udp")
	{
		// UDP 模式：在解析阶段即校验收发地址格式。
		const nlohmann::json udpConfig = bridgeConfig.value("udp", nlohmann::json::object());

		g_enabled = true;
		g_mode = CommBridgeMode::Udp;
		g_listenEnabled = udpConfig.value("listen", false);
		return configureUdpTransport(
			udpConfig.value("send_ip", "127.0.0.1:5000"),
			udpConfig.value("recv_ip", "127.0.0.1:5001"),
			g_listenEnabled);
	}

	if (mode.empty()) {
		std::cout << "[INFO] comm_bridge.mode missing, comm bridge disabled." << std::endl;
	}
	else {
		std::cout << "[WARN] Unknown comm_bridge.mode: " << mode
				  << ", comm bridge disabled." << std::endl;
	}

	return true;
}

}  // namespace

bool initCommBridge(const nlohmann::json& rootConfig)
{
	closeCommBridge();
	return parseBridgeConfig(rootConfig);
}

bool openCommBridge()
{
	// 桥接关闭时保持幂等成功，简化上层初始化流程。
	if (!g_enabled) {
		return true;
	}

	if (g_isOpen) {
		return true;
	}

	if (g_mode == CommBridgeMode::Uart)
	{
		// 未显式配置端口时自动探测首个可用串口。
		std::string portName = g_uartConfig.portName;
		if (portName.empty()) {
			portName = selectUartPortName();
			if (portName.empty()) {
				std::cerr << "[ERROR] 无可用串口" << std::endl;
				return false;
			}
			// 记住探测到的串口名，断开重连时直接复用，避免再次弹窗选择。
			g_uartConfig.portName = portName;
		}

		configureUartTransport(portName, g_uartConfig.baudRate);
		if (!openUartTransport()) {
			std::cerr << "[ERROR] 打开串口失败: " << portName << std::endl;
			return false;
		}

		g_isOpen = true;
		return true;
	}

	if (g_mode == CommBridgeMode::Udp)
	{
		if (!openUdpTransport()) {
			return false;
		}

		g_isOpen = true;
		return true;
	}

	return false;
}

bool closeCommBridge()
{
	// 先停监听线程，再关闭底层通道，避免线程访问失效句柄。
	stopCommBridgeListen();

	if (g_mode == CommBridgeMode::Uart)
	{
		if (isUartTransportOpen()) {
			closeUartTransport();
		}
		g_isOpen = false;
		return true;
	}

	if (g_mode == CommBridgeMode::Udp)
	{
		closeUdpTransport();
		g_isOpen = false;
		return true;
	}

	g_isOpen = false;
	return true;
}

bool isCommBridgeOpen()
{
	if (!g_enabled) {
		return false;
	}

	if (g_mode == CommBridgeMode::Uart) {
		return isUartTransportOpen();
	}

	if (g_mode == CommBridgeMode::Udp) {
		return isUdpTransportOpen();
	}

	return false;
}

bool startCommBridgeListen(moodycamel::BlockingConcurrentQueue<std::string>* recvQueue)
{
	// 仅在配置允许监听时才创建接收线程。
	if (!g_enabled || !g_listenEnabled) {
		return true;
	}

	if (recvQueue == nullptr) {
		std::cerr << "[ERROR] recvQueue is null." << std::endl;
		return false;
	}

	if (!isCommBridgeOpen()) {
		std::cerr << "[ERROR] Comm bridge is not open." << std::endl;
		return false;
	}

	if (g_mode == CommBridgeMode::Uart) {
		return startUartTransportListen(recvQueue);
	}

	if (g_mode == CommBridgeMode::Udp)
	{
		return startUdpTransportListen(recvQueue);
	}

	return false;
}

void stopCommBridgeListen()
{
	if (g_mode == CommBridgeMode::Uart) {
		stopUartTransportListen();
		return;
	}

	if (g_mode == CommBridgeMode::Udp) {
		stopUdpTransportListen();
	}
}

int sendCommBridgeText(std::string text)
{
	if (!isCommBridgeOpen()) {
		return -1;
	}

	int result = -1;

	// 首次发送
	if (g_mode == CommBridgeMode::Uart) {
		result = sendUartText(text);  // 传值拷贝，保留 text 用于失败重试
	}
	else if (g_mode == CommBridgeMode::Udp) {
		result = sendUdpText(text);
	}
	else {
		return -1;
	}

	// 发信失败（返回值 <= 0 视为失败），尝试重新连接后重试一次
	if (result <= 0 && g_enabled) {
		std::cerr << "[WARN] 发信失败(返回值=" << result
		          << ")，尝试重新连接..." << std::endl;

		closeCommBridge();
		if (openCommBridge()) {
			std::cout << "[INFO] 重新连接成功，重试发送" << std::endl;
			if (g_mode == CommBridgeMode::Uart) {
				result = sendUartText(text);
			}
			else if (g_mode == CommBridgeMode::Udp) {
				result = sendUdpText(text);
			}
		}
		else {
			std::cerr << "[ERROR] 重新连接失败" << std::endl;
		}
	}

	return result;
}

bool isCommBridgeListenEnabled()
{
	return g_enabled && g_listenEnabled;
}

CommBridgeMode getCommBridgeMode()
{
	return g_mode;
}

bool isCommBridgePrintSend()
{
	return g_printSend;
}

bool isCommBridgePrintRecv()
{
	return g_printRecv;
}
