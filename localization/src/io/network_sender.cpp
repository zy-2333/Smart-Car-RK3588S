#include "apriltag_localization/network_sender.h"
#include <iostream>
#include <cstring>  // 补充头文件
#include <cerrno>   // Linux 错误码
#include <limits>
#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>  // 包含 inet_pton (Windows Vista+)
#pragma comment(lib, "ws2_32.lib")
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#endif

NetworkSender::NetworkSender() : targetPort(0), sock(-1), initialized(false) {
#ifdef _WIN32
    memset(&wsaData, 0, sizeof(wsaData));
#endif
    memset(&serverAddr, 0, sizeof(serverAddr));
}

NetworkSender::~NetworkSender() {
    if (initialized) {
#ifdef _WIN32
        closesocket(sock);
        WSACleanup();
#else
        close(sock);
#endif
        // 重置状态，避免重复析构
        initialized = false;
        sock = -1;
        targetPort = 0;
    }
}

bool NetworkSender::initialize(const std::string& address, int port) {
    // 1. 校验端口合法性
    if (port < 0 || port > 65535) {
        std::cerr << "Invalid port number: " << port << " (must be 0-65535)" << std::endl;
        return false;
    }
    targetAddress = address;
    targetPort = port;

#ifdef _WIN32
    // Initialize Winsock
    int result = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (result != 0) {
        std::cerr << "WSAStartup failed: " << result << std::endl;
        return false;
    }
#endif

    // Create socket
#ifdef _WIN32
    sock = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
#else
    sock = socket(AF_INET, SOCK_DGRAM, 0);
#endif

    if (sock < 0) {
#ifdef _WIN32
        std::cerr << "Error creating socket: WSA error " << WSAGetLastError() << std::endl;
        WSACleanup();
#else
        std::cerr << "Error creating socket: errno " << errno << " (" << strerror(errno) << ")" << std::endl;
#endif
        return false;
    }

    // Configure server address
    serverAddr.sin_family = AF_INET;
    serverAddr.sin_port = htons(targetPort);
    // 校验 htons 结果（理论上不会失败，但防御性编程）
    if (serverAddr.sin_port == 0 && port != 0) {
        std::cerr << "htons failed for port: " << port << std::endl;
        return false;
    }

    // 统一使用 inet_pton（跨平台兼容，Windows 需要 Vista+）
    int addrResult = 0;
#ifdef _WIN32
    addrResult = inet_pton(AF_INET, targetAddress.c_str(), &serverAddr.sin_addr);
#else
    addrResult = inet_pton(AF_INET, targetAddress.c_str(), &serverAddr.sin_addr);
#endif

    if (addrResult == 0) {
        std::cerr << "Invalid IPv4 address format: " << targetAddress << std::endl;
        return false;
    } else if (addrResult < 0) {
#ifdef _WIN32
        std::cerr << "inet_pton failed: WSA error " << WSAGetLastError() << std::endl;
#else
        std::cerr << "inet_pton failed: errno " << errno << " (" << strerror(errno) << ")" << std::endl;
#endif
        return false;
    }

    initialized = true;
    return true;
}

bool NetworkSender::send(const std::string& data) {
    if (!initialized) {
        std::cerr << "NetworkSender not initialized" << std::endl;
        return false;
    }

    if (data.size() > static_cast<std::size_t>((std::numeric_limits<int>::max)())) {
        std::cerr << "Data payload too large for sendto: " << data.size() << std::endl;
        return false;
    }
    const int payloadLength = static_cast<int>(data.size());

    // 可选：设置 sendto 超时（示例：5秒超时）
    struct timeval timeout;
    timeout.tv_sec = 5;
    timeout.tv_usec = 0;
#ifdef _WIN32
    DWORD timeoutMs = 5000;
    if (setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, (const char*)&timeoutMs, sizeof(timeoutMs)) < 0) {
        std::cerr << "Set send timeout failed: WSA error " << WSAGetLastError() << std::endl;
    }
#else
    if (setsockopt(sock, SOL_SOCKET, SO_SNDTIMEO, &timeout, sizeof(timeout)) < 0) {
        std::cerr << "Set send timeout failed: errno " << errno << " (" << strerror(errno) << ")" << std::endl;
    }
#endif

    int bytesSent = sendto(sock, data.c_str(), payloadLength, 0,
                               (struct sockaddr*)&serverAddr, sizeof(serverAddr));

    if (bytesSent < 0) {
#ifdef _WIN32
        int error = WSAGetLastError();
        std::cerr << "Error sending data: WSA error " << error << std::endl;
#else
        std::cerr << "Error sending data: errno " << errno << " (" << strerror(errno) << ")" << std::endl;
#endif
        return false;
    }

    // std::cout << "Sent " << bytesSent << " bytes: " << data << std::endl;
    return true;
}