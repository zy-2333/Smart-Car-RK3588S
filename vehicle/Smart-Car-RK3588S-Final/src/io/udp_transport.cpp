/**
 * @brief UDP 传输模块实现
 * @details 实现 UDP 链路的参数解析、收发与监听线程管理逻辑。
 */

#include "udp_transport.hpp"

#include <atomic>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <thread>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SocketHandle = SOCKET;
static constexpr SocketHandle kInvalidSocket = INVALID_SOCKET;
#else
#include <arpa/inet.h>
#include <cerrno>
#include <netinet/in.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <unistd.h>
using SocketHandle = int;
static constexpr SocketHandle kInvalidSocket = -1;
#endif

namespace {

std::string g_sendEndpoint;
std::string g_recvEndpoint;
bool g_listenEnabled = false;

sockaddr_in g_sendAddr{};
sockaddr_in g_recvAddr{};

SocketHandle g_udpSendSocket = kInvalidSocket;
SocketHandle g_udpRecvSocket = kInvalidSocket;

moodycamel::BlockingConcurrentQueue<std::string>* g_recvQueue = nullptr;
std::thread g_udpListenThread;
std::atomic<bool> g_udpListenRunning{false};

#ifdef _WIN32
bool g_wsaInited = false;
#endif

void closeSocketHandle(SocketHandle& socketFd)
{
    if (socketFd == kInvalidSocket) {
        return;
    }

#ifdef _WIN32
    closesocket(socketFd);
#else
    close(socketFd);
#endif
    socketFd = kInvalidSocket;
}

#ifdef _WIN32
bool ensureWsaReady()
{
    if (g_wsaInited) {
        return true;
    }

    WSADATA wsaData;
    int result = WSAStartup(MAKEWORD(2, 2), &wsaData);
    if (result != 0) {
        std::cerr << "[ERROR] WSAStartup failed: " << result << std::endl;
        return false;
    }

    g_wsaInited = true;
    return true;
}

void cleanupWsa()
{
    if (g_wsaInited) {
        WSACleanup();
        g_wsaInited = false;
    }
}

bool isSocketTimeoutError()
{
    const int err = WSAGetLastError();
    return err == WSAETIMEDOUT || err == WSAEWOULDBLOCK;
}
#else
bool ensureWsaReady()
{
    return true;
}

void cleanupWsa()
{
}

bool isSocketTimeoutError()
{
    return errno == EAGAIN || errno == EWOULDBLOCK;
}
#endif

bool parseEndpoint(const std::string& endpoint, sockaddr_in& outAddr, const std::string& fieldName)
{
    const std::size_t colonPos = endpoint.rfind(':');
    if (colonPos == std::string::npos || colonPos == 0 || colonPos + 1 >= endpoint.size()) {
        std::cerr << "[ERROR] Invalid " << fieldName << ": " << endpoint
                  << ", expected format ip:port" << std::endl;
        return false;
    }

    const std::string ip = endpoint.substr(0, colonPos);
    const std::string portText = endpoint.substr(colonPos + 1);

    int port = 0;
    try {
        port = std::stoi(portText);
    }
    catch (...) {
        std::cerr << "[ERROR] Invalid " << fieldName << " port: " << portText << std::endl;
        return false;
    }

    if (port <= 0 || port > 65535) {
        std::cerr << "[ERROR] " << fieldName << " port out of range: " << port << std::endl;
        return false;
    }

    std::memset(&outAddr, 0, sizeof(outAddr));
    outAddr.sin_family = AF_INET;
    outAddr.sin_port = htons(static_cast<std::uint16_t>(port));

    if (inet_pton(AF_INET, ip.c_str(), &outAddr.sin_addr) != 1) {
        std::cerr << "[ERROR] Invalid " << fieldName << " ip: " << ip << std::endl;
        return false;
    }

    return true;
}

bool setSocketRecvTimeout(SocketHandle socketFd, int timeoutMs)
{
#ifdef _WIN32
    const DWORD timeout = static_cast<DWORD>(timeoutMs);
    return setsockopt(socketFd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout), sizeof(timeout)) == 0;
#else
    timeval timeout{};
    timeout.tv_sec = timeoutMs / 1000;
    timeout.tv_usec = (timeoutMs % 1000) * 1000;
    return setsockopt(socketFd, SOL_SOCKET, SO_RCVTIMEO, &timeout, sizeof(timeout)) == 0;
#endif
}

void udpListenLoop()
{
    static constexpr int kBufferSize = 2048;
    char buffer[kBufferSize];

    while (g_udpListenRunning.load(std::memory_order_acquire))
    {
        sockaddr_in remoteAddr{};
#ifdef _WIN32
        int remoteAddrLen = sizeof(remoteAddr);
        int recvLen = recvfrom(
            g_udpRecvSocket,
            buffer,
            kBufferSize,
            0,
            reinterpret_cast<sockaddr*>(&remoteAddr),
            &remoteAddrLen);
#else
        socklen_t remoteAddrLen = sizeof(remoteAddr);
        int recvLen = static_cast<int>(recvfrom(
            g_udpRecvSocket,
            buffer,
            kBufferSize,
            0,
            reinterpret_cast<sockaddr*>(&remoteAddr),
            &remoteAddrLen));
#endif

        if (recvLen > 0)
        {
            if (g_recvQueue != nullptr) {
                g_recvQueue->enqueue(std::string(buffer, buffer + recvLen));
            }
            continue;
        }

        if (recvLen == 0) {
            continue;
        }

        if (isSocketTimeoutError()) {
            continue;
        }

        std::cerr << "[WARN] UDP recvfrom failed, stop listen loop." << std::endl;
        break;
    }

    g_udpListenRunning.store(false, std::memory_order_release);
}

}  // namespace

bool configureUdpTransport(
    const std::string& sendEndpoint,
    const std::string& recvEndpoint,
    bool listenEnabled)
{
    closeUdpTransport();

    g_sendEndpoint = sendEndpoint;
    g_recvEndpoint = recvEndpoint;
    g_listenEnabled = listenEnabled;

    std::memset(&g_sendAddr, 0, sizeof(g_sendAddr));
    std::memset(&g_recvAddr, 0, sizeof(g_recvAddr));

    if (g_sendEndpoint.empty()) {
        std::cerr << "[ERROR] commBridge.sendIp is required in udp mode." << std::endl;
        return false;
    }

    if (!parseEndpoint(g_sendEndpoint, g_sendAddr, "commBridge.sendIp")) {
        return false;
    }

    if (g_listenEnabled)
    {
        if (g_recvEndpoint.empty()) {
            std::cerr << "[ERROR] commBridge.recvIp is required when udp listen=true." << std::endl;
            return false;
        }

        if (!parseEndpoint(g_recvEndpoint, g_recvAddr, "commBridge.recvIp")) {
            return false;
        }
    }

    return true;
}

bool openUdpTransport()
{
    if (isUdpTransportOpen()) {
        return true;
    }

    if (!ensureWsaReady()) {
        return false;
    }

    g_udpSendSocket = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_udpSendSocket == kInvalidSocket) {
        std::cerr << "[ERROR] Failed to create UDP send socket." << std::endl;
        cleanupWsa();
        return false;
    }

    if (!g_listenEnabled) {
        std::cout << "[INFO] UDP send target: " << g_sendEndpoint << std::endl;
        return true;
    }

    g_udpRecvSocket = socket(AF_INET, SOCK_DGRAM, IPPROTO_UDP);
    if (g_udpRecvSocket == kInvalidSocket) {
        std::cerr << "[ERROR] Failed to create UDP recv socket." << std::endl;
        closeSocketHandle(g_udpSendSocket);
        cleanupWsa();
        return false;
    }

    int reuseAddr = 1;
    if (setsockopt(
            g_udpRecvSocket,
            SOL_SOCKET,
            SO_REUSEADDR,
            reinterpret_cast<const char*>(&reuseAddr),
            sizeof(reuseAddr)) != 0)
    {
        std::cerr << "[WARN] Failed to set SO_REUSEADDR on UDP recv socket." << std::endl;
    }

    if (!setSocketRecvTimeout(g_udpRecvSocket, 100)) {
        std::cerr << "[WARN] Failed to set UDP recv timeout." << std::endl;
    }

    if (bind(g_udpRecvSocket, reinterpret_cast<const sockaddr*>(&g_recvAddr), sizeof(g_recvAddr)) != 0)
    {
        std::cerr << "[ERROR] Failed to bind UDP recv socket to " << g_recvEndpoint << std::endl;
        closeSocketHandle(g_udpRecvSocket);
        closeSocketHandle(g_udpSendSocket);
        cleanupWsa();
        return false;
    }

    std::cout << "[INFO] UDP send target: " << g_sendEndpoint << std::endl;
    std::cout << "[INFO] UDP listen addr: " << g_recvEndpoint << std::endl;

    return true;
}

bool closeUdpTransport()
{
    stopUdpTransportListen();
    closeSocketHandle(g_udpRecvSocket);
    closeSocketHandle(g_udpSendSocket);
    cleanupWsa();
    std::cout << "[INFO] UDP transport已关闭" << std::endl;
    return true;
}

bool isUdpTransportOpen()
{
    return g_udpSendSocket != kInvalidSocket;
}

bool startUdpTransportListen(moodycamel::BlockingConcurrentQueue<std::string>* recvQueue)
{
    if (!g_listenEnabled) {
        return true;
    }

    if (recvQueue == nullptr) {
        std::cerr << "[ERROR] recvQueue is null." << std::endl;
        return false;
    }

    if (!isUdpTransportOpen()) {
        std::cerr << "[ERROR] UDP transport is not open." << std::endl;
        return false;
    }

    if (g_udpRecvSocket == kInvalidSocket) {
        std::cerr << "[ERROR] UDP recv socket is invalid." << std::endl;
        return false;
    }

    if (g_udpListenRunning.load(std::memory_order_acquire)) {
        return true;
    }

    g_recvQueue = recvQueue;
    g_udpListenRunning.store(true, std::memory_order_release);
    g_udpListenThread = std::thread(udpListenLoop);
    return true;
}

void stopUdpTransportListen()
{
    g_udpListenRunning.store(false, std::memory_order_release);
    if (g_udpListenThread.joinable()) {
        g_udpListenThread.join();
    }
    g_recvQueue = nullptr;

    std::cout << "[INFO] UDP监听已停止" << std::endl;
}

int sendUdpText(const std::string& text)
{
    if (!isUdpTransportOpen()) {
        return -1;
    }

    const int dataLen = static_cast<int>(text.size());
    if (dataLen == 0) {
        return 0;
    }

    const int sent = static_cast<int>(sendto(
        g_udpSendSocket,
        text.data(),
        dataLen,
        0,
        reinterpret_cast<const sockaddr*>(&g_sendAddr),
        sizeof(g_sendAddr)));

    if (sent < 0) {
        std::cerr << "[WARN] UDP send failed." << std::endl;
    }

    return sent;
}
