#ifndef NETWORK_SENDER_H
#define NETWORK_SENDER_H

#include <string>

#ifdef _WIN32
    #include <winsock2.h>
    #include <ws2tcpip.h>
    #pragma comment(lib, "ws2_32.lib")
#else
    #include <sys/socket.h>
    #include <netinet/in.h>
    #include <arpa/inet.h>
    #include <unistd.h>
#endif

class NetworkSender {
public:
    NetworkSender();
    ~NetworkSender();

    /**
     * 初始化网络连接
     * @param address 目标IP地址
     * @param port 目标端口
     * @return 是否初始化成功
     */
    bool initialize(const std::string& address, int port);

    /**
     * 发送字符串数据
     * @param data 要发送的字符串数据
     * @return 是否发送成功
     */
    bool send(const std::string& data);

private:
    std::string targetAddress;
    int targetPort;
#ifdef _WIN32
    SOCKET sock;
    WSADATA wsaData;
#else
    int sock;
#endif
    struct sockaddr_in serverAddr;
    bool initialized;
};

#endif // NETWORK_SENDER_H