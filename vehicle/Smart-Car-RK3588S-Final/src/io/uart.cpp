/**
 * @brief UART 传输模块实现
 * @details 实现串口链路的收发、帧封装与接收监听逻辑。
 */

#include "uart.hpp"
#include <algorithm>
#include <iostream>
#include <vector>

#include "CSerialPort/SerialPort.h"
#include "CSerialPort/SerialPortInfo.h"
#include "moodycamel/blockingconcurrentqueue.h"

namespace {

constexpr char kFrameHead = static_cast<char>(0xAA);
constexpr char kFrameTail = static_cast<char>(0x55);

using UartBuffer = std::vector<char>;

class UartListener : public itas109::CSerialPortListener
{
public:
    UartListener(itas109::CSerialPort* sp, moodycamel::BlockingConcurrentQueue<std::string>* recvQueue)
        : p_sp(sp), recvQueue(recvQueue)
    {
    }

private:
    itas109::CSerialPort* p_sp;
    UartBuffer recvBuffer;
    moodycamel::BlockingConcurrentQueue<std::string>* recvQueue;

    void onReadEvent(const char* portName, unsigned int readBufferLen) override;
};

std::string processFrame(UartBuffer& frame);
UartBuffer packFrame(std::string str);

itas109::CSerialPort serialPort;
UartListener* p_listener = nullptr;

}  // namespace

void UartListener::onReadEvent(const char *portName, unsigned int readBufferLen)
{
    (void)portName;

    if (readBufferLen > 0)
    {
        char *data = new char[readBufferLen + 1];
        data[readBufferLen] = '\0';

        if (data)
        {
            int recLen = p_sp->readData(data, readBufferLen);

            if (recLen <= 0)
            {
                delete[] data;
                return;
            }

            for (char *c = data; c < data + recLen; c++) 
            {
                recvBuffer.push_back(*c);
            }            

            while (recvBuffer.size() >= 4) 
            {
                // 查找帧头
                auto headIt = std::find(recvBuffer.begin(), recvBuffer.end(), kFrameHead);
                // auto endIt = recvBuffer.end();
                if (headIt == recvBuffer.end())
                {
                    recvBuffer.clear();
                    break;
                }
                
                // 删除帧头之前的数据
                recvBuffer.erase(recvBuffer.begin(), headIt);

                // 查找帧尾
                auto tailIt = std::find(recvBuffer.begin(), recvBuffer.end(), kFrameTail);
                if (tailIt == recvBuffer.end())
                {
                    break; // 包只有一半，继续接收
                }

                // 提取完整帧
                UartBuffer frame(recvBuffer.begin(), tailIt + 1);
                recvBuffer.erase(recvBuffer.begin(), tailIt + 1);

                std::string dataStr = processFrame(frame);
                if (dataStr != "") 
                {
                    if (!recvQueue->enqueue(dataStr))
                    {
                        std::cout << "[WARN] Queue is full" << std::endl;
                    }
                }
            }

        }
        delete[] data;
        data = nullptr;
    }
}

void configureUartTransport(std::string portName, int baudRate)
{
    if (serialPort.isOpen()) {
        serialPort.close();
    }
    serialPort.init(portName.c_str(), baudRate);
}

bool openUartTransport()
{
    if (!serialPort.isOpen()) {
        return serialPort.open();
    }
    return true;
}

bool closeUartTransport()
{
    if (serialPort.isOpen()) {
        serialPort.close();
        std::cout << "[INFO] 串口已关闭" << std::endl;
    }
    return true;
}

bool isUartTransportOpen()
{
    return serialPort.isOpen();
}

bool startUartTransportListen(moodycamel::BlockingConcurrentQueue<std::string> *recvQueue)
{
    if (recvQueue == nullptr)
    {
        std::cerr << "[ERROR] 接收队列为空" << std::endl;
        return false;
    }
    if (!serialPort.isOpen())
    {
        std::cerr << "[ERROR] 串口未打开" << std::endl;
        return false;
    }

    serialPort.disconnectReadEvent();

    if (p_listener != nullptr) {
        delete p_listener;
    }
    p_listener = new UartListener(&serialPort, recvQueue);
    serialPort.connectReadEvent(p_listener);
    
    return true;
}

void stopUartTransportListen()
{
    serialPort.disconnectReadEvent();
    
    if (p_listener != nullptr) {
        delete p_listener;
        p_listener = nullptr;

        std::cout << "[INFO] UART监听已停止" << std::endl;
    }
}

int sendUartText(std::string str)
{
    if (!serialPort.isOpen() && !serialPort.open())
    {
        return -1;
    }
    UartBuffer frame = packFrame(str);
    // 直接传 vector 内部数据指针，避免 new[] + 逐字节拷贝 + delete[]
    int result = serialPort.writeData(frame.data(), frame.size());
    return result;
}

namespace {

std::string processFrame(UartBuffer &frame)
{
    // 检查基本帧组成信息
    if (frame.size() < 4) return "";

    if (frame[0] != kFrameHead) return "";
    if (frame[frame.size() - 1] != kFrameTail) return "";

    auto lenIt = frame.begin() + 1;
    if ((int)frame.size() != *lenIt + 4) return "";

    // 检查校验位
    auto checkIt = frame.begin() + 1 + *lenIt + 1;
    char checkSum = kFrameHead + *lenIt;
    std::string dataStr;
    for (auto c = lenIt + 1; c < checkIt; c++) {
        checkSum += *c;
        dataStr.push_back(*c);
    }
    if ((checkSum & 0xFF) != (*checkIt & 0xFF)) return "";

    return dataStr;
}

UartBuffer packFrame(std::string str)
{
    int lenData = str.size();
    int checkSum = kFrameHead + lenData;

    UartBuffer frame;
    frame.push_back(kFrameHead);
    frame.push_back(lenData);
    for (char c : str)
    {
        frame.push_back(c);
        checkSum += c;
    }
    frame.push_back(checkSum & 0xFF);
    frame.push_back(kFrameTail);

    return frame;
}

}  // namespace

std::string selectUartPortName()
{

    std::vector<itas109::SerialPortInfo> m_availablePortsList = itas109::CSerialPortInfo::availablePortInfos();

    int availablePortCount = (int)m_availablePortsList.size();

    if (m_availablePortsList.size() == 0)
    {
        std::cerr << "[ERROR] 无可用串口. 按回车键退出..." << std::endl;
        std::cin.get();
        
        return "";
    }

    std::cout << "可用串口:" << std::endl;

    for (int i = 1; i <= availablePortCount; ++i)
    {
        itas109::SerialPortInfo serialPortInfo = m_availablePortsList[i - 1];
        printf("%d - %s %s %s\n", i, serialPortInfo.portName, serialPortInfo.description, serialPortInfo.hardwareId);
    }

    std::cout << std::endl;

    int input = -1;
    do
    {
        printf("Input Index Of Port(1 - %d)\n", availablePortCount);
        std::cin >> input;

        if (input >= 1 && input <= (int)m_availablePortsList.size())
        {
            break;
        }
    } while (true);

    return m_availablePortsList[input - 1].portName;

}