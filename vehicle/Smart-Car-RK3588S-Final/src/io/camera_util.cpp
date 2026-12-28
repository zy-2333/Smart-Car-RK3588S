#include "camera_util.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <csignal>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <iterator>

#ifndef _WIN32
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <filesystem>
#include <linux/videodev2.h>
#endif

namespace camera_util {

#ifndef _WIN32
namespace {

// ============================================================
// 记录本次运行是否由本模块冻结(SIGSTOP)了 rkaiq_3A_server
// 退出恢复自动曝光时仅当本标志为 true 才解冻(SIGCONT)，
// 避免干扰外部(非本程序)启动的 3A 进程。
// ============================================================
std::atomic<bool> g_3aFrozenByUs{false};

// ============================================================
// 按进程名查找 PID：遍历 /proc/<pid>/cmdline 匹配子串。
// 找不到返回 -1。
// ============================================================
int findProcessIdByName(const std::string& name)
{
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/proc", ec))
    {
        const std::string pidStr = entry.path().filename().string();
        if (pidStr.empty() ||
            !std::all_of(pidStr.begin(), pidStr.end(),
                         [](unsigned char c) { return std::isdigit(c) != 0; })) {
            continue;
        }

        std::ifstream cmdFile(entry.path().string() + "/cmdline");
        std::string cmdLine((std::istreambuf_iterator<char>(cmdFile)),
                            std::istreambuf_iterator<char>());
        if (cmdLine.find(name) != std::string::npos) {
            return std::stoi(pidStr);
        }
    }
    return -1;
}

// ============================================================
// 查询 V4L2 控件是否存在且可用（未被驱动禁用）
// ============================================================
bool isCtrlAvailable(int fd, unsigned int ctrlId)
{
    struct v4l2_queryctrl qctrl = {};
    qctrl.id = ctrlId;
    if (ioctl(fd, VIDIOC_QUERYCTRL, &qctrl) != 0) {
        return false;
    }
    return (qctrl.flags & V4L2_CTRL_FLAG_DISABLED) == 0;
}

}  // namespace
#endif

void printCameraList()
{
#ifdef _WIN32
    std::cerr << "[WARN] 摄像头列表打印仅在 Linux 上可用" << std::endl;
    return;
#else
    std::cout << "========== 摄像头设备列表 ==========" << std::endl;
    int foundCount = 0;

    // 遍历 /dev 目录下所有 video* 前缀节点（仅查询，不长期占用设备）
    std::error_code ec;
    for (const auto& entry : std::filesystem::directory_iterator("/dev", ec))
    {
        const std::string name = entry.path().filename().string();
        if (name.rfind("video", 0) != 0) {
            continue;
        }

        const std::string path = entry.path().string();
        int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK);
        if (fd < 0) {
            std::cerr << "[WARN] 打开摄像头 " << path << " 失败: "
                      << std::strerror(errno) << std::endl;
            continue;
        }

        // 查询设备能力：driver / card / bus_info / 采集方向
        struct v4l2_capability cap = {};
        if (ioctl(fd, VIDIOC_QUERYCAP, &cap) != 0) {
            std::cerr << "[WARN] 查询摄像头能力失败: " << path << std::endl;
            ::close(fd);
            continue;
        }

        const bool capture = (cap.capabilities &
            (V4L2_CAP_VIDEO_CAPTURE | V4L2_CAP_VIDEO_CAPTURE_MPLANE)) != 0;
        std::cout << "[CAM] " << path
                  << " | driver: " << cap.driver
                  << " | card: " << cap.card
                  << " | bus_info: " << cap.bus_info
                  << " | 支持采集: " << (capture ? "是" : "否")
                  << std::endl;
        ++foundCount;
        ::close(fd);
    }

    if (foundCount == 0) {
        std::cerr << "[WARN] 未检测到摄像头设备 (/dev/video*)" << std::endl;
    }
    std::cout << "========== 摄像头设备列表结束 ==========" << std::endl;
#endif
}

bool lockCameraExposure(const std::string& devicePath, bool freeze3aService)
{
#ifdef _WIN32
    std::cerr << "[WARN] 摄像头曝光锁定仅在 Linux 上可用" << std::endl;
    return false;
#else
    // ============ 第零步：冻结 rkaiq_3A_server（仅 RK sensor 需要） ============
    // OV13855 无硬件自动曝光控件（EXPOSURE_AUTO），自动曝光由 rkaiq_3A_server
    // 软件实现并周期性回写 sensor（实测约 0.4s 覆盖手动写入值）。
    // 采用 SIGSTOP 暂停进程而非杀死：杀进程会断开 3A 与采集进程的协作连接，
    // 导致采集线程卡死、画面黑/灰且无法恢复；暂停则进程上下文完整保留，
    // 解冻后 3A 原地继续，AE/AWB 无感续接。
    // 需要 root/CAP_KILL 权限发送信号。
    if (freeze3aService) {
        const int pid = findProcessIdByName("rkaiq_3A_server");
        if (pid < 0) {
            std::cout << "[INFO] 未发现 rkaiq_3A_server 进程，无需冻结" << std::endl;
        } else if (::kill(pid, SIGSTOP) != 0) {
            std::cerr << "[WARN] 冻结 rkaiq_3A_server(PID=" << pid << ")失败: "
                      << std::strerror(errno)
                      << "(需要 root/CAP_KILL)，锁定值可能被自动曝光改回" << std::endl;
            return false;
        } else {
            // 记录本次冻结过 3A：程序退出时需要解冻恢复自动曝光
            g_3aFrozenByUs.store(true, std::memory_order_release);
            std::cout << "[INFO] 已冻结 rkaiq_3A_server(PID=" << pid
                      << ")，软件自动曝光已暂停" << std::endl;
        }
    }

    // 打开设备：设置控件需要读写权限
    int fd = ::open(devicePath.c_str(), O_RDWR | O_NONBLOCK);
    if (fd < 0) {
        std::cerr << "[WARN] 打开摄像头 " << devicePath << " 失败: "
                  << std::strerror(errno) << std::endl;
        return false;
    }

    // 确认是采集设备
    // 确认设备可用：sensor subdev 节点（/dev/v4l-subdevN）不支持
    // VIDIOC_QUERYCAP（该接口仅对 video 采集节点有效），
    // 失败时按路径名判断，subdev 节点跳过能力检查继续执行控件操作。
    struct v4l2_capability cap = {};
    if (ioctl(fd, VIDIOC_QUERYCAP, &cap) != 0) {
        if (devicePath.find("v4l-subdev") == std::string::npos) {
            std::cerr << "[WARN] 查询摄像头能力失败: " << devicePath << std::endl;
            ::close(fd);
            return false;
        }
    }

    // ============ 第一步：关闭自动曝光 ============
    // 支持 EXPOSURE_AUTO 的设备（如 USB 摄像头）切换为手动曝光模式；
    // 无此控件的 sensor（如 OV13855，AE 由 rkaiq 软件控制）跳过，
    // 第零步停服务已等效关闭自动曝光。
    if (isCtrlAvailable(fd, V4L2_CID_EXPOSURE_AUTO)) {
        struct v4l2_control ctrl = {};
        ctrl.id = V4L2_CID_EXPOSURE_AUTO;
        ctrl.value = V4L2_EXPOSURE_MANUAL;
        if (ioctl(fd, VIDIOC_S_CTRL, &ctrl) != 0) {
            std::cerr << "[WARN] 设置手动曝光模式失败: " << devicePath
                      << " (" << std::strerror(errno) << ")" << std::endl;
            ::close(fd);
            return false;
        }
    }

    // ============ 第二步：确定曝光时间控件 ============
    // 优先标准控件 EXPOSURE_ABSOLUTE（相机类），回退旧式 EXPOSURE（用户类）。
    // OV13855 的曝光控件即 EXPOSURE（0x00980911 = V4L2_CID_BASE+17）。
    unsigned int exposureCtrlId = V4L2_CID_EXPOSURE_ABSOLUTE;
    if (!isCtrlAvailable(fd, V4L2_CID_EXPOSURE_ABSOLUTE)) {
        if (isCtrlAvailable(fd, V4L2_CID_EXPOSURE)) {
            exposureCtrlId = V4L2_CID_EXPOSURE;
        } else {
            std::cerr << "[WARN] 设备 " << devicePath
                      << " 不支持曝光时间控件 (EXPOSURE_ABSOLUTE/EXPOSURE)" << std::endl;
            ::close(fd);
            return false;
        }
    }

    // ============ 第三步：读取当前曝光值并写回固定（锁定当前值） ============
    // 停 3A 服务后读到的即为自动曝光最后收敛值，写回后不再被改动
    struct v4l2_control ctrl = {};
    ctrl.id = exposureCtrlId;
    if (ioctl(fd, VIDIOC_G_CTRL, &ctrl) != 0) {
        std::cerr << "[WARN] 读取当前曝光值失败: " << devicePath << std::endl;
        ::close(fd);
        return false;
    }
    const int lockedExposure = ctrl.value;

    ctrl.id = exposureCtrlId;
    ctrl.value = lockedExposure;
    if (ioctl(fd, VIDIOC_S_CTRL, &ctrl) != 0) {
        std::cerr << "[WARN] 写回锁定曝光值失败: " << devicePath
                  << " (" << std::strerror(errno) << ")" << std::endl;
        ::close(fd);
        return false;
    }

    // ============ 第四步：读回确认（仅打印，部分驱动会对曝光值做量化舍入） ============
    ctrl.id = exposureCtrlId;
    int confirmed = -1;
    if (ioctl(fd, VIDIOC_G_CTRL, &ctrl) == 0) {
        confirmed = ctrl.value;
    }
    ::close(fd);

    std::cout << "[INFO] 已锁定摄像头曝光: " << devicePath
              << " | 曝光值=" << lockedExposure
              << (confirmed >= 0 ? " | 读回确认=" + std::to_string(confirmed)
                                 : " | 读回确认失败")
              << " | 模式=手动" << std::endl;
    return true;
#endif
}

void restoreAutoExposure()
{
#ifdef _WIN32
    std::cerr << "[WARN] 摄像头自动曝光恢复仅在 Linux 上可用" << std::endl;
    return;
#else
    // 本次运行未冻结过 3A：直接返回，不干扰外部已运行的 3A 进程
    if (!g_3aFrozenByUs.load(std::memory_order_acquire)) {
        return;
    }

    // 解冻(SIGCONT) rkaiq_3A_server：进程原地继续，上下文完整保留，
    // AE/AWB 立即恢复接管 sensor，画面不会因重启而异常
    const int pid = findProcessIdByName("rkaiq_3A_server");
    // 无论成败重置标志，保证只尝试解冻一次
    g_3aFrozenByUs.store(false, std::memory_order_release);

    if (pid < 0) {
        std::cerr << "[WARN] 未找到 rkaiq_3A_server 进程，无法解冻" << std::endl;
        return;
    }
    if (::kill(pid, SIGCONT) != 0) {
        std::cerr << "[WARN] 解冻 rkaiq_3A_server(PID=" << pid << ")失败: "
                  << std::strerror(errno)
                  << "(需要 root/CAP_KILL)，自动曝光未恢复" << std::endl;
        return;
    }
    std::cout << "[INFO] 已解冻 rkaiq_3A_server(PID=" << pid
              << ")，自动曝光已恢复" << std::endl;
#endif
}

}  // namespace camera_util
