#pragma once

#include <string>

// ============================================================
// 摄像头 V4L2 工具模块
//
// 本项目帧来源为共享内存（外部采集进程写入 /shm_ar_video），
// 本模块负责直接操作摄像头 V4L2 设备节点：
//   - 枚举 /dev/video* 并打印摄像头列表（driver / card / bus_info / 采集能力）
//   - 锁定指定设备当前曝光值（固定当前曝光时间）
//
// 平台差异说明（RK3588 + OV13855）：
//   OV13855 无硬件自动曝光控件（EXPOSURE_AUTO），自动曝光由
//   rkaiq_3A_server 服务软件实现并周期性回写 sensor（实测约 0.4s
//   覆盖手动写入值）。因此锁定前必须先冻结该进程（SIGSTOP，需
//   root/CAP_KILL），冻结后曝光值写死保持；AWB（自动白平衡）随之
//   固定，场景色温剧变时画面可能偏色。
//   注意：不能 kill 杀死该进程（会断开与采集进程的协作连接，
//   导致采集卡死、画面黑/灰），冻结/解冻用 SIGSTOP/SIGCONT。
//
// 所有函数失败时仅打印警告并返回，不阻断主流程（共享内存取帧不受影响）。
// V4L2 为 Linux 专属接口，Windows 下编译时函数退化为警告空操作。
// ============================================================
namespace camera_util {

/**
 * @brief 枚举并打印 /dev/video* 摄像头设备列表
 *
 * 遍历 /dev 下 video 前缀节点，逐个 VIDIOC_QUERYCAP 查询能力，
 * 打印设备路径、驱动名、card 名、bus_info 以及是否支持采集。
 * 无设备或查询失败时打印 [WARN]，不影响程序继续运行。
 */
void printCameraList();

/**
 * @brief 锁定指定设备当前曝光值
 * @param devicePath     摄像头设备节点路径，如 "/dev/v4l-subdev2"
 * @param freeze3aService 是否先冻结 rkaiq_3A_server 进程（RK sensor 无
 *                      硬件自动曝光时必填 true，否则锁定值会被软件 AE 改回；
 *                      冻结用 SIGSTOP 暂停而非杀死，需 root/CAP_KILL）
 * @return 锁定是否成功（失败时已打印警告，不影响主流程）
 *
 * 流程：可选冻结 rkaiq_3A_server → 关闭自动曝光（支持 EXPOSURE_AUTO 时）
 * → 读当前曝光时间并写回固定 → 读回确认。
 * 曝光控件优先 EXPOSURE_ABSOLUTE，回退旧式 EXPOSURE（0x00980911）。
 */
bool lockCameraExposure(const std::string& devicePath, bool freeze3aService);

/**
 * @brief 恢复自动曝光：解冻 rkaiq_3A_server 进程
 *
 * 仅当本次运行通过 lockCameraExposure 成功冻结过该进程时才执行解冻，
 * 未冻结过则直接返回（避免干扰外部已运行的 3A 进程）。
 * SIGCONT 解冻后 3A 原地继续，AE/AWB 立即恢复，画面不会异常。
 * 应在本程序退出时（所有任务线程结束后）调用。
 */
void restoreAutoExposure();

}  // namespace camera_util
