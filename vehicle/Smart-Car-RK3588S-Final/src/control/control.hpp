#pragma once

#include <vector>

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

namespace control {

// ============================================================
// 转向模式
// ============================================================
enum class SteeringMode
{
    None,
    PD
};

// ============================================================
// 速度-PD 参数映射条目
// config.json 中的 "speed_pd" 数组的每一项
// speed:     该组参数对应的速度阈值
// kp/kp2/kd: 该速度下的 PD 增益（含非线性项 kp2）
// nearRate:  近处采样高度比例（图像空间），采样 Y = nearRate * imageSize.height
// farRate:   远处采样高度比例（图像空间），采样 Y = farRate * imageSize.height
// farWeight: 远处误差在加权平均中的权重 (0~1)，0=只看近处，1=只看远处
// ============================================================
struct SpeedPD
{
    double speed = 0.0;
    double kp = 0.0;
    double kp2 = 0.0;
    double kd = 0.0;
    double nearRate = 0.7;
    double farRate = 0.4;
    double farWeight = 0.0;
    // 曲率补偿系数（像素/弧度），默认 0=不补偿。
    // 右弯时 sideline 内 curveOffsetPx = coeff × 边线首尾方向角度差(rad)。
    // 例：右弯 10°（≈0.175 rad），coeff=50 → 补偿 8.75 px。
    double curveCoeff = 0.0;
    // 旋转系数K（传给下位机的 rotateK），默认 0=关闭（autoRotate=true 由下位机自行旋转）。
    // 非零时 autoRotate=false 并传入此值，不同速度可配置不同 rotateK。
    double rotateK = 0.0;
};

// ============================================================
// 初始化
// ============================================================

// 从 config.json "control" 段解析全部参数并初始化
// 包含：PD 模式、error_filter_alpha、speed_pd 表
void initFromConfig(const nlohmann::json& controlConfig);

// ============================================================
// 计算函数
// ============================================================

double computeSteeringPD(double error);

// ============================================================
// 状态查询
// ============================================================

// 获取当前转向模式
SteeringMode getSteeringMode();

// 获取当前 nearRate / farRate（图像空间比例，由当前速度匹配的 speed_pd 条目决定）
double getNearRate();
double getFarRate();

// 获取当前 rotateK（由当前速度匹配的 speed_pd 条目决定）
double getRotateK();

// ============================================================
// 速度管理
// ============================================================

// 设置基础速度（瞬时）：更新内部状态 + 匹配 PD 参数
void setSpeed(double speed);

// 设置基础速度（平滑过渡）：在 smoothMs 毫秒内从当前速度线性过渡到 speed
// smoothMs <= 0 时退化为瞬时 setSpeed(speed)
void setSpeed(double speed, int smoothMs);

// 获取当前基础速度（若平滑调速活跃则自动推进插值并更新 PD 参数）
double getSpeed();

// ============================================================
// 路径→转向输出
// ============================================================

/**
 * @brief 根据图像空间路径计算转向输出（PD 控制）
 *
 * 在图像空间路径上按 nearRate/farRate 两个高度采样横向偏差并加权平均，
 * 使用非线性 PD：output = kp*err + kp2*err*|err| + kd*delta_err
 * 最终输出钳位到 ±0.535 rad
 *
 * @param imagePath 图像空间路径点列（cv::Point2f，按 Y 递减排列，底→顶）
 * @param imageSize 图像尺寸（用于中心参考线 imageSize.width/2 及采样高度计算）
 * @param speed     当前基础速度
 * @param output    输出的舵机角度值（rad，钳位 ±0.535）
 * @return 计算成功返回 true
 */
bool computeControlOutputByPath(
    const std::vector<cv::Point2f>& imagePath,
    const cv::Size& imageSize,
    double speed,
    double& output,
    float& errorNear
);

}  // namespace control
