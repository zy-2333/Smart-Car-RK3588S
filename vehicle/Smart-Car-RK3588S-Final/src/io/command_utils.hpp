#pragma once

#include <string>

/**
 * @brief 生成舵机+速度控制指令字符串
 *
 * 格式："-angle.set <angle> -v.set <speed>"
 * 用于通过 UART/UDP 发送给下位机 MCU。
 *
 * @param angle 舵机角度值（浮点，保留两位小数）
 * @param speed 速度值（会被截断为整数）
 * @return 格式化的指令字符串
 */
std::string makeAngleSpeedCommand(double angle, double speed, bool autoRotate=true, float rotateK=1.0f);
