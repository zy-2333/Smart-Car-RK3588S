#include "command_utils.hpp"

#include <cstdio>

#define MOV_PIT_US      (10000.0)
#define ENCODER_TRANS   (468750.0 * 3.1415926535 / 17.0 / MOV_PIT_US)

std::string makeAngleSpeedCommand(double angle, double speed, bool autoRotate, float rotateK)
{
    // 栈缓冲区替代多次 std::to_string + operator+ 拼接（原来每帧产生 3~4 个临时 string）
    char buf[48];
    const int len = snprintf(buf, sizeof(buf), "-angle.set %.6f %s %.1f -v.set %d", angle, autoRotate ? "1" : "0", rotateK, static_cast<int>(speed));
    return (len > 0 && len < static_cast<int>(sizeof(buf)))
        ? std::string(buf, static_cast<size_t>(len))
        : std::string();
}
