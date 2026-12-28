"""
手柄控制 AR 小车
使用 inputs 库读取手柄输入，通过 HTTP POST 发送控制指令到小车

依赖安装：pip install inputs requests

手柄映射（Xbox / 通用手柄）：
  右扳机 (ABS_RZ) → 前进 (w)
  左扳机 (ABS_Z)  → 后退 (s)
  左摇杆 X (ABS_X) → 转向 (a/d + turn_val)
  Y 键 (BTN_NORTH)  → init_app_system

架构说明：
  后台线程阻塞读取手柄事件并更新全局状态，主线程以固定频率读取状态并发送。
  多通道并行发送（ThreadPoolExecutor），避免串行 HTTP 导致多通道时发送频率下降。
"""

import inputs
import requests
import threading
import time
import sys
from concurrent.futures import ThreadPoolExecutor

# ============================================================
# 可设置常量
# ============================================================

# 最大前进速度（右扳机推到底时发送的 val 值，范围 0.0~1.0）
MAX_FORWARD_SPEED = 0.05

# 最大后退速度（左扳机推到底时发送的 val 值，范围 0.0~1.0）
MAX_BACKWARD_SPEED = MAX_FORWARD_SPEED

# 最大转向角（左摇杆 X 轴推到底时发送的 val 值，范围 0.0~1.0）
MAX_STEERING_ANGLE = 2.5

# AR 小车控制 API 地址
API_HOST = "192.168.4.31"
API_PORT = 5000
API_URL = f"http://{API_HOST}:{API_PORT}/api/sim_control"

# 发送间隔（秒），20 Hz
SEND_INTERVAL = 0.05

# ============================================================

# 全局手柄状态（后台线程写入，主线程读取）
_state = {
    "left_x": 0.0,         # 左摇杆 X（-1.0=左, +1.0=右）
    "left_trigger": 0.0,   # 左扳机（0.0~1.0）
    "right_trigger": 0.0,  # 右扳机（0.0~1.0）
    "btn_y": False,        # Y 键（按下为 True，松开为 False）
}
_state_lock = threading.Lock()

# 并行发送线程池（多通道指令并发发出，不阻塞主循环）
_post_pool = ThreadPoolExecutor(max_workers=4)


def _read_gamepad():
    """后台线程：阻塞读取手柄事件，更新全局状态"""
    try:
        while True:
            for ev in inputs.get_gamepad():
                with _state_lock:
                    if ev.code == "ABS_X":
                        _state["left_x"] = ev.state / 32768.0
                    elif ev.code == "ABS_Z":
                        _state["left_trigger"] = ev.state / 255.0
                    elif ev.code == "ABS_RZ":
                        _state["right_trigger"] = ev.state / 255.0
                    elif ev.code == "BTN_NORTH":
                        _state["btn_y"] = ev.state == 1
    except EOFError:
        print("\n手柄已断开连接，请重新插拔后重启程序")
    except Exception as e:
        print(f"\n手柄读取异常: {e}")


def _fire_post(data: dict):
    """在线程池中执行，静默忽略网络错误"""
    try:
        requests.post(API_URL, json=data, timeout=0.5)
    except Exception:
        pass


def main():
    # 检测手柄
    try:
        gamepads = inputs.devices.gamepads
        if not gamepads:
            print("未检测到手柄设备，请连接手柄后重试")
            sys.exit(1)
        print(f"已连接手柄: {gamepads[0].name}")
    except AttributeError:
        print("无法枚举手柄设备列表，尝试直接读取...")

    print(f"API 地址:      {API_URL}")
    print(f"最大前进速度:   {MAX_FORWARD_SPEED}")
    print(f"最大后退速度:   {MAX_BACKWARD_SPEED}")
    print(f"最大转向角:     {MAX_STEERING_ANGLE}")
    print("按 Ctrl+C 退出\n")

    # 启动后台读取线程
    threading.Thread(target=_read_gamepad, daemon=True, name="gamepad").start()

    btn_y_sent = False  # 上升沿检测：避免按住 Y 时重复发送

    try:
        next_tick = time.perf_counter()
        while True:
            with _state_lock:
                left_x = _state["left_x"]
                left_trigger = _state["left_trigger"]
                right_trigger = _state["right_trigger"]
                btn_y = _state["btn_y"]

            # 前进 (w) — 右扳机
            if right_trigger > 0:
                _post_pool.submit(_fire_post, {"key": "w", "val": round(right_trigger * MAX_FORWARD_SPEED, 4)})

            # 后退 (s) — 左扳机
            if left_trigger > 0:
                _post_pool.submit(_fire_post, {"key": "s", "val": round(left_trigger * MAX_BACKWARD_SPEED, 4)})

            # 转向 — 左摇杆 X 轴
            # 左推 → ABS_X 为负 → 发送 a；右推 → ABS_X 为正 → 发送 d
            steer = left_x * MAX_STEERING_ANGLE
            if steer < 0:
                _post_pool.submit(_fire_post, {"key": "a", "turn_val": round(-steer, 4)})
            elif steer > 0:
                _post_pool.submit(_fire_post, {"key": "d", "turn_val": round(steer, 4)})

            # Y 键 — init_app_system（上升沿触发，避免按住时重复发送）
            if btn_y and not btn_y_sent:
                _post_pool.submit(_fire_post, {"key": "init_app_system"})
                btn_y_sent = True
            elif not btn_y:
                btn_y_sent = False

            # 固定时步：补偿循环体耗时，避免 time.sleep 累积漂移
            next_tick += SEND_INTERVAL
            sleep_time = next_tick - time.perf_counter()
            if sleep_time > 0:
                time.sleep(sleep_time)

    except KeyboardInterrupt:
        print("\n已退出")
    finally:
        _post_pool.shutdown(wait=False)


if __name__ == "__main__":
    main()
