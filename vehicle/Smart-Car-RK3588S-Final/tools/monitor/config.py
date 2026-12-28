"""monitor 可配置参数"""

# ---- 小车视频流 UDP 接收（car 推流至此，monitor 监听）----
CAR_VIDEO_LISTEN_HOST = "0.0.0.0"
CAR_VIDEO_LISTEN_PORT = 9008

# ---- 定位视频流 UDP 接收（外部系统推流，monitor 监听）----
LOC_VIDEO_LISTEN_HOST = "0.0.0.0"
LOC_VIDEO_LISTEN_PORT = 9006

# ---- 定位控制 UDP 发送（monitor 发送 quit/redetect 的目标）----
LOC_CONTROL_HOST = "127.0.0.1"
LOC_CONTROL_PORT = 9007

# ---- 裁判系统 HTTP 发送（"重置地图"按钮目标，单开通道，与小车控制/定位通道独立）----
REFEREE_SYSTEM_HOST = "192.168.135.31"        # 裁判系统地址
REFEREE_SYSTEM_PORT = 5000                  # 裁判系统端口
REFEREE_SYSTEM_PATH = "/api/sim_control"    # 重置接口路径（与 handle_for_ar Y 键一致）

# ---- 机器人位置 UDP 接收（定位系统发送 robot_position JSON，monitor 监听）----
ROBOT_POSITION_LISTEN_HOST = "0.0.0.0"
ROBOT_POSITION_LISTEN_PORT = 9009

# ---- 状态轮询间隔（毫秒）----
POLL_INTERVAL_MS = 200

# ---- UDP 分片协议参数 ----
FRAGMENT_HEADER_SIZE = 12  # frame_id:u32 + chunk_idx:u16 + total_chunks:u16 + total_size:u32
REASSEMBLY_TIMEOUT = 0.1   # 超时清理未完成的帧（秒）
MAX_UDP_PAYLOAD = 65535    # 单个 UDP 包最大载荷（含分片头）
CHUNK_DATA_SIZE = MAX_UDP_PAYLOAD - FRAGMENT_HEADER_SIZE

# ---- 自动保存视频流（接收到视频流时自动保存到本地）----
AUTO_SAVE_ENABLED = True            # 是否启用自动保存
AUTO_SAVE_DIR = "recordings"        # 保存目录（自动创建）
AUTO_SAVE_NO_STREAM_TIMEOUT = 1.0   # 无视频流多少秒后自动停止保存
AUTO_SAVE_TARGET_FPS = 30.0          # 目标录制帧率，自适应丢帧/补帧
AUTO_SAVE_CAR = True                # 保存小车视频流
AUTO_SAVE_LOC = False               # 保存定位视频流

# ---- monitor Flask 端口 ----
MONITOR_FLASK_HOST = "0.0.0.0"
MONITOR_FLASK_PORT = 5000
