"""monitor Flask 前端界面 —— 视频流展示 + 定位控制 + 裁判系统重置"""

import os
import socket
import time

import requests
from flask import (Flask, Response, render_template_string, jsonify,
                   send_from_directory)

from monitor.config import (
    LOC_CONTROL_HOST, LOC_CONTROL_PORT,
    REFEREE_SYSTEM_HOST, REFEREE_SYSTEM_PORT, REFEREE_SYSTEM_PATH,
    AUTO_SAVE_DIR,
)
from monitor.udp_receiver import VideoReceiverManager, PositionReceiver
from monitor.video_saver import VideoSaver

_INDEX_HTML: str | None = None
_receivers: VideoReceiverManager | None = None
_position_receiver: PositionReceiver | None = None
_saver_car: VideoSaver | None = None
_saver_loc: VideoSaver | None = None
# 录像保存目录绝对路径（AUTO_SAVE_DIR 为相对启动目录的路径，send_from_directory
# 需要绝对路径，否则会相对 Flask 的 root_path 解析导致目录错位）
_SAVE_DIR_ABS = os.path.abspath(AUTO_SAVE_DIR)


def _send_udp_command(cmd: str) -> bool:
    """发送纯文本 UDP 命令到定位控制系统"""
    target = (LOC_CONTROL_HOST, LOC_CONTROL_PORT)
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.sendto(cmd.encode("utf-8"), target)
        sock.close()
        print(f"[monitor] 已发送 UDP '{cmd}' -> {target[0]}:{target[1]}")
        return True
    except OSError as e:
        print(f"[monitor] 发送 UDP '{cmd}' 失败: {e}")
        return False


def _send_referee_command(data: dict) -> bool:
    """HTTP POST 重置命令到车载裁判系统（与 handle_for_ar Y 键同协议）

    单开通道，与小车控制/定位系统无关。请求失败返回 False，
    由调用方决定是否提示用户（外部系统不在线属于真实边界场景）。
    """
    url = f"http://{REFEREE_SYSTEM_HOST}:{REFEREE_SYSTEM_PORT}{REFEREE_SYSTEM_PATH}"
    try:
        requests.post(url, json=data, timeout=0.5)
        print(f"[monitor] 已发送裁判系统命令 {data} -> {url}")
        return True
    except requests.RequestException as e:
        print(f"[monitor] 发送裁判系统命令 {data} 失败: {e}")
        return False


def create_app(receivers: VideoReceiverManager,
               position_receiver: PositionReceiver | None = None,
               saver_car: VideoSaver | None = None,
               saver_loc: VideoSaver | None = None) -> Flask:
    global _receivers, _position_receiver, _saver_car, _saver_loc
    _receivers = receivers
    _position_receiver = position_receiver
    _saver_car = saver_car
    _saver_loc = saver_loc

    app = Flask(__name__)

    # ---- 页面 ----

    @app.route("/")
    def index():
        return render_template_string(_load_html())

    # ---- MJPEG 视频流 ----

    @app.route("/video/car")
    def video_car():
        def generate():
            last_jpeg = None
            while True:
                jpeg = _receivers.car.frame
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                if jpeg is not last_jpeg:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    last_jpeg = jpeg
                else:
                    time.sleep(0.02)
        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    @app.route("/video/loc")
    def video_loc():
        def generate():
            last_jpeg = None
            while True:
                jpeg = _receivers.loc.frame
                if jpeg is None:
                    time.sleep(0.05)
                    continue
                if jpeg is not last_jpeg:
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n")
                    last_jpeg = jpeg
                else:
                    time.sleep(0.02)
        return Response(generate(), mimetype="multipart/x-mixed-replace; boundary=frame")

    # ---- 车端在线检测（基于小车视频流 UDP 帧到达时间）----

    @app.route("/api/car/online")
    def api_car_online():
        """车端在线检测：基于小车视频流 UDP 帧的到达时间判定
        视频帧在最近 2 秒内到达 → 车端在线；否则视为离线"""
        if _receivers is None:
            return jsonify({"online": False})
        now = time.time()
        online = (now - _receivers.car.last_update) < 1.0
        return jsonify({"online": online})

    # ---- 定位（RESTful：GET 查位置，POST 发命令）----

    @app.route("/api/loc", methods=["GET"])
    def api_loc_get():
        if _position_receiver is None:
            return jsonify({"pos": None, "angle": 0, "ts": 0})
        pos = _position_receiver.pos
        return jsonify({
            "pos": list(pos) if pos else None,
            "angle": _position_receiver.angle,
            "ts": _position_receiver.last_update,
        })

    @app.route("/api/loc/<cmd>", methods=["POST"])
    def api_loc_control(cmd: str):
        if cmd not in ("quit", "redetect", "calib"):
            return jsonify({"ok": False, "error": f"未知命令: {cmd}"}), 400
        ok = _send_udp_command(cmd)
        return jsonify({"ok": ok})

    @app.route("/api/referee/reset", methods=["POST"])
    def api_referee_reset():
        """重置地图：HTTP POST 到裁判系统（同 handle_for_ar Y 键的 init_app_system）"""
        ok = _send_referee_command({"key": "init_app_system"})
        return jsonify({"ok": ok})

    # ---- 自动保存状态 ----

    @app.route("/api/save/status")
    def api_save_status():
        def _info(saver: VideoSaver | None):
            if saver is None:
                return {"enabled": False, "saving": False, "file": None}
            return {
                "enabled": saver.enabled,
                "saving": saver.is_saving,
                "file": saver.current_file,
            }
        return jsonify({"car": _info(_saver_car), "loc": _info(_saver_loc)})

    # ---- 历史记录（recording 保存路径下的录像回放）----

    @app.route("/history")
    def history():
        """历史记录页面（左侧文件列表 + 右侧原生播放器）"""
        return render_template_string(_load_html("history.html"))

    @app.route("/history/video/<path:filename>")
    def history_video(filename: str):
        """返回录像 MP4 文件（send_from_directory 自带 Range 支持，浏览器可拖动进度）"""
        return send_from_directory(_SAVE_DIR_ABS, filename)

    @app.route("/api/history/files")
    def api_history_files():
        """录像文件列表（recording 保存路径下按修改时间倒序，仅 .mp4）"""
        return jsonify({"files": _list_history_files()})

    return app


def run_monitor():
    """启动 monitor：UDP 视频接收 + Flask 前端界面"""
    from monitor.config import (
        MONITOR_FLASK_HOST, MONITOR_FLASK_PORT,
        CAR_VIDEO_LISTEN_HOST, CAR_VIDEO_LISTEN_PORT,
        LOC_VIDEO_LISTEN_HOST, LOC_VIDEO_LISTEN_PORT,
        ROBOT_POSITION_LISTEN_HOST, ROBOT_POSITION_LISTEN_PORT,
        AUTO_SAVE_ENABLED, AUTO_SAVE_DIR, AUTO_SAVE_NO_STREAM_TIMEOUT,
        AUTO_SAVE_CAR, AUTO_SAVE_LOC, AUTO_SAVE_TARGET_FPS,
    )

    saver_car = None
    saver_loc = None
    if AUTO_SAVE_ENABLED:
        if AUTO_SAVE_CAR:
            saver_car = VideoSaver(AUTO_SAVE_DIR, AUTO_SAVE_NO_STREAM_TIMEOUT, "CarVideo",
                                   target_fps=AUTO_SAVE_TARGET_FPS)
        if AUTO_SAVE_LOC:
            saver_loc = VideoSaver(AUTO_SAVE_DIR, AUTO_SAVE_NO_STREAM_TIMEOUT, "LocVideo",
                                   target_fps=AUTO_SAVE_TARGET_FPS)

    receivers = VideoReceiverManager(
        CAR_VIDEO_LISTEN_HOST, CAR_VIDEO_LISTEN_PORT,
        LOC_VIDEO_LISTEN_HOST, LOC_VIDEO_LISTEN_PORT,
        on_frame_car=saver_car.feed if saver_car else None,
        on_frame_loc=saver_loc.feed if saver_loc else None,
    )
    receivers.start_all()

    pos_receiver = PositionReceiver(ROBOT_POSITION_LISTEN_HOST, ROBOT_POSITION_LISTEN_PORT)
    pos_receiver.start()

    app = create_app(receivers, pos_receiver, saver_car, saver_loc)
    print(f"[monitor] HTTP http://{MONITOR_FLASK_HOST}:{MONITOR_FLASK_PORT}")

    try:
        app.run(host=MONITOR_FLASK_HOST, port=MONITOR_FLASK_PORT, debug=False, threaded=True)
    except KeyboardInterrupt:
        pass
    finally:
        print("关闭 monitor ...")
        receivers.stop_all()
        pos_receiver.stop()
        if saver_car:
            saver_car.stop()
        if saver_loc:
            saver_loc.stop()
        print("[monitor] 已退出")


def _load_html(name: str = "index.html") -> str:
    """加载 templates 下的 HTML 模板（仅缓存主页面 index.html）"""
    global _INDEX_HTML
    if name == "index.html" and _INDEX_HTML is not None:
        return _INDEX_HTML
    template_path = os.path.join(os.path.dirname(__file__), "templates", name)
    with open(template_path, "r", encoding="utf-8") as f:
        return f.read()


def _list_history_files() -> list[dict]:
    """列出录像保存目录下的 MP4 文件，按修改时间倒序"""
    if not os.path.isdir(_SAVE_DIR_ABS):
        return []
    files = []
    for name in os.listdir(_SAVE_DIR_ABS):
        if not name.lower().endswith(".mp4"):
            continue
        path = os.path.join(_SAVE_DIR_ABS, name)
        if not os.path.isfile(path):
            continue
        st = os.stat(path)
        files.append({
            "name": name,
            "size": st.st_size,
            "mtime": st.st_mtime,
        })
    files.sort(key=lambda f: f["mtime"], reverse=True)
    return files
