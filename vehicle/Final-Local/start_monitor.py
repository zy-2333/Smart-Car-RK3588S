"""Local Windows entry point for the unchanged RK3588S monitor."""

import argparse
import logging
import os
from pathlib import Path
import sys
import webbrowser

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "Smart-Car-RK3588S-Final"
os.chdir(HERE)
sys.path.insert(0, str(SOURCE / "tools"))

from flask import jsonify, request
from werkzeug.serving import make_server
from monitor import config
from monitor.app import create_app
from monitor.udp_receiver import PositionReceiver, VideoReceiverManager


def create_monitor(host="127.0.0.1"):
    receivers = VideoReceiverManager(
        host, config.CAR_VIDEO_LISTEN_PORT, host, config.LOC_VIDEO_LISTEN_PORT
    )
    position = PositionReceiver(host, config.ROBOT_POSITION_LISTEN_PORT)
    # No automatic recording in this launcher. Existing MP4s remain available.
    app = create_app(receivers, position)

    @app.before_request
    def local_viewer():
        if request.method not in {"GET", "HEAD", "OPTIONS"}:
            return jsonify(ok=False, error="本地监控仅供查看，未发送控制指令。"), 403

    return app, receivers, position


def main():
    parser = argparse.ArgumentParser(description="Windows 本地决赛监控")
    parser.add_argument("--lan-input", action="store_true", help="接收局域网内的视频和定位 UDP 数据")
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--port", type=int, default=config.MONITOR_FLASK_PORT)
    args = parser.parse_args()
    app, receivers, position = create_monitor("0.0.0.0" if args.lan_input else "127.0.0.1")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    with make_server("127.0.0.1", args.port, app, threaded=True) as server:
        url = f"http://127.0.0.1:{server.server_port}/"
        print(f"决赛监控  {url}", flush=True)
        print("本地查看模式，已关闭自动录像和控制指令。未接入视频时显示未连接。")
        print("按 Ctrl+C 停止。")
        receivers.start_all()
        position.start()
        try:
            if not args.no_browser:
                webbrowser.open(url)
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            receivers.stop_all()
            position.stop()


if __name__ == "__main__":
    main()
