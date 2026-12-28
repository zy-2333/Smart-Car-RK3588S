"""启动 monitor：UDP 视频接收 + Flask 前端界面"""

from monitor.app import run_monitor

if __name__ == "__main__":
    run_monitor()
