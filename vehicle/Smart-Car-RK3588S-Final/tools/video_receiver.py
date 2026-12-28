"""
UDP 视频流接收端 —— 在用户电脑上运行，接收板卡发送的 JPEG 融合画面，
并通过 HTTP MJPEG 服务器推送给浏览器。

协议（分片版，与 tools/monitor/udp_receiver.py 一致）：
  12 字节头部 + chunk 数据
  头部布局（小端序）：frame_id:u32 + chunk_idx:u16 + total_chunks:u16 + total_size:u32

使用方法：
    python video_receiver.py                        # 默认 UDP 9008，HTTP 8080
    python video_receiver.py --port 9006            # 指定 UDP 端口
    python video_receiver.py --http-port 9090       # 指定 HTTP 端口
    python video_receiver.py --save                 # 同时保存视频到 output.mp4

浏览器访问 http://<本机IP>:<http-port> 查看视频流。
按 Ctrl+C 退出。

依赖：pip install opencv-python numpy
"""

import argparse
import socket
import struct
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer

import cv2
import numpy as np


# ──────────────────────────────────────────────
#  分片协议常量
# ──────────────────────────────────────────────

FRAGMENT_HEADER_SIZE = 12  # frame_id:u32 + chunk_idx:u16 + total_chunks:u16 + total_size:u32
REASSEMBLY_TIMEOUT = 0.1   # 超时清理未完成的帧（秒）
MAX_UDP_PAYLOAD = 65535
CHUNK_DATA_SIZE = MAX_UDP_PAYLOAD - FRAGMENT_HEADER_SIZE  # 65523


# ──────────────────────────────────────────────
#  HTTP MJPEG 服务器
# ──────────────────────────────────────────────

class MjpegState:
    """线程间共享的最新 JPEG 帧。"""
    def __init__(self):
        self.lock = threading.Lock()
        self.jpeg_bytes: bytes = b""
        self.updated = threading.Event()


class MjpegHandler(BaseHTTPRequestHandler):
    """处理 HTTP 请求，返回 MJPEG 流或静态页面。"""

    mjpeg_state: MjpegState = None  # 由 serve_http 启动前注入

    def do_GET(self):
        if self.path == "/stream":
            self._serve_mjpeg()
        else:
            self._serve_page()

    def _serve_page(self):
        """返回一个简单的 HTML 页面，内嵌 MJPEG 流。"""
        html = (
            "<!DOCTYPE html><html><head>"
            "<meta charset='utf-8'>"
            "<title>Smart Car Stream</title>"
            "<style>"
            "body{margin:0;background:#111;display:flex;"
            "justify-content:center;align-items:center;height:100vh}"
            "img{max-width:100%;max-height:100%}"
            "</style></head><body>"
            "<img src='/stream' />"
            "</body></html>"
        ).encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def _serve_mjpeg(self):
        """以 multipart/x-mixed-replace 格式持续推送 JPEG 帧。"""
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Pragma", "no-cache")
        self.end_headers()

        state: MjpegState = self.mjpeg_state
        try:
            while True:
                # 等待有新帧到达（最多 2 秒，防止连接僵死）
                state.updated.wait(timeout=2.0)
                state.updated.clear()

                with state.lock:
                    jpeg = state.jpeg_bytes

                if not jpeg:
                    continue

                # 写入一帧 MJPEG boundary
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(f"Content-Length: {len(jpeg)}\r\n\r\n".encode())
                self.wfile.write(jpeg)
                self.wfile.write(b"\r\n")
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, OSError):
            pass  # 客户端断开，静默退出

    def log_message(self, format, *args):
        """抑制默认的请求日志，避免刷屏。"""
        pass


def serve_http(mjpeg_state: MjpegState, host: str, port: int):
    """在独立线程中启动 HTTP 服务器。"""
    handler = type("Handler", (MjpegHandler,), {"mjpeg_state": mjpeg_state})
    httpd = HTTPServer((host, port), handler)
    httpd.serve_forever()


# ──────────────────────────────────────────────
#  分片重组逻辑
# ──────────────────────────────────────────────

class FragmentReassembler:
    """单个视频流的分片重组器（线程安全）"""

    def __init__(self):
        self._reasm: dict[int, dict] = {}  # frame_id → {chunks, total_chunks, ...}
        self._lock = threading.Lock()

    def feed(self, data: bytes) -> bytes | None:
        """喂入一个 UDP 数据包，返回完整 JPEG 帧或 None（重组未完成）。"""
        if len(data) < FRAGMENT_HEADER_SIZE:
            return None

        frame_id, chunk_idx, total_chunks, total_size = struct.unpack_from(
            "<IHHI", data, 0)
        chunk_data = data[FRAGMENT_HEADER_SIZE:]

        # 校验
        if chunk_idx >= total_chunks:
            return None

        now = time.time()
        with self._lock:
            # 超时清理
            expired = [fid for fid, entry in self._reasm.items()
                       if now - entry["last_update"] > REASSEMBLY_TIMEOUT]
            for fid in expired:
                entry = self._reasm.pop(fid)
                print(f"[video_receiver] 帧 #{fid} 重组超时 (已收到 {entry['received']}/{entry['total_chunks']} 片)")

            entry = self._reasm.get(frame_id)
            if entry is None:
                entry = {
                    "chunks": [None] * total_chunks,
                    "total_chunks": total_chunks,
                    "total_size": total_size,
                    "last_update": now,
                    "received": 0,
                }
                self._reasm[frame_id] = entry
            elif entry["total_chunks"] != total_chunks or entry["total_size"] != total_size:
                # 帧参数变化，重置
                entry["chunks"] = [None] * total_chunks
                entry["total_chunks"] = total_chunks
                entry["total_size"] = total_size
                entry["received"] = 0

            entry["last_update"] = now

            if entry["chunks"][chunk_idx] is None:
                entry["chunks"][chunk_idx] = chunk_data
                entry["received"] += 1

            if entry["received"] >= entry["total_chunks"]:
                # 重组完成
                jpeg = b"".join(entry["chunks"])
                del self._reasm[frame_id]
                if len(jpeg) != total_size:
                    print(f"[video_receiver] 重组后大小不匹配: 预期 {total_size}, 实际 {len(jpeg)}")
                    return None
                return jpeg

        return None


# ──────────────────────────────────────────────
#  主函数
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="UDP 视频流接收端（浏览器查看，支持分片协议）")
    parser.add_argument("--host", default="0.0.0.0", help="监听地址（默认 0.0.0.0）")
    parser.add_argument("--port", type=int, default=9008, help="UDP 监听端口（默认 9008，与 monitor 一致）")
    parser.add_argument("--http-port", type=int, default=8080, help="HTTP 服务端口（默认 8080）")
    parser.add_argument("--save", action="store_true", help="同时保存视频到 output.mp4")
    parser.add_argument("--save-path", default="output.mp4", help="保存文件路径（默认 output.mp4）")
    args = parser.parse_args()

    # ── 启动 HTTP 服务器 ──
    mjpeg_state = MjpegState()
    MjpegHandler.mjpeg_state = mjpeg_state
    http_thread = threading.Thread(
        target=serve_http,
        args=(mjpeg_state, args.host, args.http_port),
        daemon=True,
    )
    http_thread.start()
    print(f"[INFO] HTTP MJPEG 服务器已启动: http://{args.host}:{args.http_port}")
    print(f"[INFO] 浏览器访问 http://<本机IP>:{args.http_port} 查看视频流")

    # ── 创建 UDP socket ──
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((args.host, args.port))
    # 设置接收缓冲区大小（64MB），避免高帧率时丢包
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 64 * 1024 * 1024)
    # 短超时（0.3s），保证能及时响应退出
    sock.settimeout(0.3)

    print(f"[INFO] 正在监听 UDP {args.host}:{args.port}（分片协议），等待视频流...")
    print("[INFO] 按 Ctrl+C 退出")

    # ── 分片重组器 ──
    reassembler = FragmentReassembler()

    # ── 视频保存（可选） ──
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(args.save_path, fourcc, 30, (640, 480))
        print(f"[INFO] 视频将保存到 {args.save_path}")

    frame_count = 0
    fps_timer = time.time()
    fps_display = 0.0
    last_print_time = 0.0

    try:
        while True:
            try:
                data, addr = sock.recvfrom(MAX_UDP_PAYLOAD)
            except socket.timeout:
                continue

            # ── 分片重组，返回完整 JPEG 帧 ──
            jpeg = reassembler.feed(data)
            if jpeg is None:
                continue

            # ── 更新 MJPEG 帧，通知 HTTP 线程 ──
            with mjpeg_state.lock:
                mjpeg_state.jpeg_bytes = jpeg
            mjpeg_state.updated.set()

            frame_count += 1

            # 每 5 秒打印一次 FPS
            now = time.time()
            elapsed = now - fps_timer
            if elapsed >= 1.0:
                fps_display = frame_count / elapsed
                frame_count = 0
                fps_timer = now

            if now - last_print_time >= 5.0:
                print(f"[INFO] FPS: {fps_display:.1f} | 来源: {addr[0]}:{addr[1]}")
                last_print_time = now

            # ── 视频保存（需要解码为 BGR Mat） ──
            if writer is not None:
                nparr = np.frombuffer(jpeg, np.uint8)
                frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if frame is not None:
                    writer.write(frame)

    except KeyboardInterrupt:
        print("\n[INFO] 用户中断")
    finally:
        sock.close()
        if writer is not None:
            writer.release()
        print("[INFO] 已退出")


if __name__ == "__main__":
    main()
