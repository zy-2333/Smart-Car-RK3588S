"""UDP 视频流接收 —— 两路监听（小车视频 + 定位视频）

协议（分片版）：12 字节头部 + chunk 数据
  frame_id:u32 + chunk_idx:u16 + total_chunks:u16 + total_size:u32
"""

import socket
import struct
import threading
import time

from typing import Callable

from monitor.config import FRAGMENT_HEADER_SIZE, REASSEMBLY_TIMEOUT, MAX_UDP_PAYLOAD, CHUNK_DATA_SIZE


class VideoReceiver:
    """单个 UDP 视频流接收器（支持分片重组）"""

    def __init__(self, listen_host: str, listen_port: int, name: str = "video",
                 on_frame: Callable[[bytes], None] | None = None):
        self._addr = (listen_host, listen_port)
        self._name = name
        self._frame: bytes | None = None
        self._lock = threading.Lock()
        self._last_update = 0.0
        self._running = False
        self._thread: threading.Thread | None = None
        self._reasm: dict[int, dict] = {}
        self._on_frame = on_frame

    @property
    def frame(self) -> bytes | None:
        with self._lock:
            return self._frame

    @property
    def last_update(self) -> float:
        with self._lock:
            return self._last_update

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _cleanup_timeout(self, now: float):
        expired = [fid for fid, entry in self._reasm.items()
                   if now - entry["last_update"] > REASSEMBLY_TIMEOUT]
        for fid in expired:
            entry = self._reasm.pop(fid)
            print(f"[{self._name}] 帧 #{fid} 重组超时 (已收到 {entry['received']}/{entry['total_chunks']} 片)")

    def _deliver(self, entry: dict):
        chunks = entry["chunks"]
        total_size = entry["total_size"]
        jpeg = b"".join(chunks)
        if len(jpeg) != total_size:
            print(f"[{self._name}] 重组后大小不匹配: 预期 {total_size}, 实际 {len(jpeg)}")
            return
        with self._lock:
            self._frame = jpeg
            self._last_update = time.time()
        if self._on_frame:
            self._on_frame(jpeg)

    def _listen(self):
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 65536 * 4)
        try:
            sock.bind(self._addr)
        except OSError as e:
            print(f"[{self._name}] 绑定 {self._addr} 失败: {e}")
            return
        sock.settimeout(1.0)
        print(f"[{self._name}] 监听 UDP {self._addr[0]}:{self._addr[1]} (分片协议)")

        while self._running:
            try:
                data, _addr = sock.recvfrom(MAX_UDP_PAYLOAD)
            except socket.timeout:
                self._cleanup_timeout(time.time())
                continue
            except OSError:
                break

            if len(data) < FRAGMENT_HEADER_SIZE:
                print(f"[{self._name}] 数据包过短: {len(data)} 字节")
                continue

            frame_id, chunk_idx, total_chunks, total_size = struct.unpack_from(
                "<IHHI", data, 0)
            chunk_data = data[FRAGMENT_HEADER_SIZE:]

            # 校验
            if chunk_idx >= total_chunks:
                print(f"[{self._name}] 帧 #{frame_id} chunk_idx={chunk_idx} 超出 total_chunks={total_chunks}")
                continue

            now = time.time()
            self._cleanup_timeout(now)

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
                print(f"[{self._name}] 帧 #{frame_id} 参数变化，重置重组")
                entry["chunks"] = [None] * total_chunks
                entry["total_chunks"] = total_chunks
                entry["total_size"] = total_size
                entry["received"] = 0

            entry["last_update"] = now

            if entry["chunks"][chunk_idx] is None:
                entry["chunks"][chunk_idx] = chunk_data
                entry["received"] += 1

            if entry["received"] >= entry["total_chunks"]:
                self._deliver(entry)
                del self._reasm[frame_id]

        sock.close()
        print(f"[{self._name}] 已停止监听")


class PositionReceiver:
    """UDP 接收机器人位置数据 (JSON 文本，非分片)"""

    def __init__(self, listen_host: str, listen_port: int, name: str = "Position"):
        self._addr = (listen_host, listen_port)
        self._name = name
        self._pos: tuple[float, float] | None = None  # (x, z)
        self._angle: float = 0.0
        self._last_update = 0.0
        self._running = False
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()

    @property
    def pos(self) -> tuple[float, float] | None:
        with self._lock:
            return self._pos

    @property
    def angle(self) -> float:
        with self._lock:
            return self._angle

    @property
    def last_update(self) -> float:
        with self._lock:
            return self._last_update

    def start(self):
        self._running = True
        self._thread = threading.Thread(target=self._listen, daemon=True)
        self._thread.start()

    def stop(self):
        self._running = False

    def _listen(self):
        import json
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            sock.bind(self._addr)
        except OSError as e:
            print(f"[{self._name}] 绑定 {self._addr} 失败: {e}")
            return
        sock.settimeout(1.0)
        print(f"[{self._name}] 监听 UDP {self._addr[0]}:{self._addr[1]}")

        while self._running:
            try:
                data, _ = sock.recvfrom(65535)
            except socket.timeout:
                continue
            except OSError:
                break

            try:
                obj = json.loads(data.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                continue

            if obj.get("type") != "robot_position":
                continue

            pos_arr = obj.get("pos")
            euler_arr = obj.get("euler")
            if not pos_arr or not euler_arr:
                continue

            x = float(pos_arr[0])
            z = float(pos_arr[2])
            angle = float(euler_arr[1])
            now = time.time()

            with self._lock:
                self._pos = (x, z)
                self._angle = angle
                self._last_update = now

        sock.close()
        print(f"[{self._name}] 已停止监听")


class VideoReceiverManager:
    """管理两路视频接收"""

    def __init__(self, car_host: str, car_port: int, loc_host: str, loc_port: int,
                 on_frame_car: Callable[[bytes], None] | None = None,
                 on_frame_loc: Callable[[bytes], None] | None = None):
        self.car = VideoReceiver(car_host, car_port, "CarVideo", on_frame=on_frame_car)
        self.loc = VideoReceiver(loc_host, loc_port, "LocVideo", on_frame=on_frame_loc)

    def start_all(self):
        self.car.start()
        self.loc.start()

    def stop_all(self):
        self.car.stop()
        self.loc.stop()
