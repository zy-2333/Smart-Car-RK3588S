"""视频流自动保存器 —— 有帧时自动开始录制，无帧超时自动停止"""

import os
import time
import threading

import cv2
import numpy as np


class VideoSaver:
    """收到帧时自动开始保存，超过 no_stream_timeout 秒无帧自动停止"""

    def __init__(self, save_dir: str, no_stream_timeout: float, name: str = "save",
                 target_fps: float = 30.0):
        self._save_dir = save_dir
        self._timeout = no_stream_timeout
        self._name = name
        self._target_fps = target_fps
        self._frame_interval = 1.0 / target_fps
        self._writer: cv2.VideoWriter | None = None
        self._current_file: str | None = None
        self._last_frame_time = 0.0
        self._next_write_time = 0.0
        self._last_written: np.ndarray | None = None
        self._saving = False
        self._enabled = True
        self._lock = threading.Lock()
        self._running = True
        os.makedirs(save_dir, exist_ok=True)
        self._monitor_thread = threading.Thread(target=self._monitor, daemon=True)
        self._monitor_thread.start()

    @property
    def is_saving(self) -> bool:
        with self._lock:
            return self._saving

    @property
    def current_file(self) -> str | None:
        with self._lock:
            return self._current_file

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    @enabled.setter
    def enabled(self, val: bool):
        with self._lock:
            if not val and self._saving:
                self._finish_locked()
            self._enabled = val

    def feed(self, jpeg_bytes: bytes):
        """每收到一帧时调用，自适应帧率：帧多时丢弃，帧少时补帧"""
        if not self._enabled:
            return
        nparr = np.frombuffer(jpeg_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if frame is None:
            return

        now = time.time()
        with self._lock:
            self._last_frame_time = now

            if not self._saving:
                # 首次录制：创建 VideoWriter，写入首帧
                # 编码 H.264 (avc1) + MP4 容器，浏览器可直接原生播放
                timestamp = time.strftime("%Y%m%d_%H%M%S")
                filename = f"{self._name}_{timestamp}.mp4"
                filepath = os.path.join(self._save_dir, filename)
                h, w = frame.shape[:2]
                self._writer = cv2.VideoWriter(
                    filepath, cv2.VideoWriter_fourcc(*'avc1'),
                    self._target_fps, (w, h))
                if not self._writer.isOpened():
                    print(f"[VideoSaver:{self._name}] 无法创建文件: {filepath}")
                    return
                self._current_file = filepath
                self._saving = True
                self._writer.write(frame)
                self._last_written = frame
                self._next_write_time = now + self._frame_interval
                print(f"[VideoSaver:{self._name}] 开始录制: {filepath}")
                return

            # 帧到达太早 → 丢弃
            if now < self._next_write_time:
                return

            # 帧到达滞后 → 用上一帧填充空缺槽位
            while self._next_write_time + self._frame_interval <= now:
                self._writer.write(self._last_written)
                self._next_write_time += self._frame_interval

            # 写入当前帧
            self._writer.write(frame)
            self._last_written = frame
            self._next_write_time += self._frame_interval

    def _monitor(self):
        while self._running:
            time.sleep(0.5)
            with self._lock:
                if self._saving and self._last_frame_time > 0:
                    if time.time() - self._last_frame_time > self._timeout:
                        self._finish_locked()

    def _finish_locked(self):
        if self._writer is not None:
            self._writer.release()
            self._writer = None
        if self._current_file:
            print(f"[VideoSaver:{self._name}] 停止录制: {self._current_file}")
            self._current_file = None
        self._saving = False

    def stop(self):
        self._running = False
        with self._lock:
            self._finish_locked()
