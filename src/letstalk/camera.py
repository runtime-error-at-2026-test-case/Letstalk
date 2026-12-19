"""Webcam access that is fast on Windows.

Measured on the project laptop (19 Dec 2026): the DirectShow backend gave only
7.5 fps in every format, while Media Foundation (MSMF) gave 30 fps. So MSMF is
tried first. Frames are read on a background thread, so the camera keeps
capturing while MediaPipe works on the previous frame.
"""

from __future__ import annotations

import threading
import time

import numpy as np


def backends() -> list[tuple[str, int]]:
    import cv2

    order = ["CAP_MSMF", "CAP_DSHOW", "CAP_ANY"]
    return [(n.replace("CAP_", ""), getattr(cv2, n)) for n in order if hasattr(cv2, n)]


def open_camera(index: int = 0, width: int = 640, height: int = 480, fps: int = 30,
                backend: str | None = None):
    """Open a camera with the first backend that returns frames.

    Returns ``(cap, backend_name, first_frame)``; raises ``OSError`` if nothing works.
    """
    import cv2

    tried = []
    for name, b in backends():
        if backend and name != backend.upper():
            continue
        cap = cv2.VideoCapture(index, b)
        if cap.isOpened():
            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            cap.set(cv2.CAP_PROP_FPS, fps)
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            ok, frame = cap.read()
            if ok and frame is not None:
                return cap, name, frame
        cap.release()
        tried.append(name)
    raise OSError(f"camera {index} gave no frames (tried {', '.join(tried) or 'nothing'}). "
                  "Is another app using it, or is it blocked in Settings > Privacy > Camera?")


class ThreadedCamera:
    """Keeps only the newest frame, captured on a background thread.

    ``read()`` waits for a frame newer than the last one returned and gives
    ``(frame, timestamp_seconds)``, so slow processing skips stale frames
    instead of falling behind.
    """

    def __init__(self, index: int = 0, width: int = 640, height: int = 480, backend: str | None = None):
        self.cap, self.backend, first = open_camera(index, width, height, backend=backend)
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = first
        self._ts = time.perf_counter()
        self._seq = 0
        self._last_seq = 0
        self._running = True
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        while self._running:
            ok, frame = self.cap.read()
            now = time.perf_counter()
            with self._cond:
                if not ok:
                    self._running = False
                else:
                    self._frame, self._ts = frame, now
                    self._seq += 1
                self._cond.notify_all()

    def read(self, timeout: float = 2.0) -> tuple[np.ndarray | None, float]:
        with self._cond:
            self._cond.wait_for(lambda: self._seq > self._last_seq or not self._running, timeout)
            if self._seq == self._last_seq:
                return None, 0.0
            self._last_seq = self._seq
            return self._frame, self._ts

    @property
    def shape(self) -> tuple[int, ...]:
        frame, _ = self.peek()
        return frame.shape if frame is not None else (0, 0, 3)

    def peek(self) -> tuple[np.ndarray | None, float]:
        with self._cond:
            return self._frame, self._ts

    def release(self) -> None:
        self._running = False
        self._thread.join(timeout=2)
        self.cap.release()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.release()
