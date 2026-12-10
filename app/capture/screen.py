from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import mss
import numpy as np


@dataclass
class MonitorInfo:
    index: int
    left: int
    top: int
    width: int
    height: int


def encode_jpeg(
    frame: np.ndarray,
    max_width: Optional[int] = None,
    quality: int = 75,
) -> bytes:
    """Resize if needed and encode a BGR frame to compact JPEG bytes."""
    img = frame
    if max_width and img.shape[1] > max_width:
        scale = max_width / float(img.shape[1])
        new_h = max(1, int(img.shape[0] * scale))
        img = cv2.resize(img, (max_width, new_h), interpolation=cv2.INTER_AREA)

    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        raise RuntimeError("Failed to encode frame as JPEG")
    return buf.tobytes()


class FrameRingBuffer:
    """
    Lightweight RAM circular buffer holding downscaled recent action frames.

    Allows attaching 2-3 visual keyframes on boundaries or wickets without
    continuous disk I/O or continuous vision API calls.
    """

    def __init__(
        self,
        max_seconds: float = 5.0,
        sample_fps: float = 5.0,
        max_width: int = 640,
        jpeg_quality: int = 70,
    ) -> None:
        self.max_seconds = max(0.0, max_seconds)
        self.min_interval = 1.0 / max(0.1, sample_fps)
        self.max_width = max_width
        self.jpeg_quality = jpeg_quality
        self._max_items = max(1, int(max_seconds * sample_fps) + 2)
        self._buf: deque[tuple[float, bytes]] = deque(maxlen=self._max_items)
        self._last_push_ts: float = 0.0
        self._last_gray_tiny: Optional[np.ndarray] = None
        self._recent_motion: float = 0.0
        self._lock = threading.Lock()

    def is_due(self, ts: Optional[float] = None) -> bool:
        if self.max_seconds <= 0:
            return False
        now = ts if ts is not None else time.monotonic()
        return (now - self._last_push_ts) >= self.min_interval

    def recent_motion(self) -> float:
        """Normalized pixel change (0.0-1.0) between last two pushed action frames."""
        return self._recent_motion

    def push_if_due(self, frame: np.ndarray, ts: Optional[float] = None) -> bool:
        if self.max_seconds <= 0:
            return False
        now = ts if ts is not None else time.monotonic()
        if now - self._last_push_ts < self.min_interval:
            return False

        tiny = cv2.resize(frame, (160, 90), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(tiny, cv2.COLOR_BGR2GRAY)
        if self._last_gray_tiny is not None:
            diff = cv2.absdiff(gray, self._last_gray_tiny)
            self._recent_motion = float(np.mean(diff)) / 255.0
        self._last_gray_tiny = gray

        jpeg_bytes = encode_jpeg(frame, max_width=self.max_width, quality=self.jpeg_quality)
        with self._lock:
            self._buf.append((now, jpeg_bytes))
            self._last_push_ts = now
            self._prune(now)
        return True

    def sample_recent(
        self,
        count: int = 3,
        lookback_sec: float = 5.0,
        now: Optional[float] = None,
        end_offset_sec: float = 0.0,
    ) -> list[bytes]:
        """Return up to `count` evenly spaced JPEG frames from the recent action window."""
        if count <= 0:
            return []
        curr = now if now is not None else time.monotonic()
        with self._lock:
            self._prune(curr)
            candidates = [
                b for ts, b in self._buf if end_offset_sec <= (curr - ts) <= lookback_sec
            ]
            if not candidates and end_offset_sec > 0.0:
                candidates = [b for ts, b in self._buf if (curr - ts) <= lookback_sec]

        if not candidates:
            return []
        if len(candidates) <= count:
            return candidates

        indices = np.linspace(0, len(candidates) - 1, num=count, dtype=int)
        return [candidates[int(i)] for i in indices]

    def _prune(self, now: float) -> None:
        while self._buf and (now - self._buf[0][0]) > self.max_seconds:
            self._buf.popleft()


class ScreenCapture:
    """
    Fast Windows screen capture using MSS.

    MSS returns BGRA frames. We convert them to BGR because
    OpenCV expects BGR.
    """

    def __init__(self, monitor_index: int = 1):
        self.sct = mss.mss()
        monitors = self.sct.monitors

        if monitor_index < 1 or monitor_index >= len(monitors):
            raise ValueError(
                f"Invalid monitor index {monitor_index}. "
                f"Available monitors: 1-{len(monitors) - 1}"
            )

        monitor = monitors[monitor_index]
        self.monitor = monitor
        self.info = MonitorInfo(
            index=monitor_index,
            left=monitor["left"],
            top=monitor["top"],
            width=monitor["width"],
            height=monitor["height"],
        )

    def grab(self) -> np.ndarray:
        """Capture one complete monitor frame as a BGR numpy array."""
        frame = np.asarray(self.sct.grab(self.monitor))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def grab_region(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Capture a specific region relative to the monitor."""
        region = {
            "left": self.monitor["left"] + left,
            "top": self.monitor["top"] + top,
            "width": width,
            "height": height,
        }
        frame = np.asarray(self.sct.grab(region))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def clamp_screen_rect(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
    ) -> tuple[int, int, int, int]:
        """Clamp a virtual-desktop rectangle to valid desktop bounds."""
        vdesk = self.sct.monitors[0]
        v_left = int(vdesk["left"])
        v_top = int(vdesk["top"])
        v_right = v_left + int(vdesk["width"])
        v_bottom = v_top + int(vdesk["height"])

        x1 = max(v_left, int(left))
        y1 = max(v_top, int(top))
        x2 = min(v_right, int(left) + max(1, int(width)))
        y2 = min(v_bottom, int(top) + max(1, int(height)))
        return x1, y1, max(1, x2 - x1), max(1, y2 - y1)

    def grab_screen_rect(
        self,
        left: int,
        top: int,
        width: int,
        height: int,
    ) -> np.ndarray:
        """Capture a rectangle in virtual-desktop coordinates, clamped to valid desktop bounds."""
        x1, y1, w, h = self.clamp_screen_rect(left, top, width, height)
        region = {"left": x1, "top": y1, "width": w, "height": h}
        frame = np.asarray(self.sct.grab(region))
        return cv2.cvtColor(frame, cv2.COLOR_BGRA2BGR)

    def benchmark(self, seconds: float = 5.0) -> None:
        """Measure raw screen-capture performance."""
        frames = 0
        start = time.perf_counter()

        while time.perf_counter() - start < seconds:
            self.grab()
            frames += 1

        elapsed = time.perf_counter() - start
        fps = frames / elapsed if elapsed else 0.0

        print()
        print("Screen Capture Benchmark")
        print("------------------------")
        print(f"Monitor: {self.info.index}")
        print(f"Resolution: {self.info.width}x{self.info.height}")
        print(f"Frames: {frames}")
        print(f"Elapsed: {elapsed:.3f}s")
        print(f"Capture FPS: {fps:.2f}")


def list_monitors() -> list[MonitorInfo]:
    """Return all physical monitors visible to MSS."""
    with mss.mss() as sct:
        result = []
        for index, monitor in enumerate(sct.monitors[1:], start=1):
            result.append(
                MonitorInfo(
                    index=index,
                    left=monitor["left"],
                    top=monitor["top"],
                    width=monitor["width"],
                    height=monitor["height"],
                )
            )
        return result


if __name__ == "__main__":
    print("Detected monitors:\n")
    for monitor in list_monitors():
        print(
            f"Monitor {monitor.index}: "
            f"{monitor.width}x{monitor.height} "
            f"at ({monitor.left}, {monitor.top})"
        )
    print("\nRunning capture benchmark...")
    ScreenCapture(monitor_index=1).benchmark()
