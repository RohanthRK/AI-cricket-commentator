from __future__ import annotations

import time
from typing import Optional

import cv2
import numpy as np


class ScoreboardChangeDetector:
    """
    Tier 0 ultra-cheap local gate (<1ms CPU).

    Compares normalized grayscale difference against the last settled frame.
    Waits for `settle_ms` after pixels stop shifting so score animations
    ("4", "SIX", "OUT") finish before triggering a cloud vision read.
    """

    def __init__(
        self,
        diff_threshold: float = 0.015,
        settle_ms: int = 400,
        min_extract_interval_sec: float = 1.5,
        min_std_dev: float = 6.0,
    ) -> None:
        self.diff_threshold = diff_threshold
        self.settle_sec = settle_ms / 1000.0
        self.min_extract_interval_sec = min_extract_interval_sec
        self.min_std_dev = min_std_dev

        self._last_emitted_gray: Optional[np.ndarray] = None
        self._last_seen_gray: Optional[np.ndarray] = None
        self._last_motion_ts: float = 0.0
        self._last_emit_ts: float = 0.0
        self._dirty: bool = False
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_diff_gray: Optional[np.ndarray] = None

    @staticmethod
    def _to_small_gray(frame: np.ndarray) -> np.ndarray:
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        # Downscale to compact fixed width for sub-millisecond diffing and noise tolerance
        h, w = gray.shape[:2]
        if w > 240:
            scale = 240.0 / w
            gray = cv2.resize(gray, (240, max(1, int(h * scale))), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(gray, (3, 3), 0)

    @staticmethod
    def normalized_diff(a: np.ndarray, b: np.ndarray) -> float:
        if a.shape != b.shape:
            return 1.0
        return float(np.mean(cv2.absdiff(a, b))) / 255.0

    def push(
        self,
        frame: np.ndarray,
        now: Optional[float] = None,
        focus_boxes: Optional[list[tuple[int, int, int, int]]] = None,
    ) -> Optional[np.ndarray]:
        """
        Feed a cropped scoreboard frame.

        When `focus_boxes` are provided (learned score/overs/batter boxes), diffing
        is restricted to their bounding union so progress bars / hover icons outside
        the score boxes cannot cause false triggers.
        """
        ts = now if now is not None else time.monotonic()

        diff_target = frame
        if focus_boxes:
            fh, fw = frame.shape[:2]
            x1 = max(0, min(b[0] for b in focus_boxes))
            y1 = max(0, min(b[1] for b in focus_boxes))
            x2 = min(fw, max(b[2] for b in focus_boxes))
            y2 = min(fh, max(b[3] for b in focus_boxes))
            if (x2 - x1) >= 40 and (y2 - y1) >= 16:
                diff_target = frame[y1:y2, x1:x2]

        small_gray = self._to_small_gray(diff_target)

        # Reject blank / solid-color scene transitions or fade-outs
        if float(np.std(small_gray)) < self.min_std_dev:
            self._dirty = False
            self._pending_frame = None
            return None

        # Re-baseline cleanly if focus_boxes shape changed (e.g. learned_boxes first activated)
        if self._last_emitted_gray is None or self._last_emitted_gray.shape != small_gray.shape:
            was_none = self._last_emitted_gray is None
            self._last_emitted_gray = small_gray
            self._last_seen_gray = small_gray
            if was_none:
                self._last_emit_ts = ts
                return frame
            self._dirty = False
            self._pending_frame = None
            self._pending_diff_gray = None
            return None

        motion_vs_prev = (
            self.normalized_diff(small_gray, self._last_seen_gray)
            if self._last_seen_gray is not None and self._last_seen_gray.shape == small_gray.shape
            else 0.0
        )
        diff_vs_emitted = self.normalized_diff(small_gray, self._last_emitted_gray)
        self._last_seen_gray = small_gray

        # Track whether pixels are currently animating
        if motion_vs_prev >= (self.diff_threshold * 0.6):
            self._dirty = True
            self._last_motion_ts = ts
            self._pending_frame = frame
            self._pending_diff_gray = small_gray
            return None

        if diff_vs_emitted >= self.diff_threshold:
            if not self._dirty:
                self._dirty = True
                self._last_motion_ts = ts
            self._pending_frame = frame
            self._pending_diff_gray = small_gray

        if not self._dirty or self._pending_frame is None:
            return None

        settled = (ts - self._last_motion_ts) >= self.settle_sec
        interval_ok = (ts - self._last_emit_ts) >= self.min_extract_interval_sec
        if settled and interval_ok:
            emitted = self._pending_frame
            self._last_emitted_gray = (
                self._pending_diff_gray
                if self._pending_diff_gray is not None
                else small_gray
            )
            self._last_emit_ts = ts
            self._dirty = False
            self._pending_frame = None
            self._pending_diff_gray = None
            return emitted

        return None
