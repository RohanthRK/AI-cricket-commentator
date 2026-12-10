from __future__ import annotations

import argparse
import json
import time
from typing import Optional

import cv2

from app.capture.screen import ScreenCapture
from app.capture.window import (
    WindowInfo,
    bring_window_to_front,
    check_window_capture_status,
    find_window_by_title,
    get_window_rect,
    list_windows,
)
from app.utils.config import load_settings, save_capture_calibration


WINDOW_NAME = "Cricket Region Selector"


class RegionSelector:
    def __init__(self, frame, title: str = "scoreboard"):
        self.original = frame.copy()
        self.display = frame.copy()
        self.title = title

        self.start_x = None
        self.start_y = None
        self.end_x = None
        self.end_y = None
        self.dragging = False
        self.completed = False

    def mouse_callback(self, event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.start_x = x
            self.start_y = y
            self.end_x = x
            self.end_y = y
            self.dragging = True
            self.completed = False

        elif event == cv2.EVENT_MOUSEMOVE and self.dragging:
            self.end_x = x
            self.end_y = y
            self.display = self.original.copy()
            cv2.rectangle(
                self.display,
                (self.start_x, self.start_y),
                (self.end_x, self.end_y),
                (0, 255, 0),
                2,
            )

        elif event == cv2.EVENT_LBUTTONUP:
            self.end_x = x
            self.end_y = y
            self.dragging = False
            self.completed = True
            self.display = self.original.copy()
            cv2.rectangle(
                self.display,
                (self.start_x, self.start_y),
                (self.end_x, self.end_y),
                (0, 255, 0),
                2,
            )

    def select(self) -> dict[str, int] | None:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
        h, w = self.original.shape[:2]
        cv2.resizeWindow(WINDOW_NAME, min(w, 1600), min(h, 900))
        cv2.setMouseCallback(WINDOW_NAME, self.mouse_callback)

        print()
        print(f"Region Selector ({self.title})")
        print("-" * 44)
        if "action" in self.title.lower():
            print("Drag a WIDE rectangle covering the pitch, batters, bowler & outfield.")
            print("This lets AI read swing, shots, catches, stumps, overthrows & replays.")
            print("Press ENTER after selecting, or ESC to skip (uses full window).")
        else:
            print("Drag a rectangle around the scoreboard info area.")
            print("IMPORTANT: Make sure SCORE, WICKETS, AND OVERS are inside the box!")
            print("Press ENTER after selecting, or ESC to cancel.")
        print()

        while True:
            cv2.imshow(WINDOW_NAME, self.display)
            key = cv2.waitKey(10) & 0xFF
            if key == 13 and self.completed:
                break
            if key == 27:
                cv2.destroyAllWindows()
                return None

        cv2.destroyAllWindows()

        x1 = max(0, min(self.start_x, self.end_x))
        y1 = max(0, min(self.start_y, self.end_y))
        x2 = min(w, max(self.start_x, self.end_x))
        y2 = min(h, max(self.start_y, self.end_y))

        width = x2 - x1
        height = y2 - y1
        if width <= 0 or height <= 0:
            return None

        return {
            "left": int(x1),
            "top": int(y1),
            "width": int(width),
            "height": int(height),
        }


def prompt_select_window() -> Optional[WindowInfo]:
    """Interactively list open windows and let the user pick one to lock onto."""
    windows = [
        w for w in list_windows(include_minimized=True)
        if WINDOW_NAME not in w.title
    ]
    print("\nAvailable Windows:")
    print("-" * 44)
    print("  [0] Entire Monitor (no window lock)")
    for idx, win in enumerate(windows, start=1):
        status = " (minimized)" if win.minimized else f" ({win.width}x{win.height})"
        print(f"  [{idx}] {win.title[:70]}{status}")

    while True:
        raw = input("\nSelect window number to watch (Enter for [0]): ").strip()
        if raw == "" or raw == "0":
            return None
        if raw.isdigit():
            choice = int(raw)
            if 1 <= choice <= len(windows):
                return windows[choice - 1]
        print(f"Please enter a number between 0 and {len(windows)}.")


def run_interactive_calibration(
    target: str = "both",
    monitor_index: int = 1,
    window_query: Optional[str] = None,
    no_window_prompt: bool = False,
) -> Optional[dict[str, int]]:
    capture = ScreenCapture(monitor_index=monitor_index)

    chosen_win: Optional[WindowInfo] = None
    if window_query:
        chosen_win = find_window_by_title(window_query)
        if chosen_win is None:
            print(f"No open window matched '{window_query}'. Falling back to picker.")
            chosen_win = prompt_select_window()
    elif not no_window_prompt:
        chosen_win = prompt_select_window()

    target_title: Optional[str] = None
    offset_x = 0
    offset_y = 0
    if chosen_win is not None:
        focused = bring_window_to_front(chosen_win.hwnd)
        time.sleep(0.45)
        rect = get_window_rect(chosen_win.hwnd)
        if rect is None:
            print("Could not read chosen window bounds; falling back to full monitor.")
            frame = capture.grab()
        else:
            wl, wt, ww, wh = rect
            visible_ok, reason = check_window_capture_status(
                chosen_win.hwnd,
                (wl, wt, ww, wh),
                require_foreground=False,
                pause_when_covered=True,
            )
            if not focused and not visible_ok:
                print(f"\nWindows blocked auto-focus ({reason}).")
                print("Please click/bring the target window to the front now...")
                for sec in (3, 2, 1):
                    print(f"  Capturing in {sec}...", flush=True)
                    time.sleep(1.0)
                rect = get_window_rect(chosen_win.hwnd) or rect
                wl, wt, ww, wh = rect

            cap_l, cap_t, cap_w, cap_h = capture.clamp_screen_rect(wl, wt, ww, wh)
            offset_x = cap_l - wl
            offset_y = cap_t - wt
            frame = capture.grab_screen_rect(cap_l, cap_t, cap_w, cap_h)
            target_title = chosen_win.title
            print(f"\nLocked onto window: {target_title} ({cap_w}x{cap_h})")
    else:
        frame = capture.grab()

    targets = ["scoreboard", "action"] if target == "both" else [target]
    primary_region: Optional[dict[str, int]] = None

    for tgt in targets:
        selector = RegionSelector(frame, title=f"{tgt} region")
        region = selector.select()
        if region is None:
            if tgt == "scoreboard":
                print("Scoreboard selection cancelled.")
                return None
            print("Skipped action_region (live mode will use the full window for pitch/field action).")
            continue

        region["left"] += offset_x
        region["top"] += offset_y

        if tgt == "scoreboard":
            saved_path = save_capture_calibration(
                scoreboard_region=region,
                target_window_title=None,
            )
            primary_region = region
        else:
            saved_path = save_capture_calibration(
                action_region=region,
            )
            if primary_region is None:
                primary_region = region

        print(f"\nSaved {tgt}_region to {saved_path}:")
        print(json.dumps(region, indent=4))

    return primary_region


def main() -> None:
    parser = argparse.ArgumentParser(description="Calibrate target window, scoreboard & wide action region.")
    parser.add_argument(
        "--target",
        choices=["both", "scoreboard", "action"],
        default="both",
        help="Which region(s) in config/settings.yaml to save.",
    )
    parser.add_argument(
        "--monitor",
        type=int,
        default=None,
        help="Monitor index override (defaults to settings.yaml).",
    )
    parser.add_argument(
        "--window",
        type=str,
        default=None,
        help="Window title substring to lock onto (skips prompt).",
    )
    parser.add_argument(
        "--full-screen",
        action="store_true",
        help="Skip window selection and calibrate on the full monitor.",
    )
    args = parser.parse_args()

    settings = load_settings()
    run_interactive_calibration(
        target=args.target,
        monitor_index=args.monitor or settings.capture.monitor_index,
        window_query=args.window,
        no_window_prompt=args.full_screen,
    )


if __name__ == "__main__":
    main()
