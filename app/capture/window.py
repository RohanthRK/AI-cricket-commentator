from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
from dataclasses import dataclass
from typing import Optional

_user32 = ctypes.windll.user32
_dwmapi = ctypes.windll.dwmapi
_kernel32 = ctypes.windll.kernel32

_DWMWA_EXTENDED_FRAME_BOUNDS = 9
_DWMWA_CLOAKED = 14
_GW_HWNDPREV = 3
_SW_RESTORE = 9
_SW_SHOW = 5
_HWND_TOPMOST = wt.HWND(-1)
_HWND_NOTOPMOST = wt.HWND(-2)
_SWP_NOMOVE = 0x0002
_SWP_NOSIZE = 0x0001
_SWP_SHOWWINDOW = 0x0040
_WS_EX_TOOLWINDOW = 0x00000080
_WS_EX_TRANSPARENT = 0x00000020
_GWL_EXSTYLE = -20


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    left: int
    top: int
    width: int
    height: int
    minimized: bool = False


def get_window_rect(hwnd: int) -> Optional[tuple[int, int, int, int]]:
    """Return (left, top, width, height) in virtual-desktop coordinates."""
    rect = wt.RECT()
    # Prefer DWM extended frame bounds to exclude Windows invisible drop-shadow borders
    hr = _dwmapi.DwmGetWindowAttribute(
        wt.HWND(hwnd),
        wt.DWORD(_DWMWA_EXTENDED_FRAME_BOUNDS),
        ctypes.byref(rect),
        ctypes.sizeof(rect),
    )
    if hr != 0:
        if not _user32.GetWindowRect(wt.HWND(hwnd), ctypes.byref(rect)):
            return None
    w = rect.right - rect.left
    h = rect.bottom - rect.top
    if w <= 0 or h <= 0:
        return None
    return (int(rect.left), int(rect.top), int(w), int(h))


def is_window_cloaked(hwnd: int) -> bool:
    cloaked = wt.DWORD(0)
    hr = _dwmapi.DwmGetWindowAttribute(
        wt.HWND(hwnd),
        wt.DWORD(_DWMWA_CLOAKED),
        ctypes.byref(cloaked),
        ctypes.sizeof(cloaked),
    )
    return hr == 0 and cloaked.value != 0


def is_window_focused(hwnd: int) -> bool:
    """Return True if `hwnd` is currently the active foreground window."""
    return int(_user32.GetForegroundWindow() or 0) == int(hwnd)


def get_window_title(hwnd: int) -> str:
    length = _user32.GetWindowTextLengthW(wt.HWND(hwnd))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 1)
    _user32.GetWindowTextW(wt.HWND(hwnd), buf, length + 1)
    return buf.value.strip()


def list_windows(include_minimized: bool = True) -> list[WindowInfo]:
    """Enumerate visible top-level application windows."""
    results: list[WindowInfo] = []
    enum_proc_t = ctypes.WINFUNCTYPE(wt.BOOL, wt.HWND, wt.LPARAM)

    def _callback(hwnd: int, _lparam: int) -> bool:
        if not _user32.IsWindowVisible(wt.HWND(hwnd)):
            return True
        if is_window_cloaked(hwnd):
            return True
        ex_style = _user32.GetWindowLongW(wt.HWND(hwnd), _GWL_EXSTYLE)
        if ex_style & _WS_EX_TOOLWINDOW:
            return True

        title = get_window_title(hwnd)
        if not title:
            return True

        minimized = bool(_user32.IsIconic(wt.HWND(hwnd)))
        if minimized and not include_minimized:
            return True

        rect = get_window_rect(hwnd)
        if rect is None:
            left, top, width, height = (0, 0, 0, 0)
        else:
            left, top, width, height = rect

        if not minimized and (width < 120 or height < 80):
            return True

        results.append(
            WindowInfo(
                hwnd=int(hwnd),
                title=title,
                left=left,
                top=top,
                width=width,
                height=height,
                minimized=minimized,
            )
        )
        return True

    _user32.EnumWindows(enum_proc_t(_callback), 0)
    return results


def find_window_by_title(query: str) -> Optional[WindowInfo]:
    """Match an open window by exact title first, then case-insensitive substring."""
    q = query.strip().lower()
    if not q:
        return None
    windows = list_windows(include_minimized=True)
    for w in windows:
        if w.title.lower() == q:
            return w
    for w in windows:
        if q in w.title.lower():
            return w
    return None


def bring_window_to_front(hwnd: int) -> bool:
    """
    Reliably raise and focus `hwnd` on Windows 10/11 despite foreground-lock rules.

    Returns True if `hwnd` is the foreground window afterwards.
    """
    target = wt.HWND(hwnd)
    if _user32.IsIconic(target):
        _user32.ShowWindow(target, _SW_RESTORE)
    else:
        _user32.ShowWindow(target, _SW_SHOW)

    fg = _user32.GetForegroundWindow()
    fg_tid = _user32.GetWindowThreadProcessId(fg, None) if fg else 0
    cur_tid = _kernel32.GetCurrentThreadId()

    attached = False
    if fg_tid and fg_tid != cur_tid:
        attached = bool(_user32.AttachThreadInput(fg_tid, cur_tid, True))

    try:
        _user32.BringWindowToTop(target)
        _user32.SetForegroundWindow(target)
        if int(_user32.GetForegroundWindow() or 0) != hwnd:
            # Topmost pulse forces Z-order above other non-topmost windows (e.g. IDE)
            flags = _SWP_NOMOVE | _SWP_NOSIZE | _SWP_SHOWWINDOW
            _user32.SetWindowPos(target, _HWND_TOPMOST, 0, 0, 0, 0, flags)
            _user32.SetWindowPos(target, _HWND_NOTOPMOST, 0, 0, 0, 0, flags)
            _user32.SetForegroundWindow(target)
    finally:
        if attached:
            _user32.AttachThreadInput(fg_tid, cur_tid, False)

    return int(_user32.GetForegroundWindow() or 0) == hwnd


def rect_overlap_ratio(
    target_rect: tuple[int, int, int, int],
    other_rect: tuple[int, int, int, int],
) -> float:
    """Fraction of target_rect (l, t, w, h) covered by other_rect (l, t, w, h)."""
    tl, tt, tw, th = target_rect
    ol, ot, ow, oh = other_rect
    if tw <= 0 or th <= 0 or ow <= 0 or oh <= 0:
        return 0.0
    ix1 = max(tl, ol)
    iy1 = max(tt, ot)
    ix2 = min(tl + tw, ol + ow)
    iy2 = min(tt + th, ot + oh)
    if ix2 <= ix1 or iy2 <= iy1:
        return 0.0
    inter_area = (ix2 - ix1) * (iy2 - iy1)
    return inter_area / float(tw * th)


def check_window_capture_status(
    hwnd: int,
    roi_screen_rect: tuple[int, int, int, int],
    require_foreground: bool = False,
    pause_when_covered: bool = True,
) -> tuple[bool, str]:
    """
    Determine whether `hwnd` is visible and unoccluded enough to read `roi_screen_rect`.

    Returns:
        (can_capture, pause_reason)
    """
    if not _user32.IsWindow(wt.HWND(hwnd)) or not _user32.IsWindowVisible(wt.HWND(hwnd)):
        return False, "target window closed or hidden"
    if _user32.IsIconic(wt.HWND(hwnd)):
        return False, "target window is minimized"
    if is_window_cloaked(hwnd):
        return False, "target window is on another desktop or cloaked"

    fg_hwnd = int(_user32.GetForegroundWindow() or 0)
    if require_foreground and fg_hwnd != hwnd:
        fg_title = get_window_title(fg_hwnd) if fg_hwnd else "another window"
        return False, f"target window not focused (active: '{fg_title[:40]}')"

    if not pause_when_covered:
        return True, ""

    # Walk windows above target_hwnd in Z-order; pause if any covers >35% of the ROI
    curr = _user32.GetWindow(wt.HWND(hwnd), _GW_HWNDPREV)
    while curr:
        curr_id = int(curr)
        if _user32.IsWindowVisible(curr) and not _user32.IsIconic(curr) and not is_window_cloaked(curr_id):
            ex_style = _user32.GetWindowLongW(curr, _GWL_EXSTYLE)
            if not (ex_style & _WS_EX_TRANSPARENT) and not (ex_style & _WS_EX_TOOLWINDOW):
                title = get_window_title(curr_id)
                if title:
                    other_rect = get_window_rect(curr_id)
                    if other_rect and rect_overlap_ratio(roi_screen_rect, other_rect) > 0.35:
                        return False, f"covered by '{title[:45]}'"
        curr = _user32.GetWindow(curr, _GW_HWNDPREV)

    return True, ""
