"""Windows desktop backend: capture, window focus and key state."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import os
import time

# Windows Graphics Capture needs no consent step, so it starts after the countdown.
CAPTURE_BEFORE_COUNTDOWN = False
# Cap background WGC copies at ~125 Hz (frame age <= 8 ms) to avoid redundant full-frame work
# on 240-360 Hz displays.
MIN_CAPTURE_INTERVAL = 0.008

_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79
_CLIP_SETTLE_SECONDS = 0.0015
_user32_pointer_api = None


def _pointer_user32():
    """Return user32 with explicit prototypes for x64-safe pointer confinement."""
    global _user32_pointer_api
    if _user32_pointer_api is None:
        user32 = ctypes.WinDLL("user32", use_last_error=True)
        for name, restype, argtypes in (
            ("IsWindow", wintypes.BOOL, [wintypes.HWND]),
            ("IsIconic", wintypes.BOOL, [wintypes.HWND]),
            ("GetClientRect", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.RECT)]),
            ("ClientToScreen", wintypes.BOOL, [wintypes.HWND, ctypes.POINTER(wintypes.POINT)]),
            ("GetCursorPos", wintypes.BOOL, [ctypes.POINTER(wintypes.POINT)]),
            ("SetCursorPos", wintypes.BOOL, [ctypes.c_int, ctypes.c_int]),
            ("GetClipCursor", wintypes.BOOL, [ctypes.POINTER(wintypes.RECT)]),
            ("ClipCursor", wintypes.BOOL, [ctypes.POINTER(wintypes.RECT)]),
            ("GetSystemMetrics", ctypes.c_int, [ctypes.c_int]),
        ):
            fn = getattr(user32, name)
            fn.restype = restype
            fn.argtypes = argtypes
        _user32_pointer_api = user32
    return _user32_pointer_api


def _client_safe_rect(user32, hwnd):
    """Return exclusive (left, top, right, bottom) screen bounds inside the game's client area."""
    if os.environ.get("POINTER_CONFINE") == "0" or not hwnd:
        return None
    if not user32.IsWindow(hwnd) or user32.IsIconic(hwnd):
        return None
    client = wintypes.RECT()
    if not user32.GetClientRect(hwnd, ctypes.byref(client)):
        return None
    width = client.right - client.left
    height = client.bottom - client.top
    if width <= 0 or height <= 0:
        return None
    origin = wintypes.POINT(0, 0)
    if not user32.ClientToScreen(hwnd, ctypes.byref(origin)):
        return None
    margin = min(8, max(1, min(width, height) // 4))
    left = origin.x + margin
    top = origin.y + margin
    right = origin.x + width - margin
    bottom = origin.y + height - margin
    if left >= right or top >= bottom:
        return origin.x, origin.y, origin.x + width, origin.y + height
    return left, top, right, bottom


def _clamp_cursor_to_bounds(user32, bounds, *, center=False):
    left, top, right_excl, bottom_excl = bounds
    right, bottom = right_excl - 1, bottom_excl - 1
    if center:
        return bool(user32.SetCursorPos((left + right) // 2, (top + bottom) // 2))
    pos = wintypes.POINT()
    if not user32.GetCursorPos(ctypes.byref(pos)):
        return False
    if left <= pos.x <= right and top <= pos.y <= bottom:
        return False
    return bool(user32.SetCursorPos(min(max(pos.x, left), right), min(max(pos.y, top), bottom)))


def _is_full_virtual_screen(user32, rect):
    vx = user32.GetSystemMetrics(_SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(_SM_YVIRTUALSCREEN)
    vw = user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN)
    vh = user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN)
    if vw <= 0 or vh <= 0:
        return False
    return (rect.left <= vx and rect.top <= vy
            and rect.right >= vx + vw and rect.bottom >= vy + vh)


def _rect_equals(rect, bounds):
    return (rect.left, rect.top, rect.right, rect.bottom) == bounds


def confine_pointer(hwnd, *, center=False):
    """Keep the Windows cursor inside the game window's client area.

    Uses client coordinates (excluding title bar and borders) so windowed games
    on larger or multi-monitor setups do not lose focus from injected clicks
    outside the window. Set POINTER_CONFINE=0 to disable.
    """
    if os.environ.get("POINTER_CONFINE") == "0" or not hwnd:
        return False
    user32 = _pointer_user32()
    bounds = _client_safe_rect(user32, hwnd)
    if bounds is None:
        return False
    return _clamp_cursor_to_bounds(user32, bounds, center=center)


def center_pointer(hwnd):
    """Place the cursor at the center of the game's client area before the first action."""
    return confine_pointer(hwnd, center=True)


@contextmanager
def pointer_confinement(hwnd):
    """Temporarily apply Win32 ClipCursor to the game's client area during injected movement.

    Restores any existing clip immediately afterwards (or releases ClipCursor(NULL)
    when unclipped) so the physical user can still move the mouse freely out of
    the window at any time. Leaves tighter or game-updated clips untouched.
    """
    if os.environ.get("POINTER_CONFINE") == "0" or not hwnd:
        yield
        return
    user32 = _pointer_user32()
    bounds = _client_safe_rect(user32, hwnd)
    if bounds is None:
        yield
        return
    _clamp_cursor_to_bounds(user32, bounds, center=False)
    left, top, right_excl, bottom_excl = bounds
    before = wintypes.POINT()
    have_before = bool(user32.GetCursorPos(ctypes.byref(before)))
    old_clip = wintypes.RECT()
    have_old = bool(user32.GetClipCursor(ctypes.byref(old_clip)))
    if (have_old and old_clip.left >= left and old_clip.top >= top
            and old_clip.right <= right_excl and old_clip.bottom <= bottom_excl):
        # The game itself already clipped the cursor inside our safe client bounds.
        yield
        return
    release_to_null = (not have_old) or _is_full_virtual_screen(user32, old_clip)
    safe_rect = wintypes.RECT(left, top, right_excl, bottom_excl)
    clipped = bool(user32.ClipCursor(ctypes.byref(safe_rect)))
    try:
        yield
    finally:
        if clipped:
            # Allow the Raw Input Thread a brief settle window when WH_MOUSE_LL
            # delays SendInput delivery, without adding latency when GetCursorPos
            # has already moved.
            if have_before and _CLIP_SETTLE_SECONDS > 0:
                after = wintypes.POINT()
                if (user32.GetCursorPos(ctypes.byref(after))
                        and after.x == before.x and after.y == before.y):
                    time.sleep(_CLIP_SETTLE_SECONDS)
            _clamp_cursor_to_bounds(user32, bounds, center=False)
            current_clip = wintypes.RECT()
            have_current = bool(user32.GetClipCursor(ctypes.byref(current_clip)))
            if not have_current or _rect_equals(current_clip, bounds):
                if release_to_null:
                    user32.ClipCursor(None)
                else:
                    user32.ClipCursor(ctypes.byref(old_clip))


def open_input():
    """SendInput needs no device."""


def close_input():
    pass


def close_display():
    """Win32 window calls hold no connection."""


def start_capture(monitor_index, *, store_frame, capture_failed, capture_closed,
                  stop_event=None, min_capture_interval=MIN_CAPTURE_INTERVAL):
    from windows_capture import WindowsCapture, Frame, InternalCaptureControl
    try:
        capture = WindowsCapture(cursor_capture=True, draw_border=False, monitor_index=monitor_index)
    except Exception:
        capture = WindowsCapture(cursor_capture=True, monitor_index=monitor_index)

    last_capture_monotonic = None

    @capture.event
    def on_frame_arrived(frame: Frame, capture_control: InternalCaptureControl):
        nonlocal last_capture_monotonic
        try:
            now = time.monotonic()
            if (min_capture_interval > 0.0
                    and last_capture_monotonic is not None
                    and (now - last_capture_monotonic) < min_capture_interval):
                return
            last_capture_monotonic = now
            # Keep raw BGRA with a single contiguous memcpy instead of full-resolution
            # BGRA->BGR conversion + double copy; alpha is stripped after 720p downscale.
            store_frame(frame.frame_buffer)
        except Exception as exc:
            capture_failed(exc)

    @capture.event
    def on_closed():
        capture_closed()

    return capture.start_free_threaded()


def foreground_window():
    import win32gui
    return win32gui.GetForegroundWindow()


def foreground_game_window():
    """Adopt the foreground window as the game; return (window, pid)."""
    import win32gui
    import win32process
    hwnd = win32gui.GetForegroundWindow()
    _, pid = win32process.GetWindowThreadProcessId(hwnd)
    return hwnd, pid


def window_exists(hwnd):
    import win32gui
    return bool(win32gui.IsWindow(hwnd))


def window_title(hwnd):
    import win32gui
    return win32gui.GetWindowText(hwnd)


def activate_window(hwnd):
    """Request foreground activation; return the error if Windows denied it."""
    import pywintypes
    import win32gui
    if win32gui.IsIconic(hwnd):
        import win32con
        win32gui.ShowWindow(hwnd, win32con.SW_RESTORE)
    try:
        win32gui.SetForegroundWindow(hwnd)
    except pywintypes.error as exc:
        # Windows may deny foreground activation even for a valid HWND.
        return exc
    return None


def find_game_windows(process_name):
    """Return (pid, window) for the visible windows of processes with this name."""
    import psutil
    import win32gui
    import win32process

    processes = {}
    for process in psutil.process_iter(['name']):
        try:
            if (process.info['name'] or '').casefold() == process_name.casefold():
                processes[process.pid] = process
        except (psutil.NoSuchProcess, psutil.AccessDenied):
            continue
    windows = []

    def collect(hwnd, _):
        if win32gui.IsWindowVisible(hwnd):
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            if pid in processes:
                windows.append((pid, hwnd))
        return True

    win32gui.EnumWindows(collect, None)
    return windows


def capslock_on():
    return bool(ctypes.windll.user32.GetKeyState(0x14) & 1)


def stop_chord_reader():
    """Return (pressed, close) for Ctrl+F12."""
    get_key_state = ctypes.windll.user32.GetAsyncKeyState

    def pressed():
        return bool(get_key_state(0x11) & 0x8000 and get_key_state(0x7B) & 0x8000)

    return pressed, lambda: None
