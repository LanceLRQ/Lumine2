"""Small click-through Win32 overlay, painted on its own window thread."""

import ctypes as C
from ctypes import wintypes as W
import sys
import threading

from .controller import STATUS_LABELS


def start_hud(controller, finished):
    if sys.platform != "win32":
        return None

    def run():
        try:
            _window_loop(controller, finished)
        except OSError as exc:
            controller.changed(f"HUD 未能启动 · {exc}")

    thread = threading.Thread(target=run, name="game-hud", daemon=True)
    thread.start()
    return thread


def _window_loop(controller, finished):
    user = C.WinDLL("user32", use_last_error=True)
    gdi = C.WinDLL("gdi32", use_last_error=True)
    kernel = C.WinDLL("kernel32", use_last_error=True)
    wndproc = C.WINFUNCTYPE(C.c_ssize_t, W.HWND, W.UINT, W.WPARAM, W.LPARAM)

    class WindowClass(C.Structure):
        _fields_ = [("style", W.UINT), ("procedure", wndproc), ("class_extra", C.c_int),
                    ("window_extra", C.c_int), ("instance", W.HINSTANCE), ("icon", W.HICON),
                    ("cursor", W.HANDLE), ("background", W.HBRUSH), ("menu", W.LPCWSTR),
                    ("name", W.LPCWSTR)]

    class MonitorInfo(C.Structure):
        _fields_ = [("size", W.DWORD), ("monitor", W.RECT), ("work", W.RECT), ("flags", W.DWORD)]

    class Paint(C.Structure):
        _fields_ = [("dc", W.HDC), ("erase", W.BOOL), ("rect", W.RECT), ("restore", W.BOOL),
                    ("update", W.BOOL), ("reserved", W.BYTE * 32)]

    # Declare handle-bearing prototypes explicitly; ctypes defaults would truncate x64 pointers.
    for dll, name, result, args in (
        (kernel, "GetModuleHandleW", W.HINSTANCE, [W.LPCWSTR]),
        (user, "RegisterClassW", W.ATOM, [C.POINTER(WindowClass)]),
        (user, "UnregisterClassW", W.BOOL, [W.LPCWSTR, W.HINSTANCE]),
        (user, "CreateWindowExW", W.HWND, [W.DWORD, W.LPCWSTR, W.LPCWSTR, W.DWORD,
         C.c_int, C.c_int, C.c_int, C.c_int, W.HWND, W.HMENU, W.HINSTANCE, C.c_void_p]),
        (user, "SetLayeredWindowAttributes", W.BOOL, [W.HWND, W.COLORREF, W.BYTE, W.DWORD]),
        (user, "SetWindowDisplayAffinity", W.BOOL, [W.HWND, W.DWORD]),
        (user, "DefWindowProcW", C.c_ssize_t, [W.HWND, W.UINT, W.WPARAM, W.LPARAM]),
        (user, "BeginPaint", W.HDC, [W.HWND, C.POINTER(Paint)]),
        (user, "EndPaint", W.BOOL, [W.HWND, C.POINTER(Paint)]),
        (user, "FillRect", C.c_int, [W.HDC, C.POINTER(W.RECT), W.HBRUSH]),
        (user, "DrawTextW", C.c_int, [W.HDC, W.LPCWSTR, C.c_int, C.POINTER(W.RECT), W.UINT]),
        (user, "MonitorFromWindow", W.HMONITOR, [W.HWND, W.DWORD]),
        (user, "GetMonitorInfoW", W.BOOL, [W.HMONITOR, C.POINTER(MonitorInfo)]),
        (user, "SetWindowPos", W.BOOL, [W.HWND, W.HWND, C.c_int, C.c_int, C.c_int, C.c_int, W.UINT]),
        (user, "ShowWindow", W.BOOL, [W.HWND, C.c_int]),
        (user, "InvalidateRect", W.BOOL, [W.HWND, C.POINTER(W.RECT), W.BOOL]),
        (user, "DestroyWindow", W.BOOL, [W.HWND]),
        (user, "PeekMessageW", W.BOOL, [C.POINTER(W.MSG), W.HWND, W.UINT, W.UINT, W.UINT]),
        (user, "DispatchMessageW", C.c_ssize_t, [C.POINTER(W.MSG)]),
        (gdi, "CreateSolidBrush", W.HBRUSH, [W.COLORREF]),
        (gdi, "GetStockObject", W.HGDIOBJ, [C.c_int]),
        (gdi, "SelectObject", W.HGDIOBJ, [W.HDC, W.HGDIOBJ]),
        (gdi, "SetTextColor", W.COLORREF, [W.HDC, W.COLORREF]),
        (gdi, "SetBkMode", C.c_int, [W.HDC, C.c_int]),
        (gdi, "DeleteObject", W.BOOL, [W.HGDIOBJ]),
    ):
        function = getattr(dll, name)
        function.restype, function.argtypes = result, args

    brush = gdi.CreateSolidBrush(0x191712)
    font = gdi.GetStockObject(17)  # DEFAULT_GUI_FONT
    lines = ()
    width, height = 440, 68

    @wndproc
    def paint(hwnd, msg, wparam, lparam):
        if msg != 0x000F:  # WM_PAINT
            return user.DefWindowProcW(hwnd, msg, wparam, lparam)
        surface = Paint()
        dc = user.BeginPaint(hwnd, C.byref(surface))
        user.FillRect(dc, C.byref(surface.rect), brush)
        old_font = gdi.SelectObject(dc, font)
        gdi.SetBkMode(dc, 1)
        for index, line in enumerate(lines):
            rect = W.RECT(8, 3 + index * 21, width - 8, 24 + index * 21)
            gdi.SetTextColor(dc, 0xB7EB9F if index == 0 else 0xF1F1E9)
            user.DrawTextW(dc, line, -1, C.byref(rect), 0x8824)  # SINGLELINE|VCENTER|END_ELLIPSIS|NOPREFIX
        gdi.SelectObject(dc, old_font)
        user.EndPaint(hwnd, C.byref(surface))
        return 0

    instance = kernel.GetModuleHandleW(None)
    cls = WindowClass(procedure=paint, instance=instance, name="Lumine2GameHud")
    hwnd = None
    try:
        if not user.RegisterClassW(C.byref(cls)):
            raise C.WinError(C.get_last_error())
        # TOPMOST | LAYERED | TRANSPARENT | NOACTIVATE | TOOLWINDOW
        hwnd = user.CreateWindowExW(0x080800A8, cls.name, "Lumine2 HUD", 0x80000000,
                                    0, 0, width, height, None, None, instance, None)
        if not hwnd or not user.SetLayeredWindowAttributes(hwnd, 0, 220, 2):
            raise C.WinError(C.get_last_error())
        user.SetWindowDisplayAffinity(hwnd, 0x11)  # Exclude the HUD from game capture where supported.
        message, shown = W.MSG(), False
        geometry = None
        while not finished.is_set():
            while user.PeekMessageW(C.byref(message), None, 0, 0, 1):
                user.DispatchMessageW(C.byref(message))
            state = controller.snapshot()
            if state["active"] and state["settings"]["hud_enabled"]:
                monitor = user.MonitorFromWindow(state.get("game_window") or None, 1)
                info = MonitorInfo(size=C.sizeof(MonitorInfo))
                if user.GetMonitorInfoW(monitor, C.byref(info)):
                    position = (info.monitor.left + 12, info.monitor.top + 12)
                    if not shown or position != geometry:
                        user.SetWindowPos(hwnd, W.HWND(-1), *position, width, height, 0x0050)  # SHOWWINDOW|NOACTIVATE
                        geometry, shown = position, True
                size = state.get("sent_frame_size") or "—"
                if isinstance(size, (tuple, list)):
                    size = "×".join(map(str, size))
                rtt, ttfa = state.get("inference_latency_ms"), state.get("first_slice_latency_ms")
                keys = "+".join(state.get("keys") or []) or "—"
                mouse = "/".join(map(str, state.get("mouse") or [0, 0, 0]))
                updated = (f"{STATUS_LABELS.get(state['status'], state['status'])}   "
                           f"RTT {round(rtt) if rtt is not None else '—'} ms   "
                           f"TTFA {round(ttfa) if ttfa is not None else '—'} ms   {size}",
                           f"按键 {keys}   鼠标 {mouse}   Ctrl+F9 暂停/继续   Ctrl+F12 停止",
                           "Thought  " + " ".join((state.get("thought") or "—").split()))
                if lines != updated:
                    lines = updated
                    user.InvalidateRect(hwnd, None, False)
            elif shown:
                user.ShowWindow(hwnd, 0)
                shown = False
            finished.wait(.12)
    finally:
        if hwnd:
            user.DestroyWindow(hwnd)
        user.UnregisterClassW(cls.name, instance)
        gdi.DeleteObject(brush)
