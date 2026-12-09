"""Unit tests for Windows client-area pointer confinement and scoped ClipCursor."""

from contextlib import contextmanager
import ctypes
from ctypes import wintypes
import importlib
import os
import sys
import threading
import unittest
from unittest.mock import patch

from lumine2_client.env import windows_desktop


class FakeUser32:
    """In-memory simulation of Win32 cursor, client rect, and ClipCursor APIs."""

    def __init__(self, *, client_origin=(760, 180), client_size=(1920, 1080),
                 virtual_screen=(0, 0, 3440, 1440), cursor=(1720, 720),
                 initial_clip=None, is_window=True, is_iconic=False):
        self.client_origin = client_origin
        self.client_size = client_size
        self.virtual_screen = virtual_screen
        self.cursor = list(cursor)
        vx, vy, vw, vh = virtual_screen
        self.clip = initial_clip if initial_clip is not None else (vx, vy, vx + vw, vy + vh)
        self.is_window = is_window
        self.is_iconic = is_iconic
        self.set_cursor_calls = []
        self.clip_calls = []

    def IsWindow(self, hwnd):
        return int(bool(hwnd and self.is_window))

    def IsIconic(self, hwnd):
        return int(bool(self.is_iconic))

    def GetClientRect(self, hwnd, rect_ptr):
        rect = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
        rect.left = 0
        rect.top = 0
        rect.right = self.client_size[0]
        rect.bottom = self.client_size[1]
        return 1

    def ClientToScreen(self, hwnd, pt_ptr):
        pt = ctypes.cast(pt_ptr, ctypes.POINTER(wintypes.POINT)).contents
        pt.x += self.client_origin[0]
        pt.y += self.client_origin[1]
        return 1

    def GetCursorPos(self, pt_ptr):
        pt = ctypes.cast(pt_ptr, ctypes.POINTER(wintypes.POINT)).contents
        pt.x, pt.y = self.cursor
        return 1

    def SetCursorPos(self, x, y):
        self.set_cursor_calls.append((x, y))
        self.cursor = [x, y]
        return 1

    def GetClipCursor(self, rect_ptr):
        rect = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
        rect.left, rect.top, rect.right, rect.bottom = self.clip
        return 1

    def ClipCursor(self, rect_ptr):
        if rect_ptr is None:
            vx, vy, vw, vh = self.virtual_screen
            self.clip = (vx, vy, vx + vw, vy + vh)
            self.clip_calls.append(None)
        else:
            rect = ctypes.cast(rect_ptr, ctypes.POINTER(wintypes.RECT)).contents
            self.clip = (rect.left, rect.top, rect.right, rect.bottom)
            self.clip_calls.append(self.clip)
        return 1

    def GetSystemMetrics(self, index):
        mapping = {
            windows_desktop._SM_XVIRTUALSCREEN: self.virtual_screen[0],
            windows_desktop._SM_YVIRTUALSCREEN: self.virtual_screen[1],
            windows_desktop._SM_CXVIRTUALSCREEN: self.virtual_screen[2],
            windows_desktop._SM_CYVIRTUALSCREEN: self.virtual_screen[3],
        }
        return mapping.get(index, 0)

    def simulate_relative_move(self, dx, dy):
        """Simulate Windows SendInput relative movement constrained by active ClipCursor."""
        nx = self.cursor[0] + dx
        ny = self.cursor[1] + dy
        left, top, right, bottom = self.clip
        self.cursor = [min(max(nx, left), right - 1), min(max(ny, top), bottom - 1)]


class WindowsPointerConfineTests(unittest.TestCase):
    def test_confine_inside_client_area_is_noop(self):
        fake = FakeUser32(cursor=(1720, 720))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake), \
             patch.dict(os.environ, {}, clear=False):
            os.environ.pop("POINTER_CONFINE", None)
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertEqual(fake.set_cursor_calls, [])

    def test_confine_clamps_out_of_window_and_titlebar_positions(self):
        # 1920x1080 client at (760, 180) on 3440x1440 monitor -> safe [768..2671] x [188..1251]
        cases = [
            ((3100, 500), (2671, 500)),  # overshot right edge onto desktop
            ((1200, 160), (1200, 188)),  # above client area (on window title bar)
            ((100, 1400), (768, 1251)),  # outside bottom-left
        ]
        for start, expected in cases:
            with self.subTest(start=start):
                fake = FakeUser32(cursor=start)
                with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
                    self.assertTrue(windows_desktop.confine_pointer(1234))
                    self.assertEqual(tuple(fake.cursor), expected)

    def test_confine_ignores_iconic_or_invalid_windows(self):
        for kwargs in ({"is_window": False}, {"is_iconic": True}, {"client_size": (0, 0)}):
            with self.subTest(kwargs=kwargs):
                fake = FakeUser32(cursor=(3100, 500), **kwargs)
                with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
                    self.assertFalse(windows_desktop.confine_pointer(1234))
                    self.assertEqual(fake.set_cursor_calls, [])

    def test_confine_handles_tiny_client_area_without_empty_rect(self):
        fake = FakeUser32(client_origin=(100, 100), client_size=(2, 2), cursor=(500, 500))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            self.assertTrue(windows_desktop.confine_pointer(1234))
            self.assertEqual(tuple(fake.cursor), (101, 101))

    def test_center_pointer_places_cursor_in_client_center(self):
        fake = FakeUser32(cursor=(10, 10))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            self.assertTrue(windows_desktop.center_pointer(1234))
            self.assertEqual(tuple(fake.cursor), (1719, 719))

    def test_pointer_confinement_clips_large_relative_move_and_releases(self):
        fake = FakeUser32(cursor=(2600, 720))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake), \
             patch.object(windows_desktop, "_CLIP_SETTLE_SECONDS", 0.0):
            with windows_desktop.pointer_confinement(1234):
                self.assertEqual(fake.clip, (768, 188, 2672, 1252))
                fake.simulate_relative_move(800, -900)
                self.assertEqual(tuple(fake.cursor), (2671, 188))
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252), None])
            self.assertEqual(fake.clip, (0, 0, 3440, 1440))

    def test_pointer_confinement_respects_tighter_game_clip(self):
        game_clip = (1700, 700, 1740, 740)
        fake = FakeUser32(cursor=(1720, 720), initial_clip=game_clip)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake):
            with windows_desktop.pointer_confinement(1234):
                fake.simulate_relative_move(100, -100)
            self.assertEqual(fake.clip_calls, [])
            self.assertEqual(fake.clip, game_clip)

    def test_pointer_confinement_preserves_clip_installed_by_game_during_move(self):
        fake = FakeUser32(cursor=(1720, 720))
        game_lock_clip = (1719, 719, 1720, 720)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake), \
             patch.object(windows_desktop, "_CLIP_SETTLE_SECONDS", 0.0):
            with windows_desktop.pointer_confinement(1234):
                fake.simulate_relative_move(50, 0)
                # Game engages its own pointer lock during the move.
                fake.clip = game_lock_clip
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252)])
            self.assertEqual(fake.clip, game_lock_clip)

    def test_pointer_confinement_restores_custom_wider_clip_even_on_exception(self):
        wider_clip = (500, 100, 3000, 1300)
        fake = FakeUser32(cursor=(1720, 720), initial_clip=wider_clip)
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake), \
             patch.object(windows_desktop, "_CLIP_SETTLE_SECONDS", 0.0):
            with self.assertRaises(RuntimeError):
                with windows_desktop.pointer_confinement(1234):
                    self.assertEqual(fake.clip, (768, 188, 2672, 1252))
                    raise RuntimeError("injected failure")
            self.assertEqual(fake.clip_calls, [(768, 188, 2672, 1252), wider_clip])
            self.assertEqual(fake.clip, wider_clip)

    def test_pointer_confine_env_zero_disables_all_confinement(self):
        fake = FakeUser32(cursor=(3200, 1300))
        with patch.object(windows_desktop, "_pointer_user32", return_value=fake), \
             patch.dict(os.environ, {"POINTER_CONFINE": "0"}):
            self.assertFalse(windows_desktop.confine_pointer(1234))
            self.assertFalse(windows_desktop.center_pointer(1234))
            with windows_desktop.pointer_confinement(1234):
                fake.simulate_relative_move(100, 0)
            self.assertEqual(fake.set_cursor_calls, [])
            self.assertEqual(fake.clip_calls, [])

    def _run_with_stub_env(self, callback, *, focus_sequence=None):
        events = []
        seq = list(focus_sequence) if focus_sequence is not None else []

        class StubDesktop:
            CAPTURE_BEFORE_COUNTDOWN = False

            def window_exists(self, hwnd):
                return True

            def foreground_window(self):
                return seq.pop(0) if seq else 99

            def confine_pointer(self, hwnd):
                events.append(("confine", hwnd))

            @contextmanager
            def pointer_confinement(self, hwnd):
                events.append(("clip_enter", hwnd))
                try:
                    yield
                finally:
                    events.append(("clip_exit", hwnd))

        class StubInputs:
            def set_mouse_button(self, button, pressed):
                events.append(("mouse_btn", button, pressed))
                return True

            def set_key(self, key, pressed):
                events.append(("key", key, pressed))
                return True

            def move_mouse(self, dx, dy):
                events.append(("move", dx, dy))
                return True

            def scroll(self, clicks):
                events.append(("scroll", clicks))
                return True

        stub_desktop = StubDesktop()
        stub_inputs = StubInputs()
        saved = sys.modules.pop("lumine2_client.env.game_env", None)
        try:
            with patch("lumine2_client.env.platform_modules", return_value=(stub_desktop, stub_inputs)):
                game_env = importlib.import_module("lumine2_client.env.game_env")
            env = game_env.GeneralGameEnv.__new__(game_env.GeneralGameEnv)
            env.running = True
            env.stop_event = threading.Event()
            env._executing_realtime = True
            env._focus_wait_seconds = 0.0
            env.action_duration = 0.0
            env.active_keys = set()
            env.game_hwnd = 99
            env._wait = lambda seconds: None

            with patch.object(game_env, "desktop", stub_desktop), \
                 patch.object(game_env, "inputs", stub_inputs):
                result = callback(env)
        finally:
            if saved is not None:
                sys.modules["lumine2_client.env.game_env"] = saved
            else:
                sys.modules.pop("lumine2_client.env.game_env", None)
        return result, events

    def test_game_env_execute_one_step_sequence(self):
        _, events = self._run_with_stub_env(
            lambda env: env._execute_one_step(((300, -120, 2), ["LMB"]))
        )
        self.assertEqual(
            events,
            [
                ("confine", 99),
                ("mouse_btn", "left", True),
                ("clip_enter", 99),
                ("move", 300, -120),
                ("clip_exit", 99),
                ("confine", 99),
                ("scroll", 2),
            ],
        )

    def test_game_env_confines_before_restoring_held_mouse_button_after_focus_loss(self):
        def trigger_focus_restore(env):
            env.active_keys = {"LMB"}
            return env._assert_game_focus()

        restored, events = self._run_with_stub_env(
            trigger_focus_restore,
            focus_sequence=[12, 99, 99],
        )
        self.assertTrue(restored)
        self.assertEqual(
            events,
            [
                ("mouse_btn", "left", False),
                ("confine", 99),
                ("mouse_btn", "left", True),
            ],
        )


if __name__ == "__main__":
    unittest.main()
