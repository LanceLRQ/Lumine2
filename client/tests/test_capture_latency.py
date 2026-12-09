"""CPU-only tests for frame publication and observation copies."""

from concurrent.futures import Future
import importlib.util
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from lumine2_client import env as env_package


class CopyTrackedFrame(np.ndarray):
    def __array_finalize__(self, source):
        self.copied_shapes = getattr(source, "copied_shapes", [])

    def copy(self, *args, **kwargs):
        self.copied_shapes.append(self.shape)
        return super().copy(*args, **kwargs)


class CaptureLatencyTests(unittest.TestCase):
    def setUp(self):
        desktop = Mock(CAPTURE_BEFORE_COUNTDOWN=False)
        path = Path(env_package.__file__).with_name("game_env.py")
        spec = importlib.util.spec_from_file_location("capture_test_game_env", path)
        self.game_env = importlib.util.module_from_spec(spec)
        with patch.object(env_package, "platform_modules", return_value=(desktop, None)):
            spec.loader.exec_module(self.game_env)
        self.env = self.game_env.GeneralGameEnv()
        self.addCleanup(self.env.close)
        self.store_frame = desktop.start_capture.call_args.kwargs["store_frame"]

    def test_new_frame_notifies_the_waiting_reader(self):
        self.store_frame(np.zeros((4, 6, 3), dtype=np.uint8))
        waiting = threading.Event()
        wakeups = []
        observation = Future()

        def read():
            try:
                observation.set_result(self.env._read_observation(check_age=False, after_frame_id=1))
            except BaseException as exc:
                observation.set_exception(exc)

        reader = threading.Thread(target=read, daemon=True)
        real_wait = threading.Condition.wait

        def track_wait(condition, timeout=None):
            if threading.current_thread() is not reader:
                return real_wait(condition, timeout)
            waiting.set()
            # Give the publisher time to run even on a busy test machine.
            notified = real_wait(condition, 2)
            wakeups.append(notified)
            return notified

        with patch.object(threading.Condition, "wait", track_wait):
            reader.start()
            try:
                self.assertTrue(waiting.wait(5))
                self.store_frame(np.full((4, 6, 3), 9, dtype=np.uint8))
                frame, metadata = observation.result(timeout=5)
            finally:
                self.env.stop_event.set()
                reader.join(5)

        self.assertEqual(wakeups, [True])
        self.assertEqual(metadata["observation_frame_id"], 2)
        np.testing.assert_array_equal(frame, 9)

    def test_windowed_observation_copies_only_the_window_after_capture(self):
        frame = np.zeros((120, 160, 3), dtype=np.uint8).view(CopyTrackedFrame)
        frame[20:90, 30:110] = 9
        self.env.game_hwnd = 1
        crop_lock_states = []

        def client_to_screen(hwnd, point):
            crop_lock_states.append(self.env.frame_lock.locked())
            return (30, 20)

        win32gui = SimpleNamespace(IsWindow=lambda hwnd: True, IsIconic=lambda hwnd: False,
                                   GetClientRect=lambda hwnd: (0, 0, 80, 70),
                                   ClientToScreen=client_to_screen)
        win32api = SimpleNamespace(MonitorFromWindow=lambda hwnd, flags: 1,
                                   GetMonitorInfo=lambda monitor: {"Monitor": (0, 0, 160, 120)})
        self.store_frame(frame)
        frame.fill(0)
        with patch.object(self.game_env, "sys", SimpleNamespace(platform="win32")), \
             patch.dict(sys.modules, win32gui=win32gui, win32api=win32api):
            cropped = self.env._get_obs()
            self.assertEqual(cropped.shape, (70, 80, 3))
            np.testing.assert_array_equal(cropped, 9)
            self.assertEqual(frame.copied_shapes, [(120, 160, 3), (70, 80, 3)])
            self.assertEqual(crop_lock_states, [False])
            cropped.fill(0)
            np.testing.assert_array_equal(self.env._get_obs(), 9)

    def test_uncropped_observation_returns_immutable_snapshot_without_extra_copy(self):
        self.env.crop_to_window = False
        frame = np.full((4, 6, 3), 9, dtype=np.uint8).view(CopyTrackedFrame)
        self.store_frame(frame)
        frame.fill(0)
        observation = self.env._get_obs()
        self.assertIs(observation, self.env.frame_buffer)
        self.assertEqual(frame.copied_shapes, [(4, 6, 3)])
        np.testing.assert_array_equal(observation, 9)
