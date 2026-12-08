"""Ctrl+F12 stop hotkey and the stop event shared by every worker."""

import queue
import threading

from lumine2_client.env import platform_modules

JOIN_SECONDS = 1  # how long leaving the controller waits for the watcher thread


class StopController:
    def __init__(self, *, event=None, on_pause=None):
        self.event = event if event is not None else threading.Event()
        self.on_pause = on_pause
        self.closed = threading.Event()
        self.thread = None

    def __enter__(self):
        desktop, _ = platform_modules()
        chord_pressed, close_chord_reader = (desktop.stop_chord_reader() if self.on_pause is None
                                             else desktop.stop_chord_reader(include_pause=True))

        def watch():
            # The thread that polls the reader also closes it, so its keyboard
            # devices and X connection are released even when __exit__ gives
            # up waiting for a poll that hangs.
            pause_was_pressed = False
            try:
                while not self.closed.wait(0.01):
                    chords = chord_pressed()
                    if self.on_pause is None:
                        stop_pressed, pause_pressed = chords, False
                    else:
                        stop_pressed, pause_pressed = chords
                    if stop_pressed or self.event.is_set():
                        self.event.set()
                        return
                    if pause_pressed and not pause_was_pressed:
                        self.on_pause()
                    pause_was_pressed = pause_pressed
            except BaseException:
                # Without the hotkey the run could no longer be stopped from
                # inside the game, so a failing reader stops it.
                self.event.set()
                raise
            finally:
                close_chord_reader()

        self.thread = threading.Thread(target=watch, name="general-game-stop", daemon=True)
        try:
            self.thread.start()
        except BaseException:
            self.thread = None
            close_chord_reader()
            raise
        return self

    def check(self):
        if self.event.is_set():
            raise KeyboardInterrupt

    def wait(self, seconds):
        if self.event.wait(max(0, seconds)):
            raise KeyboardInterrupt

    def call(self, function, *args, **kwargs):
        """Abandon a pending HTTP call on stop; its result cannot execute actions."""
        self.check()
        result = queue.Queue(maxsize=1)

        def request():
            try:
                result.put((True, function(*args, **kwargs)))
            except BaseException as exc:
                result.put((False, exc))

        threading.Thread(target=request, name="general-game-model", daemon=True).start()
        while True:
            self.check()
            try:
                success, value = result.get(timeout=0.02)
            except queue.Empty:
                continue
            self.check()
            if not success:
                raise value
            return value

    def __exit__(self, *_):
        self.closed.set()
        if self.thread:
            self.thread.join(timeout=JOIN_SECONDS)
