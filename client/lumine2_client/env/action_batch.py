"""Deliver an inference worker's slices to the action worker in order."""

from concurrent.futures import Future
import queue
import threading


class ActionInterrupted(Exception):
    """A batch or request was superseded by operator control."""


class StreamingActionBatch:
    def __init__(self):
        self.first_slice_ready = threading.Event()
        self.completed = threading.Event()
        self.ready = Future()  # The action handoff can wait on the first slice.
        self._slices = queue.SimpleQueue()
        self._published = 0
        self._succeeded = False

    def publish(self, slices, *, reasoning_emitted=False):
        for action in slices:
            self._slices.put(action)
        self._published += len(slices)
        if slices and not self.first_slice_ready.is_set():
            self.first_slice_ready.set()
            self.ready.set_result(("", slices[:1], {"reasoning_emitted": reasoning_emitted}))

    def finish(self, action, record):
        self._succeeded = bool(action) and "error" not in record
        if self._succeeded:
            self.publish(action[self._published:], reasoning_emitted=record["reasoning_emitted"])
        if not self.ready.done():
            self.ready.set_result(("", [], record))
        self.completed.set()
        self._slices.put(None)

    def iter_slices(self, game, check_action):
        while True:
            game._check_stop()
            if check_action is not None:
                check_action()
            if self.completed.is_set() and not self._succeeded:
                raise ActionInterrupted("Stream ended before the action was validated")
            try:
                action = self._slices.get_nowait()
            except queue.Empty:
                # A delayed slice must not prolong a held key or mouse button.
                game._execute_no_op_action()
                try:
                    action = self._slices.get(timeout=0.02)
                except queue.Empty:
                    continue
            if self.completed.is_set() and not self._succeeded:
                raise ActionInterrupted("Stream ended before the action was validated")
            if action is None:
                return
            yield action
