"""Thread-safe controls and telemetry for a single evaluation session."""

import logging
import threading

from lumine2_client.env.action_batch import ActionInterrupted


class SessionController:
    def __init__(self):
        self.stop_event = threading.Event()
        self._lock = threading.RLock()
        self._paused = False
        self._generation = 0
        self._system_instruction = None
        self._nudge = None
        self._release_inputs = None
        self._state = {"status": "starting", "keys": (), "mouse": (0, 0, 0)}
        self._subscribers = set()
        self._changed = threading.Event()
        self._notifier = None

    def snapshot(self):
        with self._lock:
            return dict(self._state)

    def publish(self, **state):
        with self._lock:
            if self._paused and state.get("status") in {"running", "thinking", "mouse_takeover"}:
                state["status"] = "paused"
            if any(self._state.get(key) != value for key, value in state.items()):
                self._state.update(state)
                self._changed.set()

    def subscribe(self, callback):
        """Call subscribers off the inference and input threads, coalescing updates."""
        with self._lock:
            self._subscribers.add(callback)
            if self._notifier is None:
                self._notifier = threading.Thread(target=self._notify, daemon=True,
                                                  name="general-game-status")
                self._notifier.start()
            self._changed.set()

        def unsubscribe():
            with self._lock:
                self._subscribers.discard(callback)
                self._changed.set()

        return unsubscribe

    def _notify(self):
        while True:
            self._changed.wait()
            with self._lock:
                self._changed.clear()
                if not self._subscribers:
                    self._notifier = None
                    return
                callbacks = tuple(self._subscribers)
                state = dict(self._state)
            for callback in callbacks:
                try:
                    callback(dict(state))
                except Exception:
                    logging.getLogger(__name__).exception("Session status subscriber failed")

    def bind_input_release(self, release_inputs):
        with self._lock:
            self._release_inputs = release_inputs

    def _set_paused(self, paused):
        with self._lock:
            paused = not self._paused if paused is None else paused
            if self.stop_event.is_set() or paused == self._paused:
                return
            self._paused = paused
            if paused:
                self._generation += 1
            release = self._release_inputs if paused else None
            self.publish(status="paused" if paused else "running", keys=(), mouse=(0, 0, 0))
        if release is not None:
            release()

    def pause(self):
        self._set_paused(True)

    def resume(self):
        self._set_paused(False)

    def toggle_pause(self):
        self._set_paused(None)

    def stop(self):
        with self._lock:
            if self.stop_event.is_set():
                return
            self.stop_event.set()
            release = self._release_inputs
            self.publish(status="stopping", keys=(), mouse=(0, 0, 0))
        if release is not None:
            release()

    def update_instruction(self, new_instruction, mode="reset_context"):
        if not isinstance(new_instruction, str) or not new_instruction.strip():
            raise ValueError("Instruction must not be empty")
        if mode not in {"reset_context", "nudge"}:
            raise ValueError("Instruction mode must be reset_context or nudge")
        with self._lock:
            new_instruction = new_instruction.strip()
            release = None
            if mode == "reset_context":
                self._system_instruction = new_instruction
                self._nudge = None
                self._generation += 1
                release = self._release_inputs
                self.publish(keys=(), mouse=(0, 0, 0))
            else:
                self._nudge = new_instruction
            self.publish(instruction=new_instruction)
        if release is not None:
            release()

    def request_settings(self):
        with self._lock:
            if not self._paused and not self.stop_event.is_set():
                return self._generation, self._system_instruction
        return None

    def accepts(self, generation):
        with self._lock:
            return not self.stop_event.is_set() and not self._paused and self._generation == generation

    def admit_request(self, generation):
        with self._lock:
            if not self.accepts(generation):
                raise ActionInterrupted("Session changed before the request could be sent")
            nudge, self._nudge = self._nudge, None
            return nudge

    def record_slice(self, generation, action):
        self.record_progress(generation, keys=tuple(action[1]), mouse=tuple(action[0]))

    def record_progress(self, generation, **state):
        with self._lock:
            if self.accepts(generation):
                self.publish(**state)
