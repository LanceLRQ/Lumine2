"""Pure-stdlib frame resolution parser shared by CLI and inference."""

MAX_FRAME_WIDTH = 1920
MAX_FRAME_HEIGHT = 1080
DEFAULT_FRAME_SIZE = "1280x720"
HIGH_FRAME_SIZE = (1280, 720)
LOW_FRAME_SIZE = (960, 540)


def parse_frame_size(spec):
    """Parse 'WxH', 'auto' or 'dynamic', clamped to 1920x1080 max."""
    if not spec:
        return HIGH_FRAME_SIZE
    raw = str(spec).strip().lower()
    if raw == "auto":
        return None
    if raw == "dynamic":
        return raw
    if "x" not in raw:
        raise ValueError(f"Invalid frame size {spec!r}; expected WxH (e.g. 1280x720), 'auto' or 'dynamic'")
    w_str, h_str = raw.split("x", 1)
    w, h = int(w_str), int(h_str)
    if w < 160 or h < 90:
        raise ValueError(f"Frame size {w}x{h} is too small (minimum 160x90)")
    return (min(w, MAX_FRAME_WIDTH), min(h, MAX_FRAME_HEIGHT))


class DynamicFrameSizePolicy:
    """Choose the next resolution from a small luminance sample and server timing."""

    def __init__(self):
        self.reset()

    def reset(self):
        self._previous = None

    def choose(self, frame, *, steps_since_thinking=None, force_thinking_steps=None,
               reasoning_emitted=False):
        if frame is None:
            return HIGH_FRAME_SIZE, "cold_start"
        import cv2
        import numpy as np

        thumb = cv2.resize(frame, (20, 12), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(thumb, cv2.COLOR_BGR2GRAY) if thumb.ndim == 3 else thumb
        previous, self._previous = self._previous, gray.astype(np.float32)
        if previous is None:
            return HIGH_FRAME_SIZE, "cold_start"
        if (type(steps_since_thinking) is int and type(force_thinking_steps) is int
                and force_thinking_steps > 0 and steps_since_thinking + 1 >= force_thinking_steps):
            return HIGH_FRAME_SIZE, "forced_thinking_next"
        if reasoning_emitted:
            return HIGH_FRAME_SIZE, "previous_thought"
        difference = np.abs(self._previous - previous).mean() / 255
        if difference < 0.004:
            return HIGH_FRAME_SIZE, "static_ui"
        if difference >= 0.20:
            return HIGH_FRAME_SIZE, "scene_change"
        return LOW_FRAME_SIZE, "cruise_540p"
