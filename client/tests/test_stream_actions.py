import io
import json
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import requests

from lumine2_client.model.action_protocol import parse_output
from lumine2_client.model.client import ModelClient


START = "<|action_start|>"
SEP = "<|action_sep|>"
END = "<|action_end|>"
FIRST = f"{START}8 -3 0{SEP}W{SEP}"
REST = f"LB{END}"


class IncrementalActionTests(unittest.TestCase):
    def test_split_markers_and_missing_slices_match_buffered_parser(self):
        from lumine2_client.model.action_protocol import IncrementalActionParser

        parser = IncrementalActionParser()
        self.assertEqual([], parser.feed(FIRST[:-2]))
        actions = parser.feed(FIRST[-2:])
        self.assertEqual([((2, -1, 0), ["w"])], actions)
        for character in REST:
            actions.extend(parser.feed(character))
        self.assertEqual(("", actions), parser.finish())
        self.assertEqual(parse_output(FIRST + REST)[1], actions)

    def test_wheel_and_thought_wait_for_end_and_preserve_full_validation(self):
        from lumine2_client.model.action_protocol import IncrementalActionParser

        for prefix in (f"{START}8 -3 -3{SEP}W{SEP}", "<|thought_start|>Look<|thought_end|>" + FIRST):
            with self.subTest(prefix=prefix):
                parser = IncrementalActionParser()
                self.assertEqual([], parser.feed(prefix))
                self.assertEqual(parse_output(prefix + REST)[1], parser.feed(REST))
                self.assertEqual(parse_output(prefix + REST), parser.finish())
                with self.assertRaises(ValueError):
                    parser.feed("unexpected tail")


class StreamClientTests(unittest.TestCase):
    def response(self, *, status=200, content_type="text/event-stream", content=b""):
        response = requests.Response()
        response.status_code = status
        response.headers["Content-Type"] = content_type
        response._content = content
        response._content_consumed = True
        return response

    def test_stream_delivers_first_slice_before_remaining_chunks(self):
        deltas = []
        response = self.response()
        response.headers["Transfer-Encoding"] = "chunked"

        def chunks(**kwargs):
            # Delimiters and a multi-line event may cross HTTP chunk boundaries.
            yield b'data: {"choices":\r\ndata: ' + json.dumps([{"delta": {"content": FIRST}}]).encode() + b"}\r"
            yield b"\n\r"
            yield b"\n"
            self.assertEqual([FIRST], deltas)
            yield b"data: " + json.dumps({"choices": [{"delta": {"content": REST}}]}).encode() + b"\n\n"
            yield b'data: {"choices":[],"reasoning_context":{"history":[]},"x_evaluation_timing":{"steps_since_thinking":2,"force_thinking_steps":3}}\n\n'
            yield b"data: [DONE]\n\n"

        with ModelClient("http://localhost:8000", "fixture") as client, \
             patch.object(client._session, "post", return_value=response) as post, \
             patch.object(response, "iter_content", side_effect=chunks), \
             patch.object(response, "close") as close:
            client.server_reasoning = True
            self.assertEqual(FIRST + REST, client.complete_stream([], on_delta=deltas.append))
            self.assertEqual({"history": []}, client.last_reasoning_context)
            timing = client.last_request_timing
            self.assertGreaterEqual(timing["first_slice_ms"], 0)
            self.assertLessEqual(timing["first_slice_received_monotonic"], timing["response_received_monotonic"])
            self.assertEqual(2, timing["server_timing"]["steps_since_thinking"])
            self.assertTrue(orjson_payload(post)["stream_action_slices"])
            close.assert_called_once()

    def test_json_and_advertised_legacy_server_fall_back(self):
        content = FIRST + REST
        response = self.response(content_type="application/json", content=json.dumps({
            "choices": [{"message": {"content": content}}],
        }).encode())
        for supported in (True, False):
            with ModelClient("http://localhost:8000", "fixture") as client, \
                 patch.object(client._session, "post", return_value=response) as post:
                client.server_action_slice_streaming = supported
                deltas = []
                self.assertEqual(content, client.complete_stream([], on_delta=deltas.append))
                self.assertEqual([content], deltas)
                self.assertIs(supported, orjson_payload(post)["stream"])
                self.assertIs(supported, "stream_action_slices" in orjson_payload(post))

    def test_stream_http_error_releases_response_without_retrying(self):
        response = self.response(status=409, content_type="application/json", content=b"slot is busy")
        with ModelClient("http://localhost:8000", "fixture") as client, \
             patch.object(client._session, "post", return_value=response) as post, \
             patch.object(response, "close") as close:
            with self.assertRaisesRegex(RuntimeError, "409.*slot is busy"):
                client.complete_stream([])
            self.assertEqual(0, client._active_requests)
            post.assert_called_once()
            close.assert_called_once()


def orjson_payload(post):
    return json.loads(post.call_args.kwargs["data"])


class DynamicFrameSizeTests(unittest.TestCase):
    def test_motion_and_scheduling_select_resolution(self):
        from lumine2_client.model.frame_size import DynamicFrameSizePolicy, parse_frame_size

        self.assertEqual("dynamic", parse_frame_size("dynamic"))
        policy = DynamicFrameSizePolicy()
        frame = lambda level: np.full((48, 80, 3), level, np.uint8)
        high, low = (1280, 720), (960, 540)
        self.assertEqual((high, "cold_start"), policy.choose(frame(10)))
        self.assertEqual((high, "static_ui"), policy.choose(frame(11)))
        self.assertEqual((low, "cruise_540p"), policy.choose(frame(30)))
        self.assertEqual((high, "scene_change"), policy.choose(frame(125)))
        self.assertEqual((high, "forced_thinking_next"), policy.choose(frame(140), steps_since_thinking=2, force_thinking_steps=3))
        self.assertEqual((high, "previous_thought"), policy.choose(frame(160), reasoning_emitted=True))
        policy.reset()
        self.assertEqual((high, "cold_start"), policy.choose(frame(170)))


class RuntimeControlTests(unittest.TestCase):
    def test_pause_hotkey_uses_edges_and_stop_remains_available(self):
        from lumine2_client.env.stop_hotkey import StopController

        pressed = iter([(False, True), (False, True), (False, False),
                        (False, True), (True, True)])
        pauses, closed = [], threading.Event()
        desktop = SimpleNamespace(stop_chord_reader=lambda **_: (lambda: next(pressed), closed.set))
        with patch("lumine2_client.env.stop_hotkey.platform_modules", return_value=(desktop, None)):
            with StopController(on_pause=lambda: pauses.append(True)) as stop:
                self.assertTrue(stop.event.wait(2))
        self.assertEqual([True, True], pauses)
        self.assertTrue(closed.is_set())

    def test_pause_releases_and_invalidates_actions_and_nudge_is_one_shot(self):
        from lumine2_client.run import SessionController

        session = SessionController()
        released, received = [], threading.Event()
        session.bind_input_release(lambda: released.append(True))
        unsubscribe = session.subscribe(lambda state: received.set() if state["status"] == "paused" else None)
        generation, instruction = session.request_settings()
        self.assertIsNone(instruction)
        session.pause()
        session.pause()
        self.assertTrue(received.wait(2))
        self.assertEqual([True], released)
        self.assertIsNone(session.request_settings())
        session.resume()
        self.assertFalse(session.accepts(generation))
        session.update_instruction("next frame", mode="nudge")
        generation, instruction = session.request_settings()
        self.assertIsNone(instruction)
        self.assertEqual("next frame", session.admit_request(generation))
        self.assertIsNone(session.admit_request(generation))
        session.update_instruction("new task")
        self.assertFalse(session.accepts(generation))
        self.assertEqual("new task", session.request_settings()[1])
        unsubscribe()
        session.stop()

    def test_run_loop_starts_slice_during_request_and_keeps_full_record(self):
        from lumine2_client.run import run_loop

        first_executed = threading.Event()
        frames = []

        class Game:
            action_duration = 1 / 30
            active_keys = set()
            stop_event = threading.Event()

            def step(self, actions, *, keep_inputs, on_slice, on_batch_complete, **kwargs):
                for action in actions:
                    frames.append(action)
                    first_executed.set()
                    if on_slice:
                        on_slice(action)
                on_batch_complete()
                keep_inputs()

            def observe(self):
                return None, {}

            def _wait(self, seconds):
                self.stop_event.wait(seconds)

            def reset(self):
                pass

            _check_stop = _check_realtime_input = _execute_no_op_action = reset

        class Client:
            def reset(self):
                pass

            def complete_stream(self, messages, *, observation_index, on_delta):
                on_delta(FIRST)
                if not first_executed.wait(2):
                    raise RuntimeError("first action waited for the complete response")
                on_delta(REST)
                self.last_request_timing = {"first_slice_ms": 27.5}
                return FIRST + REST

        fout = io.StringIO()
        run_loop(Game(), Client(), SimpleNamespace(instruction="play", max_steps=1,
                 frame_size="1280x720", stream_actions=True, handoff_release_keys=()), fout, system_prompt="play")
        record = json.loads(fout.getvalue())
        self.assertEqual(parse_output(FIRST + REST)[1], frames)
        self.assertEqual("executed", record["action_status"])
        self.assertIs(True, record["stream_actions"])
        self.assertEqual(27.5, record["first_slice_latency_ms"])

    def test_pause_and_edits_keep_one_session_and_discard_stale_actions(self):
        from lumine2_client.run import SessionController, run_loop

        session = SessionController()
        calls, played, failures = [], [], []
        observed = threading.Event()
        started = [threading.Event() for _ in range(3)]
        release = [threading.Event() for _ in range(3)]
        unsubscribe = session.subscribe(
            lambda state: observed.set() if state.get("observation_index") == 0 else None)

        class Game:
            action_duration = 1 / 30
            active_keys = {"w"}
            stop_event = session.stop_event

            def observe(self):
                return None, {}

            def _wait(self, seconds):
                self.stop_event.wait(seconds)

            def step(self, action, *, on_slice, on_batch_complete, keep_inputs, check_action):
                for value in action:
                    check_action()
                    played.append(value)
                    on_slice(value)
                on_batch_complete()
                keep_inputs()

            def _execute_no_op_action(self):
                self.active_keys.clear()

            def reset(self):
                pass

            _check_stop = _check_realtime_input = reset

        class Client:
            resets = 0

            def reset(self):
                self.resets += 1

            def complete(self, messages, *, observation_index):
                calls.append(messages)
                started[observation_index].set()
                if not release[observation_index].wait(2):
                    raise RuntimeError("test did not release the request")
                return FIRST + REST

        game, client, log = Game(), Client(), io.StringIO()
        args = SimpleNamespace(instruction="old", max_steps=3, handoff_release_keys=())

        def run():
            try:
                run_loop(game, client, args, log, system_prompt="task: old", controller=session,
                         build_updated_prompt=lambda text: f"task: {text}")
            except BaseException as exc:
                failures.append(exc)

        worker = threading.Thread(target=run, daemon=True)
        worker.start()
        try:
            self.assertTrue(started[0].wait(2))
            session.pause()
            self.assertFalse(game.active_keys)
            release[0].set()
            self.assertTrue(observed.wait(2))
            self.assertFalse(started[1].is_set())
            self.assertEqual([], played)
            session.update_instruction("turn right", "nudge")
            session.resume()
            self.assertTrue(started[1].wait(2))
            self.assertEqual("task: old", calls[1][0]["content"])
            self.assertEqual([{"type": "text", "text": "turn right"}], calls[1][1]["content"])
            session.update_instruction("new task", "reset_context")
            release[1].set()
            self.assertTrue(started[2].wait(2))
            self.assertEqual("task: new task", calls[2][0]["content"])
            self.assertEqual([], calls[2][1]["content"])
        finally:
            for event in release:
                event.set()
            worker.join(3)
            unsubscribe()
        self.assertFalse(worker.is_alive())
        self.assertEqual([], failures)
        self.assertEqual(1, client.resets)
        self.assertEqual(parse_output(FIRST + REST)[1], played)
        self.assertEqual(["discarded", "discarded", "executed"],
                         [json.loads(line)["action_status"] for line in log.getvalue().splitlines()])
