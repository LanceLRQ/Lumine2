"""CPU regressions for incremental SSE and cross-turn frame reuse."""
import ast
import asyncio
import json
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sash.special_tokens import ACTION_START, ACTION_SEP, ACTION_END, THOUGHT_START, THOUGHT_END

FIRST = ACTION_START + "0 0 0" + ACTION_SEP + "W" + ACTION_SEP
LAST = "Shift" + ACTION_END


def scenario(replies, pause_after=None):
    from tests.test_decode_guard import _ProtocolTokenizer
    from tests.test_server_endpoints import EndpointTests

    ns, state, ex, _ = EndpointTests()._build_http_env()
    tok = _ProtocolTokenizer()
    ex.snapshot_decode_start = Mock()
    ex.restore_decode_start = Mock()
    blocked, resume = threading.Event(), threading.Event()
    candidates = iter(replies)

    def run(req, first, draft, max_new_tokens, on_tokens=None):
        text = next(candidates)
        ids = tok.encode(text)
        for i, token in enumerate(ids, 1):
            if on_tokens:
                on_tokens([token])
            if pause_after and tok.decode(ids[:i]) == pause_after:
                blocked.set()
                if not resume.wait(2):
                    raise TimeoutError("decode did not resume")
        return ids, 1.0, 1

    ex.run = run
    ns.update(_processor=SimpleNamespace(tokenizer=tok), _min_action_tokens=lambda: 6,
              _sample_first_token=Mock(), _action_format_guard_enabled=lambda: True,
              _force_thinking_steps=5)

    def handle(messages, max_tokens, **kwargs):
        ids, _, _, reply, _ = ns["_decode_with_format_guard"](None, None, max_tokens)
        return reply, dict(pos_before=0, kv_before=0, n_cached=0, n_evicted=0, cold_start=True,
                           image_wh=None, n_prefill_tok=10, n_image_tok=0, n_generated=len(ids),
                           tail_unbacked=True, forced_thinking=False, started_thinking=False,
                           accept_rate=1, slot_accept_rates=[1, 1, 1], n_steps=1, parse_ms=0,
                           prepare_ms=0, preprocess_ms=0, prefill_ms=2, decode_ms=3, close_ms=0,
                           steps_since_thinking=1,
                           reasoning_context={"history": []})
    ns["_handle_chat"] = handle
    return ns, state, ex, blocked, resume


def request(incremental=True, include_context=True):
    from tests.test_decode_guard import FakeRequest

    return FakeRequest(dict(messages=[dict(role="user", content="frame")], max_tokens=128,
                            stream=True, stream_action_slices=incremental, include_reasoning_context=include_context))


def payload(chunk):
    return json.loads(chunk.decode()[6:])


class DecodeNotificationTests(unittest.TestCase):
    def test_stop_truncates_before_notifying_and_preserves_phase_counts(self):
        # Lift the production method as in test_mtp, without importing a CUDA executor.
        from sash import special_tokens
        path = Path(__file__).resolve().parents[1] / "sash" / "engine.py"
        cls = next(n for n in ast.parse(path.read_text()).body if getattr(n, "name", "") == "GraphExecutor")
        run = next(n for n in cls.body if getattr(n, "name", "") == "run")
        run.decorator_list = []
        ns = dict(st=special_tokens, begin_sampling_request=Mock())
        exec(compile(ast.Module([run], type_ignores=[]), str(path), "exec"), ns)
        ex = Mock(action_grammar=None, _emitted_token_ids=[123, special_tokens.ACTION_END_ID, 456],
                  _last_step_drafts=3, _last_draft_token_ids=[123, 124, 125])
        ex.decode_step_spec4.return_value = ([123, special_tokens.ACTION_END_ID, 456], 2, None)
        notes = []
        def observe(tokens):
            notes.append((tokens, ex.truncate_step.called))
        timer = Mock()
        with patch.dict(sys.modules, {"sash.diagnostics.phase_decode_timing": timer}):
            out, rate, drafted = ns["run"](ex, None, Mock(item=lambda: special_tokens.ACTION_START_ID),
                                            None, max_new_tokens=10, on_tokens=observe)
        self.assertEqual(notes, [([special_tokens.ACTION_START_ID], False),
                                 ([123, special_tokens.ACTION_END_ID], True)])
        self.assertEqual(out, [special_tokens.ACTION_START_ID, 123, special_tokens.ACTION_END_ID])
        self.assertEqual((rate, drafted), (2 / 3, 3))
        self.assertFalse(ex.tail_unbacked)
        self.assertEqual(ex._mtp_phase_metrics["token_counts"]["total"], 3)
        timer.DecodePhaseTimer.return_value.finish.assert_called_once()


class ActionSliceStreamingTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"ACTION_SLICE_STREAMING": "1"})
        env.start()
        self.addCleanup(env.stop)

    async def test_disabled_by_default_buffers_even_when_requested(self):
        with patch.dict(os.environ, {}, clear=True):
            ns, state, _, blocked, resume = scenario([FIRST + LAST], FIRST)
            self.assertFalse((await ns["health"]())["action_slice_streaming_supported"])
            resp = await ns["chat_completions"](request())
            first = asyncio.create_task(anext(resp.body_iterator))
            try:
                self.assertTrue(await asyncio.to_thread(blocked.wait, .5))
                self.assertFalse(first.done())
                self.assertEqual(state.history, [])
            finally:
                resume.set()
            self.assertEqual(payload(await asyncio.wait_for(first, 1))["choices"][0]["delta"]["content"],
                             FIRST + LAST)
            rest = [chunk async for chunk in resp.body_iterator]
            self.assertEqual(rest[-1], b"data: [DONE]\n\n")

    async def test_explicit_stream_has_timing_without_reasoning_context(self):
        ns, _, _, _, _ = scenario([FIRST + LAST])
        resp = await ns["chat_completions"](request(include_context=False))
        chunks = [chunk async for chunk in resp.body_iterator]
        final = payload(chunks[-2])
        self.assertNotIn("reasoning_context", final)
        self.assertEqual(5, final["x_evaluation_timing"]["force_thinking_steps"])

    async def test_health_reports_selected_profile_and_effective_features(self):
        with patch.dict(os.environ, {"SM86_OPT_PROFILE": "int8_sq", "REASONING_MAX_TOKENS": "96",
                                     "VISION_CACHE_SIMILARITY_THRESHOLD": "0.008"}):
            ns, _, ex, _, _ = scenario([FIRST + LAST])
            unsupported = await ns["health"]()
            self.assertEqual(unsupported["sm86_opt_profile"], "int8_sq")
            self.assertFalse(unsupported["sm86_opt_profile_active"])
            self.assertIsNone(unsupported["smoothquant_scales_path"])
            self.assertIsNone(unsupported["vision_cache_stats"])
            ex.w = SimpleNamespace(weight_dtype="int8_sq", smoothquant_scales_path="/tmp/scales.pt")
            ns.update(_sm86_opt_profile_active=True,
                      _vision_cache=SimpleNamespace(stats={"perceptual_hits": 2}))
            h = await ns["health"]()
            self.assertTrue(h["sm86_opt_profile_active"])
            self.assertEqual(h["smoothquant_scales_path"], "/tmp/scales.pt")
            self.assertEqual(h["reasoning_max_tokens"], 96)
            self.assertEqual(h["vision_cache_similarity_threshold"], 0.008)
            self.assertEqual(h["vision_cache_max_reuse"], 4)
            self.assertEqual(h["vision_cache_stats"], {"perceptual_hits": 2})

    async def test_first_slice_arrives_while_decode_is_blocked(self):
        ns, state, _, blocked, resume = scenario([FIRST + LAST], FIRST)
        resp = await ns["chat_completions"](request())
        try:
            first = await asyncio.wait_for(anext(resp.body_iterator), 1)
            self.assertTrue(await asyncio.to_thread(blocked.wait, .5))
            self.assertEqual(payload(first)["choices"][0]["delta"]["content"], FIRST)
            self.assertTrue(ns["_request_slot_lock"].locked())
            self.assertEqual(state.history, [])
        finally:
            resume.set()
        rest = [chunk async for chunk in resp.body_iterator]
        self.assertEqual(payload(rest[0])["choices"][0]["delta"]["content"], LAST)
        self.assertEqual(rest[-1], b"data: [DONE]\n\n")
        final = payload(rest[-2])
        self.assertEqual(final["reasoning_context"], {"history": []})
        timing = final["x_evaluation_timing"]
        self.assertEqual((timing["steps_since_thinking"], timing["force_thinking_steps"]), (1, 5))
        self.assertEqual((timing["prefill_ms"], timing["decode_ms"]), (2, 3))
        self.assertLessEqual(timing["first_slice_ms"], timing["server_total_ms"])
        self.assertEqual(state.history[-1]["content"], FIRST + LAST)
        self.assertTrue((await ns["health"]())["action_slice_streaming_supported"])

    async def test_disconnect_keeps_slot_until_worker_commits(self):
        ns, state, _, blocked, resume = scenario([FIRST + LAST], FIRST)
        completed = threading.Event()
        ns["_advance_context_window"] = lambda: completed.set()
        resp = await ns["chat_completions"](request())
        try:
            await asyncio.wait_for(anext(resp.body_iterator), 1)
            await resp.body_iterator.aclose()
            self.assertTrue(await asyncio.to_thread(blocked.wait, .5))
            self.assertTrue(ns["_request_slot_lock"].locked())
            with self.assertRaises(ns["HTTPException"]) as caught:
                await ns["reset"]()
            self.assertEqual(caught.exception.status_code, 409)
        finally:
            resume.set()
        self.assertTrue(await asyncio.to_thread(completed.wait, 1))
        for _ in range(100):
            if not ns["_request_slot_lock"].locked():
                break
            await asyncio.sleep(.005)
        self.assertFalse((await ns["health"]())["busy"])
        self.assertEqual(state.history[-1]["content"], FIRST + LAST)

    async def test_thought_retries_are_buffered_in_both_stream_modes(self):
        good = THOUGHT_START + "go" + THOUGHT_END + FIRST + LAST
        for incremental in (False, True):
            with self.subTest(incremental=incremental):
                ns, state, ex, _, _ = scenario([THOUGHT_START + "bad" + FIRST + LAST, good])
                resp = await ns["chat_completions"](request(incremental))
                chunks = [chunk async for chunk in resp.body_iterator]
                self.assertEqual(len(chunks), 3)
                self.assertEqual(payload(chunks[0])["choices"][0]["delta"]["content"], good)
                self.assertIn("x_evaluation_timing", payload(chunks[-2]))
                self.assertEqual(state.history[-1]["content"], good)
                ex.restore_decode_start.assert_called_once()

    async def test_action_retries_before_first_valid_slice(self):
        bad = ACTION_START + "0 0 0" + ACTION_SEP + "UNKNOWN" + ACTION_END
        ns, state, ex, _, _ = scenario([bad, FIRST + LAST])
        resp = await ns["chat_completions"](request())
        chunks = [chunk async for chunk in resp.body_iterator]
        self.assertEqual(len(chunks), 3)
        self.assertEqual(payload(chunks[0])["choices"][0]["delta"]["content"], FIRST + LAST)
        self.assertEqual(state.history[-1]["content"], FIRST + LAST)
        ex.restore_decode_start.assert_called_once()

    async def test_nonstream_timing_header_contains_schedule(self):
        from tests.test_decode_guard import FakeRequest

        ns, _, _, _, _ = scenario([FIRST + LAST])
        body = FakeRequest(dict(messages=[dict(role="user", content="frame")], max_tokens=128))
        resp = await ns["chat_completions"](body)
        timing = json.loads(resp.headers["X-Evaluation-Timing"])
        self.assertEqual((timing["steps_since_thinking"], timing["force_thinking_steps"]), (1, 5))

    async def test_rejected_suffix_never_replaces_published_prefix(self):
        ns, state, _, _, _ = scenario([FIRST + "UNKNOWN" + ACTION_END])
        resp = await ns["chat_completions"](request())
        chunks = [chunk async for chunk in resp.body_iterator]
        self.assertEqual(payload(chunks[0])["choices"][0]["delta"]["content"], FIRST)
        self.assertIn("error", payload(chunks[-2]))
        self.assertEqual(state.history, [])
        self.assertFalse(ns["_request_slot_lock"].locked())
        ns["_do_reset"].assert_called()


class FrameRetentionTests(unittest.TestCase):
    def test_repeated_action_hits_features_and_reset_releases_frames(self):
        import torch
        from sash import vision_cache
        state = SimpleNamespace(reasoning_context=SimpleNamespace(reasoning=[[1]]), reasoning_boundary=None)
        server = SimpleNamespace(_state=state, _record_history=Mock(),
                                 _do_reset=lambda: setattr(state, "reasoning_context", None))
        server._image_preprocess = lambda raw, jpeg: torch.tensor([[raw[0]]])
        grid = torch.tensor([[1, 1, 1]])
        server._tokenise = lambda msgs, images: (None, server._image_preprocess(*images[0]), grid)
        engine = SimpleNamespace(vit_forward=lambda pixels, grid, weights: pixels * 2)
        with patch.object(vision_cache.config, "get_bool", return_value=True), \
             patch.object(vision_cache.config, "get_int", return_value=2):
            cache = vision_cache.install(server, engine)
        image = {"content": [{"type": "image_url", "image_url": "frame"}]}
        def turn(raw, thought=False):
            _, pixels, sizes = server._tokenise([], [(raw, True)])
            self.assertTrue(torch.equal(engine.vit_forward(pixels, sizes, None), pixels * 2))
            state.reasoning_boundary = "reasoning_new_thought" if thought else None
            server._record_history(image, "")
        turn(b"r", True)
        turn(b"a")
        turn(b"a")
        self.assertEqual((cache.stats["preprocess_hits"], cache.stats["vision_hits"]), (1, 1))
        turn(b"b")
        self.assertEqual(set(cache.entries), {vision_cache.frame_key(x, True) for x in (b"r", b"b")})
        self.assertEqual(cache.stats["audits"], 4)
        server._do_reset()
        self.assertEqual(len(cache.entries), 0)
        self.assertEqual(len(cache.reasoning_keys), 0)
        self.assertIsNone(cache.last_action_key)


if __name__ == "__main__":
    unittest.main()
