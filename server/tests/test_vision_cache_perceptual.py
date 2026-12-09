"""CPU regressions for approximate reuse of action-frame vision features."""
from math import prod
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from sash import vision_cache


class PerceptualVisionCacheTests(unittest.TestCase):
    def install(self, *, threshold=0.01, max_reuse=4, audit=False):
        self.frames = {}
        self.vision_runs = 0
        state = SimpleNamespace(reasoning_context=None, reasoning_boundary=None)

        def preprocess(raw, _is_jpeg):
            pixels, shape = self.frames[raw]
            return pixels, torch.tensor([shape]), shape[1], shape[2]

        def tokenise(_messages, images):
            processed = [self.server._image_preprocess(*image) for image in images]
            pixels = torch.cat([item[0] for item in processed])
            grid = torch.cat([item[1] for item in processed])
            grid._cpu_grid = grid.tolist()
            return None, pixels, grid

        def record(_user_message, reply):
            if state.reasoning_context is None:
                state.reasoning_context = SimpleNamespace(reasoning=[])
            state.reasoning_boundary = None
            if reply == "thought":
                state.reasoning_context.reasoning.append(reply)
                state.reasoning_boundary = "reasoning_new_thought"

        def reset(source="api"):
            if source != "reasoning_refresh":
                state.reasoning_context = None

        def vit_forward(pixels, _grid, _weights):
            self.vision_runs += 1
            return pixels[:, :1] * 2

        self.server = SimpleNamespace(_state=state, _tokenise=tokenise,
                                      _image_preprocess=preprocess,
                                      _record_history=record, _do_reset=reset)
        self.engine = SimpleNamespace(vit_forward=vit_forward)
        integers = {"VISION_CACHE_MAX_ENTRIES": 32, "VISION_CACHE_MAX_REUSE": max_reuse}
        with (patch.object(vision_cache.config, "get_bool", return_value=audit),
              patch.object(vision_cache.config, "get_float", return_value=threshold),
              patch.object(vision_cache.config, "get_int", side_effect=integers.__getitem__)):
            self.cache = vision_cache.install(self.server, self.engine)

    def frame(self, raw, fill, *, shape=(1, 4, 8), first_patch=None):
        pixels = torch.full((prod(shape), 4), fill)
        if first_patch is not None:
            pixels[0] = torch.as_tensor(first_patch)
        self.frames[raw] = pixels, shape
        return pixels[:, :1] * 2

    def turn(self, *keys, thought=False):
        user = {"content": [{"type": "image_url", "image_url": "frame"}]}
        _, pixels, grid = self.server._tokenise([user], [(key, True) for key in keys])
        feature = self.engine.vit_forward(pixels, grid, None)
        self.server._record_history(user, "thought" if thought else "action")
        return feature

    def test_close_frames_use_patch_means_and_keep_the_real_baseline(self):
        self.install()
        base = self.frame(b"base", 0.0)
        self.frame(b"close", 0.006, first_patch=[-0.20, 0.20, 0.006, 0.006])
        drift = self.frame(b"drift", 0.012)
        torch.testing.assert_close(self.turn(b"base"), base)
        torch.testing.assert_close(self.turn(b"close"), base)
        torch.testing.assert_close(self.turn(b"drift"), drift)
        self.assertEqual(self.vision_runs, 2)
        self.assertEqual(self.cache.stats["perceptual_hits"], 1)
        self.assertEqual(self.cache.stats["perceptual_misses"], 2)

    def test_local_change_over_either_patch_limit_forces_a_real_pass(self):
        for threshold, patch_value in ((0.02, 0.18), (0.001, 0.02)):
            with self.subTest(threshold=threshold):
                self.install(threshold=threshold)
                self.frame(b"base", 0.0)
                changed = self.frame(b"changed", 0.0, first_patch=patch_value)
                self.turn(b"base")
                torch.testing.assert_close(self.turn(b"changed"), changed)
                self.assertEqual(self.vision_runs, 2)
                self.assertEqual(self.cache.stats["perceptual_misses"], 2)

    def test_equal_patch_count_with_a_different_grid_is_a_miss(self):
        self.install()
        self.frame(b"base", 0.0)
        reshaped = self.frame(b"reshaped", 0.006, shape=(1, 8, 4))
        self.turn(b"base")
        torch.testing.assert_close(self.turn(b"reshaped"), reshaped)
        self.assertEqual(self.vision_runs, 2)
        self.assertEqual(self.cache.stats["perceptual_misses"], 2)

    def test_exact_hit_takes_priority_over_reuse_limit(self):
        self.install(max_reuse=1)
        base = self.frame(b"base", 0.0)
        self.frame(b"near", 0.006)
        self.turn(b"base")
        torch.testing.assert_close(self.turn(b"near"), base)
        with patch.object(torch.Tensor, "float", side_effect=AssertionError("exact hit computed a signature")):
            torch.testing.assert_close(self.turn(b"base"), base)
        torch.testing.assert_close(self.turn(b"near"), base)
        self.assertEqual(self.vision_runs, 1)
        self.assertEqual(self.cache.stats["vision_hits"], 1)
        self.assertEqual(self.cache.stats["perceptual_hits"], 2)
        self.assertEqual(self.cache.stats["perceptual_skips_max_reuse"], 0)

    def test_reuse_limit_refreshes_the_baseline_and_full_reset_clears_it(self):
        self.install(max_reuse=1)
        base = self.frame(b"base", 0.0)
        near = self.frame(b"near", 0.006)
        self.frame(b"next", 0.012)
        self.turn(b"base")
        torch.testing.assert_close(self.turn(b"near"), base)
        self.server._do_reset(source="reasoning_refresh")
        torch.testing.assert_close(self.turn(b"near"), near)
        torch.testing.assert_close(self.turn(b"next"), near)
        self.assertEqual(self.vision_runs, 2)
        self.assertEqual(self.cache.stats["perceptual_hits"], 2)
        self.assertEqual(self.cache.stats["perceptual_skips_max_reuse"], 1)
        self.assertEqual(self.cache.stats["perceptual_misses"], 1)

        self.server._do_reset()
        self.assertEqual(self.cache.stats["perceptual_hits"], 0)
        self.assertEqual(self.cache.stats["perceptual_skips_max_reuse"], 0)
        self.assertEqual(self.cache.stats["perceptual_misses"], 0)
        torch.testing.assert_close(self.turn(b"near"), near)
        self.assertEqual(self.vision_runs, 3)

    def test_multi_image_prefix_gets_exact_features_in_input_order(self):
        self.install()
        base = self.frame(b"base", 0.0)
        near = self.frame(b"near", 0.006)
        extra = self.frame(b"extra", 0.010, shape=(1, 2, 4))
        self.turn(b"base")
        torch.testing.assert_close(self.turn(b"near"), base)
        actual = self.turn(b"near", b"extra", b"base")
        torch.testing.assert_close(actual, torch.cat([near, extra, base]))
        self.assertEqual(self.vision_runs, 3)
        self.assertEqual(self.cache.stats["perceptual_hits"], 1)

    def test_completed_thought_does_not_replace_the_action_baseline(self):
        self.install()
        base = self.frame(b"base", 0.0)
        thought = self.frame(b"thought", 0.25)
        self.frame(b"near", 0.006)
        self.turn(b"base")
        torch.testing.assert_close(self.turn(b"thought", thought=True), thought)
        torch.testing.assert_close(self.turn(b"near"), base)
        self.assertEqual(self.vision_runs, 2)

    def test_disabled_and_audit_paths_do_not_compute_signatures(self):
        for threshold, audit in ((0.0, False), (0.01, True)):
            with self.subTest(threshold=threshold, audit=audit):
                self.install(threshold=threshold, audit=audit)
                base = self.frame(b"base", 0.0)
                near = self.frame(b"near", 0.006)
                with patch.object(torch.Tensor, "float", side_effect=AssertionError("computed a signature")):
                    torch.testing.assert_close(self.turn(b"base"), base)
                    torch.testing.assert_close(self.turn(b"near"), near)
                    torch.testing.assert_close(self.turn(b"near"), near)
                self.assertEqual(self.vision_runs, 5 if audit else 2)
                self.assertEqual(self.cache.stats["vision_hits"], 1)
                self.assertEqual(self.cache.stats["audits"], 3 if audit else 0)
                self.assertEqual(self.cache.stats["perceptual_hits"], 0)
                self.assertEqual(self.cache.stats["perceptual_skips_max_reuse"], 0)
                self.assertEqual(self.cache.stats["perceptual_misses"], 0)
