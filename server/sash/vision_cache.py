"""Opt-in, bounded image preprocessing and vision-feature cache for one server.

Entries are keyed by the exact encoded image bytes. Retained reasoning frames and
the most recent cached action frame survive completed requests. Single-image
requests can optionally reuse the action frame's features for similar inputs.
Model weights and processor settings must remain immutable for this installation's lifetime.
"""
from collections import OrderedDict
import hashlib
from math import prod

from sash import config
import torch


def frame_key(raw, is_jpeg):
    return hashlib.sha256(raw).digest(), bool(is_jpeg)


class VisionCache:
    def __init__(self, max_entries=32):
        if max_entries < 1:
            raise ValueError("VISION_CACHE_MAX_ENTRIES must be positive")
        self.max_entries = max_entries
        self.entries = OrderedDict()
        self.reasoning_keys = []
        self.last_action_key = None
        self.consecutive_perceptual_hits = 0
        self.stats = dict(preprocess_hits=0, preprocess_misses=0,
                          vision_hits=0, vision_misses=0, audits=0,
                          perceptual_hits=0, perceptual_skips_max_reuse=0,
                          perceptual_misses=0)

    def get(self, key):
        entry = self.entries.get(key)
        if entry is not None:
            self.entries.move_to_end(key)
        return entry

    def put(self, key, entry):
        self.entries[key] = entry
        self.entries.move_to_end(key)
        while len(self.entries) > self.max_entries:
            # Replace the previous action before evicting retained thoughts.
            victim = next((k for k in self.entries if k != key and k not in self.reasoning_keys),
                          next(iter(self.entries)))
            del self.entries[victim]

    def retain_reasoning(self, current_key, rounds, new_thought):
        if new_thought:
            # A text-only thought still occupies a history round. Preserve its
            # None slot so later history eviction drops the matching image.
            self.reasoning_keys.append(current_key)
        elif current_key is not None:
            self.last_action_key = current_key
        self.reasoning_keys = self.reasoning_keys[-rounds:] if rounds else []
        keep = {*self.reasoning_keys, self.last_action_key}
        for key in list(self.entries):
            if key not in keep:
                del self.entries[key]


def install(server, engine):
    if getattr(server, "_vision_cache", None) is not None:
        raise RuntimeError("Vision cache already installed")
    cache = VisionCache(config.get_int("VISION_CACHE_MAX_ENTRIES"))
    audit = config.get_bool("VISION_CACHE_AUDIT")
    threshold = config.get_float("VISION_CACHE_SIMILARITY_THRESHOLD") if not audit else 0.0
    max_reuse = config.get_int("VISION_CACHE_MAX_REUSE") if threshold > 0 else 0
    max_patch_difference = min(0.12, threshold * 12)
    original_preprocess = server._image_preprocess
    original_tokenise = server._tokenise
    original_vision = engine.vit_forward
    original_record = server._record_history
    original_reset = server._do_reset
    active_keys = None
    current_key = None

    def preprocess(raw, is_jpeg):
        key = frame_key(raw, is_jpeg)
        if active_keys is not None:
            active_keys.append(key)
        entry = cache.get(key)
        if entry is None:
            cache.stats["preprocess_misses"] += 1
            entry = {"processed": original_preprocess(raw, is_jpeg), "vision": None}
            cache.put(key, entry)
        else:
            cache.stats["preprocess_hits"] += 1
        return entry["processed"]

    def tokenise(messages, images):
        nonlocal active_keys, current_key
        if active_keys is not None:
            raise RuntimeError("Concurrent/nested vision-cache tokenise")
        active_keys = []
        try:
            result = original_tokenise(messages, images)
            ids, pixels, grid = result
            if pixels is not None:
                pixels._vision_frame_keys = tuple(active_keys)
                current_key = active_keys[-1]
            else:
                current_key = None
            return result
        finally:
            active_keys = None

    @torch.inference_mode()
    def vision(pixels, grid, weights):
        keys = getattr(pixels, "_vision_frame_keys", None)
        if keys is None:
            return original_vision(pixels, grid, weights)
        cpu_grid = getattr(grid, "_cpu_grid", None)
        if cpu_grid is None:
            cpu_grid = grid.tolist()
        if len(keys) != len(cpu_grid):
            raise RuntimeError("Cached frame/grid count mismatch")
        entries = [cache.get(key) for key in keys]
        # A deliberately tiny cache can evict entries within a single request.
        # Preserve full correctness through the original path in that case.
        if any(entry is None for entry in entries):
            return original_vision(pixels, grid, weights)
        if (threshold > 0 and len(keys) == 1 and entries[0]["vision"] is None
                and pixels.shape[0] == prod(cpu_grid[0])):
            previous = cache.entries.get(cache.last_action_key)
            same_grid = (previous is not None and previous["vision"] is not None
                         and previous["processed"][1].tolist() == [list(cpu_grid[0])])
            if same_grid and cache.consecutive_perceptual_hits >= max_reuse:
                cache.stats["perceptual_skips_max_reuse"] += 1
            else:
                if same_grid:
                    signature = pixels.float().mean(-1)
                    if "signature" not in previous:
                        previous["signature"] = previous["processed"][0].float().mean(-1)
                    difference = (signature - previous["signature"]).abs()
                    mean, max_patch = torch.stack((difference.mean(), difference.max())).tolist()
                    if mean <= threshold and max_patch <= max_patch_difference:
                        # Only real ViT outputs enter the SHA cache and become baselines.
                        cache.consecutive_perceptual_hits += 1
                        cache.stats["perceptual_hits"] += 1
                        return previous["vision"]
                    entries[0]["signature"] = signature
                cache.stats["perceptual_misses"] += 1
        features, offset = [], 0
        for key, entry, shape in zip(keys, entries, cpu_grid):
            n = shape[0] * shape[1] * shape[2]
            feature = entry["vision"]
            if feature is None:
                cache.stats["vision_misses"] += 1
                one_grid = torch.tensor([shape], dtype=torch.long)
                one_pixels = pixels[offset:offset + n]
                # The original single-frame CUDA graph returns borrowed storage.
                feature = original_vision(one_pixels, one_grid, weights).clone()
                entry["vision"] = feature
            else:
                cache.stats["vision_hits"] += 1
            features.append(feature)
            offset += n
        if offset != pixels.shape[0]:
            raise RuntimeError("Cached frame patch lengths do not cover pixels")
        result = features[0] if len(features) == 1 else torch.cat(features, dim=0)
        if threshold > 0:
            cache.consecutive_perceptual_hits = 0
        if audit:
            reference = original_vision(pixels, grid, weights)
            cache.stats["audits"] += 1
            if not torch.equal(result, reference):
                difference = (result.float() - reference.float()).abs().max().item()
                raise AssertionError(f"Vision cache differs from uncached batch: max_abs={difference}")
        return result

    def record(user_message, reply):
        result = original_record(user_message, reply)
        context = server._state.reasoning_context
        content = user_message.get("content", "")
        # A cold prompt can include historical images even when the incoming
        # user turn is text-only. In that case active_keys[-1] belongs to history.
        has_image = False
        if isinstance(content, list):
            for part in content:
                if part.get("type") == "image_url":
                    value = part.get("image_url", "")
                    has_image = has_image or bool(value.get("url", "") if isinstance(value, dict) else value)
        completed_key = current_key if has_image else None
        new_thought = server._state.reasoning_boundary == "reasoning_new_thought"
        if threshold > 0 and not new_thought:
            entry = cache.entries.get(completed_key)
            if entry is None or entry["vision"] is None:
                completed_key = None
        cache.retain_reasoning(completed_key, len(context.reasoning) if context is not None else 0,
                               new_thought)
        return result

    def reset(*args, **kwargs):
        nonlocal current_key
        result = original_reset(*args, **kwargs)
        current_key = None
        # Reasoning boundaries flush KV/GDN while retaining their image history.
        # API/session resets discard that history and should release its storage.
        if server._state.reasoning_context is None:
            cache.entries.clear()
            cache.reasoning_keys.clear()
            cache.last_action_key = None
            cache.consecutive_perceptual_hits = 0
            cache.stats.update(perceptual_hits=0, perceptual_skips_max_reuse=0, perceptual_misses=0)
        return result

    server._image_preprocess = preprocess
    server._tokenise = tokenise
    server._record_history = record
    server._do_reset = reset
    engine.vit_forward = vision
    server._vision_cache = cache
    return cache
