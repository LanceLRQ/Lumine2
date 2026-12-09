"""Collect input-channel maxima with the original BF16 serving model."""
from __future__ import annotations

import argparse
import base64
import io
from itertools import islice
import json
from pathlib import Path
import random
import sys

from sash import config


FORMAT_VERSION = 1
DEFAULT_PROMPT = "Play the game from the screenshot and reply using the Lumine action protocol."


def projection_widths(geometry):
    widths = {}
    for i in range(geometry["N_LAYERS"]):
        prefix = f"layer.{i}."
        attention = i in geometry["ATTN_LAYERS"]
        widths[prefix + ("qkv" if attention else "in")] = geometry["HIDDEN"]
        widths[prefix + ("o" if attention else "out")] = (
            geometry["Q_HEADS"] * geometry["HEAD_DIM"] if attention
            else geometry["DN_VAL_HEADS"] * geometry["DN_DIM"]
        )
        widths[prefix + "gateup"] = geometry["HIDDEN"]
        widths[prefix + "down"] = geometry["INTER"]
    return widths


def _artifact_geometry(geometry):
    return {name: sorted(value) if isinstance(value, (set, frozenset)) else value
            for name, value in geometry.items()}


class ActivationMaxima:
    def __init__(self):
        self.values = {}

    def observe(self, name, activation):
        current = activation.detach().reshape(-1, activation.shape[-1]).float().abs().amax(dim=0)
        previous = self.values.get(name)
        self.values[name] = current if previous is None else previous.maximum(current)


def save_calibration(path, act_max, geometry, *, alpha, n_frames):
    import torch

    path = Path(path)
    data = {
        "format_version": FORMAT_VERSION,
        "alpha": alpha,
        "n_frames": n_frames,
        "model_geometry": _artifact_geometry(geometry),
        "act_max": {name: value.detach().float().cpu().contiguous() for name, value in act_max.items()},
    }
    _validate_calibration(data, geometry)
    if path.suffix == ".pt":
        torch.save(data, path)
    elif path.suffix == ".safetensors":
        from safetensors.torch import save_file
        save_file(data["act_max"], path, metadata={
            name: json.dumps(value) for name, value in data.items() if name != "act_max"
        })
    else:
        raise ValueError("Calibration output must have a .pt or .safetensors extension")


def _validate_calibration(data, geometry):
    import torch

    if not isinstance(data, dict) or data.get("format_version") != FORMAT_VERSION:
        raise ValueError(f"SmoothQuant requires calibration format_version={FORMAT_VERSION}")
    alpha = data.get("alpha")
    if type(alpha) not in (float, int) or not 0 <= alpha <= 1:
        raise ValueError("SmoothQuant calibration alpha must be in [0, 1]")
    n_frames = data.get("n_frames")
    if type(n_frames) is not int or n_frames < 1:
        raise ValueError("SmoothQuant calibration n_frames must be positive")
    if data.get("model_geometry") != _artifact_geometry(geometry):
        raise ValueError("SmoothQuant calibration model_geometry does not match the checkpoint")
    act_max = data.get("act_max")
    if not isinstance(act_max, dict):
        raise ValueError("SmoothQuant calibration must contain an act_max dictionary")
    expected = projection_widths(geometry)
    for key, width in expected.items():
        values = act_max.get(key)
        if (not isinstance(values, torch.Tensor) or values.dtype != torch.float32
                or values.shape != (width,) or not torch.isfinite(values).all().item()
                or (values < 0).any().item()):
            raise ValueError(f"SmoothQuant calibration requires finite nonnegative FP32 {key} [{width}]")
    if unexpected := act_max.keys() - expected.keys():
        raise ValueError(f"Unexpected SmoothQuant projections: {sorted(unexpected)}")


def load_calibration(path, geometry):
    import torch

    path = Path(path)
    if path.suffix == ".pt":
        data = torch.load(path, map_location="cpu", weights_only=True)
    elif path.suffix == ".safetensors":
        from safetensors import safe_open
        with safe_open(path, framework="pt", device="cpu") as handle:
            data = {name: json.loads(value) for name, value in (handle.metadata() or {}).items()}
            data["act_max"] = {name: handle.get_tensor(name) for name in handle.keys()}
    else:
        raise ValueError("SmoothQuant scales must be a .pt or .safetensors file")
    _validate_calibration(data, geometry)
    return data


def add_frame_source_args(parser):
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--frames-dir", type=Path, help="Directory of .jpg, .jpeg or .png screenshots")
    sources.add_argument("--execution-jsonl", type=Path, help="Client JSONL with processed_frame JPEGs")
    sources.add_argument("--synthetic-frames", type=int, metavar="N", help="Generate N diagnostic frames")


def iter_frames(*, frames_dir=None, execution_jsonl=None, synthetic_frames=None, max_frames=32):
    """Yield (encoded bytes, is_jpeg) without re-encoding recorded frames."""
    def recorded_frames():
        with Path(execution_jsonl).open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip() and (frame := json.loads(line).get("processed_frame")):
                    yield base64.b64decode(frame.removeprefix("data:image/jpeg;base64,"), validate=True)

    def synthetic():
        from PIL import Image
        rng = random.Random(357)
        for _ in range(synthetic_frames):
            frame = Image.frombytes("RGB", (960, 540), rng.randbytes(960 * 540 * 3))
            buffer = io.BytesIO()
            frame.save(buffer, "JPEG", quality=85)
            yield buffer.getvalue()

    if frames_dir is not None:
        if not Path(frames_dir).is_dir():
            raise FileNotFoundError(f"Screenshot directory not found: {frames_dir}")
        encoded = (path.read_bytes() for path in sorted(Path(frames_dir).iterdir())
                   if path.is_file() and path.suffix.lower() in (".jpg", ".jpeg", ".png"))
    elif execution_jsonl is not None:
        encoded = recorded_frames()
    else:
        encoded = synthetic()
    for raw in islice(encoded, max_frames):
        yield raw, raw.startswith(b"\xff\xd8")


def frame_messages(system_prompt, frame):
    raw, is_jpeg = frame
    mime = "image/jpeg" if is_jpeg else "image/png"
    image_url = f"data:{mime};base64," + base64.b64encode(raw).decode("ascii")
    return [{"role": "system", "content": system_prompt},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": image_url}}]}]


def _calibrate(args):
    import os
    from unittest.mock import patch

    import torch
    from PIL import Image

    if not torch.cuda.is_available():
        raise RuntimeError("SmoothQuant calibration requires a GPU that can run the BF16 model")
    # This is a separate process using the original BF16 trunk and activation layout.
    os.environ.update(MODEL_PATH=str(args.model_path), WEIGHT_DTYPE="bf16", TP_SIZE="1", TP_RANK="0",
                      KV_CACHE_DTYPE="bf16", SM86_OPT_PROFILE="off", MTP_LOCAL_PREFILL="0")
    from sash import engine, server

    server._processor = server.AutoProcessor.from_pretrained(args.model_path)
    engine.st.validate(server._processor.tokenizer)
    server._ip = server._processor.image_processor
    server._ps = server._ip.patch_size
    server._ms = server._ip.merge_size
    server._tps = server._ip.temporal_patch_size

    frames = iter_frames(frames_dir=args.frames_dir, execution_jsonl=args.execution_jsonl,
                         synthetic_frames=args.synthetic_frames, max_frames=args.max_frames)
    prompt = (args.system_prompt_file.read_text(encoding="utf-8")
              if args.system_prompt_file is not None else DEFAULT_PROMPT)
    weights = engine.load_weights(args.model_path)
    ex = engine.GraphExecutor(weights, max_len=min(engine.MAX_LEN, 8192), run_setup_graph=False)
    names = {}
    for key in projection_widths(engine._geo):
        _, index, projection = key.split(".")
        names[id(getattr(weights.layers[int(index)], projection + "_fp8"))] = key
    stats = ActivationMaxima()
    prefill_linear = engine._prefill_linear

    def collect(x, activation_scale, weight, weight_scale, return_scaled=False):
        if (name := names.get(id(weight))) is not None:
            stats.observe(name, x)
        return prefill_linear(x, activation_scale, weight, weight_scale, return_scaled)

    n_frames = 0
    with torch.inference_mode(), patch.object(engine, "_prefill_linear", collect):
        for raw, is_jpeg in frames:
            ex.reset()
            messages = frame_messages(prompt, (raw, is_jpeg))
            rgb_jpeg = False
            if is_jpeg:
                # Let the PIL path convert grayscale and CMYK screenshots to RGB.
                with Image.open(io.BytesIO(raw)) as image:
                    rgb_jpeg = image.mode == "RGB"
            ids, pixels, grid = server._tokenise(messages, [(raw, rgb_jpeg)])
            ex._next_prefill_skip_lm_head = True
            ex.prefill(engine.Req(), ids, pixel_values=pixels, grid_thw=grid)
            n_frames += 1
    if not n_frames:
        raise ValueError("No calibration frames found")
    save_calibration(args.output, stats.values, engine._geo, alpha=args.alpha, n_frames=n_frames)
    print(f"Saved {len(stats.values)} projection maxima from {n_frames} frames to {args.output}",
          file=sys.stderr)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_frame_source_args(parser)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--alpha", type=float, default=config.get_float("SMOOTHQUANT_ALPHA"))
    parser.add_argument("--max-frames", type=int, default=32)
    parser.add_argument("--system-prompt-file", type=Path)
    args = parser.parse_args(argv)
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be in [0, 1]")
    if args.max_frames < 1 or (args.synthetic_frames is not None and args.synthetic_frames < 1):
        parser.error("frame counts must be positive")
    if args.output.suffix not in (".pt", ".safetensors"):
        parser.error("--output must have a .pt or .safetensors extension")
    _calibrate(args)


if __name__ == "__main__":
    main()
