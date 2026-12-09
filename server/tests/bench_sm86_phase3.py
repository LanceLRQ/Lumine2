"""Calibrate and benchmark the BF16 and INT8 SmoothQuant presets on one RTX 3090."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import http.client
import io
from itertools import count
import json
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

from PIL import Image

from sash import config, special_tokens as st
from sash.calibrate_smoothquant import DEFAULT_PROMPT, add_frame_source_args, frame_messages, iter_frames
from sash.protocol.action_validation import parse_output, validate_action_reply


RESOLUTIONS = ((1280, 720), (960, 540))
SEED = 357


def _serve():
    """Child process: prepare quality samples in the live executor, then serve HTTP."""
    import torch
    from sash import server

    samples_path, results_path = Path(sys.argv.pop(1)), Path(sys.argv.pop(1))
    torch.manual_seed(SEED)
    init = server.init_engine
    run_turn = server._run_turn
    seeds = count(SEED)

    def seeded_turn(*args, **kwargs):
        torch.manual_seed(next(seeds))
        return run_turn(*args, **kwargs)

    def init_and_evaluate():
        init()
        ex = server._executor
        device = ex.kv_seq.device
        free, total = torch.cuda.mem_get_info(device)
        memory = dict(allocated_bytes=torch.cuda.memory_allocated(device),
                      reserved_bytes=torch.cuda.memory_reserved(device),
                      gpu_used_bytes=total - free, gpu_total_bytes=total)
        prompt, samples = torch.load(samples_path, weights_only=True)
        quality = []
        for i, frame in enumerate(samples):
            server._state.reset()
            ex.reset()
            torch.manual_seed(SEED + i)
            ids, pixels, grid = server._tokenise(frame_messages(prompt, frame), [frame])
            logits, draft = ex.prefill(server._state.req, ids, pixels, grid)
            full_logits = logits[0, -1].float().cpu()
            ex.set_action_only(True)
            first = server._sample_first_token(logits, action_only=True)
            _, _, _, reply, _ = server._decode_with_format_guard(first, draft, 512, action_only=True)
            validate_action_reply(reply)
            quality.append((full_logits, reply))
        ex.set_action_only(False)
        ex.reset()
        server._state.reset()
        torch.manual_seed(SEED)
        torch.save(dict(memory=memory, quality=quality), results_path)

    server.init_engine = init_and_evaluate
    server._run_turn = seeded_turn
    server.main()


def _check_health(health, profile, cap):
    required = dict(status="ok", weight_dtype=profile, sm86_opt_profile=profile,
                    sm86_opt_profile_active=True, pinned_embed_offload=True,
                    action_slice_streaming_supported=True, reasoning_max_tokens=cap,
                    vision_cache_similarity_threshold=0.008 if cap else 0.0,
                    strict_no_post_warmup_jit=True, post_warmup_jit_compiles=0,
                    post_warmup_new_specializations=0, last_compact_error=None)
    for name, expected in required.items():
        if health.get(name) != expected:
            raise RuntimeError(f"{profile}, cap={cap}: {name}={health.get(name)!r}, expected {expected!r}")
    return {**{name: health[name] for name in required},
            "vision_cache_stats": health["vision_cache_stats"],
            "smoothquant_scales_path": health["smoothquant_scales_path"]}


@contextmanager
def _server(args, work, profile, cap, samples_path):
    from tests.bench_sm86_http import request

    log_path = work / f"{profile}-{cap}.jsonl"
    results_path = work / f"{profile}-{cap}.pt"
    env = config.environment_with_overrides()
    for name in config.resolve_sm86_profile_defaults(profile, capability=(8, 6)):
        env.pop(name, None)
    env.update(MODEL_PATH=str(args.model_path), SM86_OPT_PROFILE=profile,
               REASONING_MAX_TOKENS=str(cap), SMOOTHQUANT_SCALES_PATH=str(args.scales_output),
               SMOOTHQUANT_ALPHA=str(args.alpha), TP_SIZE="1", TP_RANK="0",
               STRICT_NO_POST_WARMUP_JIT="1", SKIP_ENGINE_WARMUP="0")
    if not cap:
        env["VISION_CACHE_SIMILARITY_THRESHOLD"] = "0"
    command = [sys.executable, "-c", "from tests.bench_sm86_phase3 import _serve; _serve()",
               str(samples_path), str(results_path), "--host", "127.0.0.1", "--port", str(args.port),
               "--force-thinking-steps", "1", "--log-file", str(log_path)]
    proc = subprocess.Popen(command, env=env, stdout=sys.stderr)
    client = http.client.HTTPConnection("127.0.0.1", args.port, timeout=240)
    try:
        deadline = time.monotonic() + args.startup_timeout
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"{profile}, cap={cap}: server exited with {proc.returncode}")
            if results_path.is_file():
                try:
                    health, _ = request(client, "/health")
                    break
                except ConnectionRefusedError:
                    client.close()
            time.sleep(1)
        else:
            raise TimeoutError(f"{profile}, cap={cap}: server startup timed out")
        _check_health(health, profile, cap)
        with log_path.open(encoding="utf-8") as log:
            yield client, log, results_path
    finally:
        client.close()
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def _encode(image, fmt="JPEG"):
    out = io.BytesIO()
    image.save(out, fmt, quality=85)
    return out.getvalue(), fmt == "JPEG"


def _measure(client, log, frame, prompt, *, action_only):
    messages = frame_messages(prompt, frame)
    body = json.dumps(dict(model="Lumine2", messages=messages, max_tokens=512, stream=True,
                           stream_action_slices=True, action_only=action_only)).encode()
    start = time.perf_counter_ns()
    client.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    response = client.getresponse()
    if response.status != 200:
        raise RuntimeError(f"HTTP {response.status}: {response.read().decode()}")
    text = ""
    finish = None
    ttfa = None
    while line := response.readline():
        if not line.startswith(b"data: "):
            continue
        if line.strip() == b"data: [DONE]":
            break
        payload = json.loads(line[6:])
        if "error" in payload:
            raise RuntimeError(payload["error"])
        choice = payload["choices"][0]
        text += choice["delta"].get("content", "")
        finish = choice["finish_reason"]
        if ttfa is None and st.ACTION_START in text:
            action = text.split(st.ACTION_START, 1)[1]
            if st.ACTION_END in action or action.count(st.ACTION_SEP) >= 2:
                ttfa = (time.perf_counter_ns() - start) / 1e6
    total = (time.perf_counter_ns() - start) / 1e6
    response.read()
    validate_action_reply(text)
    if ttfa is None or finish != "stop":
        raise RuntimeError(f"Missing complete SSE action ({finish!r}): {text}")
    event = next((e for line in log if (e := json.loads(line)).get("event") == "request"), None)
    if event is None:
        raise RuntimeError("Missing request event in the server log")
    tokens = event["generated_token_ids"]
    thought = tokens[1:tokens.index(st.THOUGHT_END_ID)] if tokens[0] == st.THOUGHT_START_ID else []
    return dict(ttfa_ms=ttfa, rtt_ms=total, prefill_ms=event["prefill_ms"], decode_ms=event["decode_ms"],
                thought_tokens=len(thought), thought_token_ids=thought, stream_buffered=event["stream_buffered"])


def _summary(rows):
    return dict(samples=rows, p50={name: statistics.median(row[name] for row in rows)
                                   for name in ("ttfa_ms", "rtt_ms", "prefill_ms", "decode_ms")})


def _measure_profile(args, work, profile, cap, samples_path, images, prompt):
    import torch
    from tests.bench_sm86_http import request

    report = {}
    with _server(args, work, profile, cap, samples_path) as (client, log, results_path):
        # Run the same requests in the same order on both workers. Each turn gets
        # its own seed so changing the length of one cannot affect the next turn.
        long_prompt = prompt + "\nIn your thought, describe the scene, possible routes and risks in detail, then plan the next five steps before sending an action."
        for (_, height), frames in images.items():
            thought = []
            for i in range(args.requests):
                request(client, "/reset", {})
                row = _measure(client, log, _encode(frames[i % len(frames)]), long_prompt, action_only=False)
                if not row["thought_tokens"] or (cap and row["thought_tokens"] > cap):
                    raise RuntimeError(f"Unexpected thought length: {row['thought_tokens']} (cap {cap})")
                thought.append(row)
            report[f"{height}p"] = {"thought_sse": _summary(thought)}

        for (_, height), frames in images.items():
            measurements = report[f"{height}p"]
            request(client, "/reset", {})
            measurements["action_sse"] = _summary([
                _measure(client, log, _encode(frames[i % len(frames)]), prompt, action_only=True)
                for i in range(args.requests)
            ])
            # Use the same anchor, pixels, seed and action-only context on both
            # workers. The cap has no effect during these action-only requests.
            pairs = []
            for i in range(args.requests):
                base = frames[i % len(frames)]
                red, green, blue = base.split()
                perturbed = Image.merge("RGB", (red.point(lambda v: v + 1 if v < 255 else v - 1), green, blue))
                request(client, "/reset", {})
                _measure(client, log, _encode(base, "PNG"), prompt, action_only=True)
                before = request(client, "/health")[0]["vision_cache_stats"]
                row = _measure(client, log, _encode(perturbed, "PNG"), prompt, action_only=True)
                after = request(client, "/health")[0]["vision_cache_stats"]
                row["perceptual_hits"] = after["perceptual_hits"] - before["perceptual_hits"]
                row["vision_misses"] = after["vision_misses"] - before["vision_misses"]
                if (row["perceptual_hits"], row["vision_misses"]) != ((1, 0) if cap else (0, 1)):
                    raise RuntimeError(f"Unexpected cache result (cap {cap}): {row}")
                pairs.append(row)
            measurements["cache_pair_sse"] = _summary(pairs)
        report["health"] = _check_health(request(client, "/health")[0], profile, cap)
        results = torch.load(results_path, weights_only=True)
        report["memory"] = results["memory"]
    return report, results["quality"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    add_frame_source_args(parser)
    parser.add_argument("--model-path", type=Path, default=config.get_str("MODEL_PATH"))
    parser.add_argument("--system-prompt-file", type=Path)
    parser.add_argument("--max-frames", type=int, default=32, help="Calibration frame limit")
    parser.add_argument("--quality-frames", type=int, default=4, help="Number of frames for per-logit comparison")
    parser.add_argument("--alpha", type=float, default=config.get_float("SMOOTHQUANT_ALPHA"))
    parser.add_argument("--scales-output", type=Path, default=Path("smoothquant_scales.pt"))
    parser.add_argument("--output", type=Path, default=Path("sm86_phase3.json"))
    parser.add_argument("--requests", type=int, default=4, help="Samples per resolution and scenario")
    parser.add_argument("--port", type=int, default=8506)
    parser.add_argument("--startup-timeout", type=int, default=900)
    args = parser.parse_args(argv)
    if args.model_path is None or min(args.requests, args.max_frames, args.quality_frames) < 1:
        parser.error("a model path and positive frame/request counts are required")
    if not 0 <= args.alpha <= 1:
        parser.error("--alpha must be in [0, 1]")

    import torch
    import torch.nn.functional as F

    if (not torch.cuda.is_available() or torch.version.hip is not None
            or torch.cuda.get_device_capability() != (8, 6)):
        parser.error("this benchmark requires an NVIDIA SM86 GPU")
    source_args = {name: getattr(args, name) for name in ("frames_dir", "execution_jsonl", "synthetic_frames")}
    raw = list(iter_frames(**source_args, max_frames=args.max_frames + args.quality_frames))
    if not raw:
        parser.error("no frames found")
    held_out = raw[args.max_frames:]
    quality_frames = held_out or raw[-args.quality_frames:]
    prompt = (args.system_prompt_file.read_text(encoding="utf-8")
              if args.system_prompt_file else DEFAULT_PROMPT)
    command = [sys.executable, "-m", "sash.calibrate_smoothquant", "--model-path", str(args.model_path),
               "--output", str(args.scales_output), "--alpha", str(args.alpha), "--max-frames", str(args.max_frames)]
    for name, value in source_args.items():
        if value is not None:
            command.extend(["--" + name.replace("_", "-"), str(value)])
    if args.system_prompt_file:
        command.extend(["--system-prompt-file", str(args.system_prompt_file)])
    subprocess.run(command, check=True, stdout=sys.stderr)

    images = {}
    for size in RESOLUTIONS:
        frames = []
        for image, _ in quality_frames:
            with Image.open(io.BytesIO(image)) as source:
                frames.append(source.convert("RGB").resize(size, Image.Resampling.LANCZOS))
        images[size] = frames
    report = dict(gpu=torch.cuda.get_device_name(), calibration=str(args.scales_output.resolve()),
                  calibration_frames=min(len(raw), args.max_frames), alpha=args.alpha, seed=SEED,
                  frame_source=next(key for key, value in source_args.items() if value is not None),
                  quality_held_out=bool(held_out), profiles={})
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        samples_path = work / "samples.pt"
        no_samples_path = work / "no-samples.pt"
        torch.save((prompt, [_encode(frame) for frames in images.values() for frame in frames]), samples_path)
        torch.save((prompt, []), no_samples_path)
        quality = {}
        for profile in ("bf16", "int8_sq"):
            capped, quality[profile] = _measure_profile(args, work, profile, 96, samples_path, images, prompt)
            uncapped, _ = _measure_profile(args, work, profile, 0, no_samples_path, images, prompt)
            for _, height in RESOLUTIONS:
                key = f"{height}p"
                a, b = capped[key]["thought_sse"], uncapped[key]["thought_sse"]
                thought_pairs = list(zip(a["samples"], b["samples"], strict=True))
                capped[key]["thought_rtt_saved_ms_p50"] = statistics.median(
                    baseline["rtt_ms"] - measured["rtt_ms"] for measured, baseline in thought_pairs)
                capped[key]["thought_cap_effects"] = sum(
                    measured["thought_tokens"] == 96 < baseline["thought_tokens"]
                    and measured["thought_token_ids"] == baseline["thought_token_ids"][:96]
                    for measured, baseline in thought_pairs)
                fresh = uncapped[key]["cache_pair_sse"]
                perceptual = capped[key]["cache_pair_sse"]
                capped[key]["vision_cache_prefill_saved_ms_p50"] = statistics.median(
                    baseline["prefill_ms"] - measured["prefill_ms"] for measured, baseline in
                    zip(perceptual["samples"], fresh["samples"], strict=True))
            report["profiles"][profile] = {"cap_96": capped, "cap_0": uncapped}

    compared = []
    for i, ((a, reply_a), (b, reply_b)) in enumerate(zip(quality["bf16"], quality["int8_sq"], strict=True)):
        compared.append(dict(sample=i, height=RESOLUTIONS[i // len(quality_frames)][1],
                             cosine=F.cosine_similarity(a, b, dim=0).item(),
                             top_token_agreement=bool(a.argmax() == b.argmax()),
                             action_agreement=parse_output(reply_a.removesuffix(st.IM_END))
                                              == parse_output(reply_b.removesuffix(st.IM_END))))
    report["quality"] = dict(samples=compared, median_logit_cosine=statistics.median(r["cosine"] for r in compared),
                             action_agreement_rate=statistics.mean(r["action_agreement"] for r in compared))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Report written to {args.output}", file=sys.stderr)


if __name__ == "__main__":
    main()
