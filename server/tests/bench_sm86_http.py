"""Real HTTP benchmark for the single-GPU SM86 Docker image. Run from server/."""
import base64
import http.client
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from PIL import Image


def request(client, path, payload=None, request_id=""):
    body = None if payload is None else json.dumps(payload).encode()
    headers = {"Content-Type": "application/json", "X-Evaluation-Request-Id": request_id}
    start = time.perf_counter_ns()
    client.request("GET" if body is None else "POST", path, body, headers)
    response = client.getresponse()
    raw = response.read()
    elapsed = (time.perf_counter_ns() - start) / 1e6
    if response.status != 200:
        raise RuntimeError(f"{path} returned HTTP {response.status}: {raw.decode()}")
    return json.loads(raw), elapsed


def health(client, stage):
    h, _ = request(client, "/health")
    fields = {key: h[key] for key in (
        "status", "weight_dtype", "pinned_embed_offload", "kv_backend", "unified_decode_graph",
        "strict_no_post_warmup_jit", "post_warmup_jit_compiles", "post_warmup_new_specializations",
    )}
    print(json.dumps({"stage": stage, **fields}), flush=True)
    assert h["status"] == "ok" and h["pinned_embed_offload"] and h["strict_no_post_warmup_jit"]
    assert h["post_warmup_jit_compiles"] == h["post_warmup_new_specializations"] == 0
    assert not h["last_compact_error"], h["last_compact_error"]
    return fields


def benchmark(client, log):
    fields = health(client, "ready")
    for width, height in ((1280, 720), (960, 540)):
        frames = []
        for name in ("corridor.png", "room.png"):
            with Image.open(Path(__file__).parent / "test_data" / "screenshots" / name) as image:
                buf = io.BytesIO()
                image.convert("RGB").resize((width, height), Image.Resampling.LANCZOS).save(buf, "JPEG", quality=85)
            frames.append("data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode())
        for mode, count in (("action", 10), ("reasoning", 5)):
            request(client, "/reset", {})
            saw_thought = False
            for i in range(count):
                rid = f"{mode}-{height}-{i}"
                messages = [
                    {"role": "system", "content": "You are a video game AI agent. Play the game using the action protocol."},
                    {"role": "user", "content": [{"type": "image_url", "image_url": {"url": frames[i % 2]}}]},
                ]
                payload = {"model": "Lumine2", "messages": messages, "max_tokens": 512}
                if mode == "action":
                    payload["action_only"] = True
                reply, wall_ms = request(client, "/v1/chat/completions", payload, rid)
                choice = reply["choices"][0]
                content = choice["message"]["content"]
                assert choice["finish_reason"] == "stop" and "<|action_end|>" in content, content
                if mode == "action":
                    assert reply["decoder_policy"]["reasoning_tokens_generated"] == 0
                if "<|thought_start|>" in content:
                    assert "<|thought_end|>" in content and "<|action_start|>" in content
                    saw_thought = True
                event = next(e for line in log if (e := json.loads(line)).get("request_id") == rid
                             and e["event"] == "request")
                keys = ("prefill_ms", "decode_ms", "decode_steps", "n_generated", "n_image_tok", "started_thinking")
                step_ms = [s["step_ms"] for s in event["phase_decode_timing"]["steps"]]
                print(json.dumps({"res": height, "mode": mode, "i": i, "http_ms": round(wall_ms, 3),
                                  "steps": step_ms, **{k: event[k] for k in keys}, **fields}), flush=True)
            assert mode == "action" or saw_thought
            memory = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True)
            print(json.dumps({"res": height, "mode": mode, "vram_mib": int(memory)}), flush=True)
            health(client, f"after-{mode}-{height}")


def main():
    port = 8506
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=240)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "server.jsonl"
        # Seed the server before model initialization so A/B runs see the same RNG stream.
        args = [sys.executable, "-c", "import runpy, torch; torch.manual_seed(357); "
                "runpy.run_module('sash.server', run_name='__main__')",
                "--host", "127.0.0.1", "--port", str(port), "--reasoning",
                "--force-thinking-steps", "3", "--log-file", str(path)]
        proc = subprocess.Popen(args, env={**os.environ, "STRICT_NO_POST_WARMUP_JIT": "1"}, stdout=sys.stderr)
        try:
            deadline = time.monotonic() + 480
            while time.monotonic() < deadline:
                if proc.poll() is not None:
                    raise RuntimeError(f"Server exited during startup ({proc.returncode})")
                try:
                    request(client, "/health")
                    break
                except ConnectionRefusedError:
                    client.close()
                    time.sleep(1)
            else:
                raise TimeoutError("Server startup")
            with path.open(encoding="utf-8") as log:
                benchmark(client, log)
        finally:
            client.close()
            proc.terminate()
            proc.wait()


if __name__ == "__main__":
    main()
