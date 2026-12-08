"""Model client for an already-running Lumine model server.

  Set MODEL_API_URL or MODEL_BASE_URL to connect to the server; there is no
  lifecycle management. Sampling (temperature, top-p) is configured on the
  server and is not sent by this client.

Configuration:
  MODEL_NAME                  model name in requests (default: Lumine2)
  MODEL_API_KEY               bearer token (optional for local servers)
  MODEL_MAX_TOKENS            default 512
  MODEL_TIMEOUT               request timeout seconds (default 60.0)

Usage:
  with make_model_client() as client:
      content = client.complete(messages)
"""

from ipaddress import IPv6Address, ip_address
import json
import logging
import os
import threading
import uuid
from datetime import datetime
from pathlib import Path
from time import perf_counter, time as wall_time
from urllib.parse import urlsplit

import orjson
import requests

from lumine2_client.model.action_protocol import IncrementalActionParser
from lumine2_client.paths import CLIENT_ROOT

_DOTENV_LOADED = False

DEFAULT_BASE_URL = "http://localhost:8000"
DEFAULT_MODEL    = "Lumine2"
_COMPLETION_PATH = "/chat/completions"
# The server's /health "reasoning" flag (start.sh --reasoning / --no-reasoning)
# selects the evaluation mode, and each mode has its own prompt ending in
# prompts/modes/:
#   true  -> reasoning: Adaptive Thinking with sparse reasoning history
#   false -> instant:   actions only, a plain sliding window of frames
MODES = {True: "reasoning", False: "instant"}


def make_model_client(*, endpoint=None):
    """Return a context manager that yields a ready ModelClient."""
    _load_dotenv()
    if endpoint is None:
        endpoint = _getenv("MODEL_API_URL", "MODEL_BASE_URL", default=DEFAULT_BASE_URL)
    return ModelClient(
        api_url=endpoint,
        model=_getenv("MODEL_NAME", default=DEFAULT_MODEL),
        api_key=_getenv("MODEL_API_KEY"),
        max_tokens=int(_getenv("MODEL_MAX_TOKENS", default="512")),
        timeout=float(_getenv("MODEL_TIMEOUT", default="60.0")),
    )



class ModelClient:
    """Thin OpenAI-compatible /v1/chat/completions client."""

    def __init__(self, api_url, model, api_key=None, max_tokens=512, timeout=60.0):
        self.api_url = normalize_endpoint(api_url)
        self.model = model
        self.api_key = api_key
        endpoint = urlsplit(self.api_url)
        if api_key and endpoint.scheme == "http" and not _is_loopback(endpoint.hostname):
            logging.getLogger(__name__).warning(
                "MODEL_API_KEY will be sent over unencrypted HTTP to a non-loopback host. Use HTTPS to protect it."
            )
        self.max_tokens = max_tokens
        self.timeout = timeout
        self._session = requests.Session()
        self._session_lock = threading.Lock()
        self._active_requests = 0
        self._closing = False
        self.server_reasoning = None
        self.server_action_slice_streaming = None
        self.last_reasoning_context = None
        self.last_request_timing = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        """Close now, or let the last in-flight request close its own session."""
        with self._session_lock:
            if self._closing:
                return
            self._closing = True
            if self._active_requests == 0:
                self._session.close()

    def _request(self, method, url, *, consume=None, **kwargs):
        # StopController may abandon its wait while requests is still blocked.
        # Never close or reuse that session until the worker has returned.
        with self._session_lock:
            if self._closing:
                raise RuntimeError("Model client is closed")
            self._active_requests += 1
        try:
            response = getattr(self._session, method)(url, allow_redirects=False, **kwargs)
            try:
                if 300 <= response.status_code < 400:
                    raise requests.HTTPError(
                        f"Model API returned HTTP {response.status_code}. Redirects are disabled. Use the final endpoint URL.",
                        response=response,
                    )
                return response if consume is None else consume(response)
            finally:
                if consume is not None:
                    response.close()
        finally:
            with self._session_lock:
                self._active_requests -= 1
                if self._closing and self._active_requests == 0:
                    self._session.close()

    @property
    def mode(self):
        """Evaluation mode chosen by the server, set by check_server_config()."""
        return MODES.get(self.server_reasoning)

    @property
    def reasoning_history(self):
        return self.server_reasoning is True

    def _service_route(self, suffix):
        parts = urlsplit(self.api_url)
        if not parts.path.endswith(_COMPLETION_PATH):
            raise ValueError("Model API URL must end with /chat/completions")
        mount = parts.path.removesuffix(_COMPLETION_PATH).removesuffix("/v1")
        return parts._replace(path=mount + suffix).geturl()

    def _authorization(self):
        return {"Authorization": f"Bearer {self.api_key}"} if self.api_key else {}

    def check_server_config(self, *, log_path=None):
        """Validate server-owned context policy, select the mode, and log it."""
        health_url = self._service_route("/health")
        try:
            response = self._request("get", health_url, headers=self._authorization(), timeout=self.timeout)
            response.raise_for_status()
            health = response.json()
        except (requests.RequestException, ValueError) as exc:
            raise RuntimeError(f"Cannot read model server configuration at {health_url}: {exc}") from exc

        if not isinstance(health, dict):
            raise RuntimeError("Server /health must return a JSON object")
        reasoning = health.get("reasoning")
        if type(reasoning) is not bool:
            raise RuntimeError("Server /health must expose a boolean \"reasoning\" "
                               "(start the server with --reasoning or --no-reasoning)")
        mode = MODES[reasoning]
        required = ["reasoning", "force_thinking_steps", "action_window_frames", "max_len"]
        if reasoning:
            required.append("reasoning_history_rounds")
        missing = [key for key in required if key not in health]
        if missing:
            raise RuntimeError(f"Server /health must expose {', '.join(missing)} in {mode} mode")
        config = {key: health[key] for key in required}
        if type(config["force_thinking_steps"]) is not int:
            raise RuntimeError("Server /health must expose integer force_thinking_steps")
        if reasoning:
            rounds = config["reasoning_history_rounds"]
            if type(rounds) is not int or rounds < 0:
                raise RuntimeError("Server /health must expose reasoning_history_rounds >= 0")
        sampling_keys = ["action_temperature", "action_top_p"]
        if reasoning:
            sampling_keys = ["reasoning_temperature", "reasoning_top_p", *sampling_keys]
        for key in sampling_keys:
            if key in health:
                config[key] = health[key]
        print(f"Model server configuration ({mode} mode): "
              + json.dumps(config, ensure_ascii=False), flush=True)

        if log_path is not None:
            config_path = Path(str(log_path) + ".server.jsonl")
            config_path.parent.mkdir(parents=True, exist_ok=True)
            record = {
                "timestamp": datetime.now().astimezone().isoformat(timespec="milliseconds"),
                "api_url": self.api_url,
                "mode": mode,
                "reasoning": reasoning,
                "server_config": config,
            }
            with config_path.open("a", encoding="utf-8") as fout:
                fout.write(json.dumps(record, ensure_ascii=False) + "\n")
        self.server_reasoning = reasoning
        self.server_action_slice_streaming = health.get("action_slice_streaming_supported") is True
        return config

    def reset(self) -> None:
        """Call POST /reset on the server to clear KV cache and history."""
        self.last_reasoning_context = None
        self.last_request_timing = None
        reset_url = self._service_route("/reset")
        try:
            self._request("post", reset_url, headers=self._authorization(), timeout=10).raise_for_status()
        except requests.RequestException as exc:
            raise RuntimeError(f"Server reset failed: {exc}") from exc


    def complete(self, messages: list, model=None, *, observation_index=None) -> str:
        return self._complete(messages, model, observation_index)

    def complete_stream(self, messages: list, model=None, *, observation_index=None, on_delta=None) -> str:
        """Stream action slices when supported and preserve the usual complete reply."""
        if self.server_action_slice_streaming is not False:
            try:
                return self._complete(messages, model, observation_index, stream=True, on_delta=on_delta)
            except RuntimeError as exc:
                cause = exc.__cause__
                if not isinstance(cause, requests.HTTPError) or cause.response.status_code not in {400, 422, 501}:
                    raise
                detail = cause.response.text.casefold()
                if "stream" not in detail or not any(word in detail for word in (
                    "unsupported", "not supported", "unknown", "unexpected", "extra", "not implemented",
                )):
                    raise
                self.server_action_slice_streaming = False
        return self._complete(messages, model, observation_index, stream=False, on_delta=on_delta)

    def _complete(self, messages, model, observation_index, *, stream=None, on_delta=None):
        self.last_reasoning_context = None
        self.last_request_timing = None
        payload = {
            "model": model or self.model,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "stream": bool(stream),
        }
        if stream:
            payload["stream_action_slices"] = True
        headers = {"Content-Type": "application/json", **self._authorization()}
        if stream:
            headers["Accept"] = "text/event-stream, application/json"
        if self.reasoning_history:
            payload["include_reasoning_context"] = True
            if observation_index is not None:
                # The server keeps this field in its history, so logged
                # reasoning rounds can be matched to locally saved frames.
                payload["messages"] = [dict(message) for message in messages]
                payload["messages"][-1]["observation_index"] = observation_index
        else:
            # Instant mode: the server forces <|action_start|> and masks all
            # thought markers (action_only_v1), so replies are actions only.
            payload["action_only"] = True
        encode_started = perf_counter()
        encoded_payload = orjson.dumps(payload)
        encode_ms = (perf_counter() - encode_started) * 1000
        request_id = uuid.uuid4().hex
        headers["X-Evaluation-Request-Id"] = request_id
        timing = {
            "request_id": request_id,
            "request_bytes": len(encoded_payload),
            "request_json_encode_ms": encode_ms,
            "request_started_at_unix": wall_time(),
            "request_started_monotonic": perf_counter(),
        }
        tracker = IncrementalActionParser() if stream is not None else None
        streamed = False

        def emit_delta(delta):
            nonlocal tracker
            if tracker is not None:
                arrived = timing.get("response_received_monotonic") or perf_counter()
                try:
                    first_slice = bool(tracker.feed(delta))
                except ValueError:
                    tracker = None  # Inference validates the full model output.
                    first_slice = False
                if first_slice:
                    timing.update(first_slice_received_monotonic=arrived,
                                  first_slice_ms=(arrived - timing["request_started_monotonic"]) * 1000)
                    self.last_request_timing = dict(timing)
                    tracker = None
            if on_delta is not None:
                on_delta(delta)

        def read_response(response):
            nonlocal streamed
            if stream and response.status_code >= 400:
                # Preserve the error body before the streamed response closes.
                _ = response.content
            response.raise_for_status()
            server_timing = response.headers.get("X-Evaluation-Timing")
            if isinstance(server_timing, str):
                try:
                    parsed_timing = orjson.loads(server_timing)
                    if isinstance(parsed_timing, dict):
                        timing["server_timing"] = parsed_timing
                except ValueError:
                    pass  # Diagnostic headers must not break inference.
            if stream and response.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() == "text/event-stream":
                streamed = True
                return self._read_sse(response, timing, emit_delta)
            content = response.content
            timing["response_bytes"] = len(content)
            decode_started = perf_counter()
            body = orjson.loads(content)
            timing["response_json_decode_ms"] = (perf_counter() - decode_started) * 1000
            return body

        request = dict(data=encoded_payload, headers=headers, timeout=self.timeout)
        # Publish immutable snapshots so StopController teardown never races dict mutation.
        self.last_request_timing = dict(timing)
        try:
            if stream:
                body = self._request("post", self.api_url, stream=True, consume=read_response, **request)
            else:
                response = self._request("post", self.api_url, **request)
                timing.update(response_received_at_unix=wall_time(), response_received_monotonic=perf_counter())
                body = read_response(response)
        except requests.HTTPError as exc:
            status = exc.response.status_code
            if 300 <= status < 400:
                raise RuntimeError(str(exc)) from exc
            raise RuntimeError(
                f"Model API HTTP {status}: {exc.response.text[:500]}"
            ) from exc
        except requests.RequestException as exc:
            raise RuntimeError(f"Model API request failed: {exc}") from exc
        finally:
            if "response_received_monotonic" not in timing:
                timing.update(response_received_at_unix=wall_time(), response_received_monotonic=perf_counter())
            self.last_request_timing = dict(timing)

        try:
            content = body["choices"][0]["message"]["content"]
        except (KeyError, IndexError, TypeError) as exc:
            raise RuntimeError(
                f"Unexpected API response: {json.dumps(body)[:500]}"
            ) from exc

        if isinstance(content, list):
            content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip():
            raise RuntimeError("Model API returned an empty message")
        if self.reasoning_history:
            # Images in the sparse reasoning history refer back to the observation log.
            context = body.get("reasoning_context")
            if not isinstance(context, dict) or not isinstance(context.get("history"), list):
                raise RuntimeError("Server must return reasoning_context.history in reasoning mode")
            self.last_reasoning_context = context
        if stream is not None and not streamed:
            emit_delta(content)
        return content

    @staticmethod
    def _event_lines(response):
        # Chunked HTTP yields each server flush. Unchunked HTTP needs short reads
        # so a small first action doesn't wait on the next network packet.
        chunk_size = None if "chunked" in response.headers.get("Transfer-Encoding", "").lower() else 1
        pending = bytearray()
        for chunk in response.iter_content(chunk_size=chunk_size):
            lines = chunk.split(b"\n")
            pending.extend(lines[0])
            if len(lines) > 1:
                yield bytes(pending)
                yield from lines[1:-1]
                pending = bytearray(lines[-1])

    @staticmethod
    def _read_sse(response, timing, emit_delta):
        deltas, data = [], []
        body = {}
        finished = False
        received_bytes = 0
        for line in ModelClient._event_lines(response):
            received_bytes += len(line) + 1
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                data.append(line[5:].removeprefix(b" "))
            if line or not data:
                continue
            event = b"\n".join(data)
            data.clear()
            if event == b"[DONE]":
                finished = True
                break
            try:
                packet = orjson.loads(event)
            except ValueError as exc:
                raise requests.ConnectionError("Model API returned an invalid SSE event") from exc
            if not isinstance(packet, dict):
                raise requests.ConnectionError("Model API returned an invalid SSE event")
            if "error" in packet:
                error = packet["error"]
                status = error.get("code") if isinstance(error, dict) else None
                if type(status) is int and 400 <= status < 600:
                    failed = requests.Response()
                    failed.status_code = status
                    failed.encoding = "utf-8"
                    failed._content = orjson.dumps(error)
                    raise requests.HTTPError(response=failed)
                raise requests.ConnectionError(f"Model API stream error: {error}")
            if isinstance(packet.get("x_evaluation_timing"), dict):
                timing["server_timing"] = packet["x_evaluation_timing"]
            if "reasoning_context" in packet:
                body["reasoning_context"] = packet["reasoning_context"]
            choices = packet.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                choice = choices[0]
                finished = finished or choice.get("finish_reason") is not None
                change = choice.get("delta")
                delta = change.get("content") if isinstance(change, dict) else None
                if isinstance(delta, str) and delta:
                    deltas.append(delta)
                    emit_delta(delta)
        timing["response_bytes"] = received_bytes
        if not finished:
            raise requests.ConnectionError("Model API stream ended without a completion marker")
        body["choices"] = [{"message": {"content": "".join(deltas)}}]
        return body



def normalize_endpoint(value):
    """Accept a server root, a v1 root, or a canonical or legacy chat endpoint."""
    raw = value.strip()
    parsed = urlsplit(raw)
    if (parsed.scheme not in {"http", "https"} or not parsed.hostname
            or parsed.username is not None or parsed.password is not None
            or any(ch in raw for ch in "?#\\")
            or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in raw)):
        raise ValueError("expected an HTTP or HTTPS server URL without credentials, query or fragment")
    port = parsed.port
    if port is not None and not 1 <= port <= 65535:
        raise ValueError("server port is outside the supported range")
    path = parsed.path.rstrip("/")
    if not path.endswith(_COMPLETION_PATH):
        if not path.endswith("/v1"):
            path += "/v1"
        path += _COMPLETION_PATH
    return parsed._replace(path=path).geturl()


def _is_loopback(hostname):
    if hostname.removesuffix(".") == "localhost":
        return True
    try:
        address = ip_address(hostname)
    except ValueError:
        return False
    if isinstance(address, IPv6Address) and address.ipv4_mapped is not None:
        address = address.ipv4_mapped
    return address.is_loopback


def _getenv(*names, default=None):
    for name in names:
        v = os.environ.get(name)
        if v:
            return v
    return default


def _load_dotenv():
    global _DOTENV_LOADED
    if _DOTENV_LOADED:
        return
    _DOTENV_LOADED = True
    protected = set(os.environ)
    for path in _dotenv_candidates():
        _load_file(path, protected)


def _dotenv_candidates():
    return [CLIENT_ROOT / ".env", Path.cwd() / ".env"]


def _load_file(path, protected):
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[7:].lstrip()
        key, sep, val = line.partition("=")
        if not sep:
            continue
        key = key.strip()
        if not key or key in protected:
            continue
        val = val.strip()
        if len(val) >= 2 and val[0] == val[-1] and val[0] in ('"', "'"):
            val = val[1:-1]
        os.environ[key] = val
