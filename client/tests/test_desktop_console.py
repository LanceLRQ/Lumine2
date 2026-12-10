"""Exercise desktop routes over HTTP and verify the launcher listener when available."""

import http.client
from io import BytesIO
import json
from pathlib import Path
import socket
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from lumine2_client.desktop.controller import DesktopController, visible_processes
from lumine2_client.desktop.web_server import ConsoleHandler, ConsoleServer


class FakeSession:
    def __init__(self):
        self.stop_event = threading.Event()
        self.state = {"status": "starting"}

    def subscribe(self, callback):
        self.callback = callback
        return lambda: None

    def snapshot(self):
        return self.state.copy()

    def publish(self, **fields):
        self.state.update(fields)
        self.callback(self.snapshot())

    def pause(self):
        self.publish(status="paused")

    def resume(self):
        self.publish(status="running")

    def stop(self):
        self.stop_event.set()

    def update_instruction(self, instruction, mode="reset_context"):
        self.publish(instruction=instruction, mode=mode)


class InProcessListener:
    def __init__(self, address, handler):
        self.server_address = address
        self.handler = handler

    def serve_forever(self, _):
        pass

    def shutdown(self):
        pass

    server_close = shutdown


class ConsoleTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enter_temp())
        self.started = threading.Event()
        self.release = threading.Event()

        def run(argv, *, controller):
            self.argv = argv
            controller.publish(status="running", first_slice_latency_ms=45)
            self.started.set()
            self.release.wait(4)

        self.app = DesktopController(root=self.root, session_factory=FakeSession, runner=run)
        self.server = ConsoleServer(self.app, "127.0.0.1", 8787)
        listener = patch("lumine2_client.desktop.web_server.ThreadingHTTPServer", InProcessListener)
        ip = patch("lumine2_client.desktop.web_server.local_ip", return_value="192.0.2.1")
        listener.start()
        ip.start()
        self.addCleanup(listener.stop)
        self.addCleanup(ip.stop)
        self.server.start()
        self.addCleanup(self.server.close)
        self.addCleanup(self.release.set)

    def enter_temp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        return temp.name

    def connect(self):
        conn = http.client.HTTPConnection("127.0.0.1", self.server.port, timeout=3)
        conn.sock, server_sock = socket.socketpair()
        conn.sock.settimeout(3)
        listener = self.server.httpd
        request = SimpleNamespace(makefile=server_sock.makefile, sendall=server_sock.sendall,
                                  getsockname=lambda: ("127.0.0.1", self.server.port))

        def serve():
            with server_sock:
                listener.handler(request, ("127.0.0.1", 12345), listener)

        threading.Thread(target=serve, daemon=True).start()
        return conn

    def request(self, path, body=None, headers=None):
        conn = self.connect()
        packets = []
        with patch.object(conn, "send", packets.append):
            conn.request("POST" if body is not None else "GET", path,
                         json.dumps(body) if body is not None else None,
                         {"Content-Type": "application/json", **(headers or {})})
        # An early rejection can close the peer before separate writes for headers and body.
        conn.sock.sendall(b"".join(packets))
        resp = conn.getresponse()
        data = resp.read()
        conn.close()
        return resp.status, json.loads(data) if "application/json" in resp.headers.get("Content-Type", "") else data

    def test_index_state_sse_and_processes(self):
        self.assertIn("控制台".encode(), self.request("/")[1])
        state = self.request("/api/state")[1]
        self.assertEqual(state["settings"]["frame_size"], "dynamic")
        self.assertTrue(state["settings"]["stream_actions"])
        self.assertEqual(state["settings"]["user_mouse_pause_ms"], 750)
        self.assertFalse(state["network"]["lan_enabled"])
        self.assertIsInstance(self.request("/api/processes")[1]["processes"], list)
        conn = self.connect()
        self.addCleanup(conn.close)
        conn.request("GET", "/api/events")
        resp = conn.getresponse()
        self.assertEqual(resp.getheader("Content-Type"), "text/event-stream")
        self.assertEqual(json.loads(resp.readline().removeprefix(b"data: "))["status"], "stopped")
        resp.readline()
        self.request("/api/session/start", {})
        self.assertIn(json.loads(resp.readline().removeprefix(b"data: "))["status"], ("starting", "running"))
        resp.close()

    def test_session_exclusion_updates_and_controls(self):
        self.assertEqual(self.request("/api/session/start", {"instruction": "探索地图"})[0], 200)
        self.assertTrue(self.started.wait(1))
        self.assertIn("--stream-actions", self.argv)
        self.assertIn("--no-execution-log", self.argv)
        self.assertNotIn("--execution-data-path", self.argv)
        self.assertEqual(self.argv[self.argv.index("--instruction") + 1], "探索地图")
        self.assertEqual(self.request("/api/server/reset", {})[0], 409)
        self.assertEqual(self.request("/api/session/start", {})[0], 409)
        self.assertEqual(self.request("/api/session/pause", {})[1]["status"], "paused")
        self.assertEqual(self.request("/api/session/resume", {})[1]["status"], "running")
        self.assertEqual(self.request("/api/session/instruction", {"instruction": "向右", "mode": "nudge"})[1]["instruction"], "向右")
        self.assertEqual(self.request("/api/session/stop", {})[1]["status"], "stopping")
        self.assertEqual(self.request("/api/session/start", {})[0], 409)
        self.assertEqual(self.request("/api/session/instruction", {"instruction": " "})[0], 400)

    def test_execution_log_toggle_and_noop_writers(self):
        from lumine2_client.cli import parse_args
        from lumine2_client.model.client import ModelClient
        from lumine2_client.step_log import StepLogger

        state = self.request("/api/state")[1]
        self.assertFalse(state["settings"]["execution_log"])
        self.assertEqual(self.request("/api/session/start", {"execution_log": True})[0], 200)
        self.assertTrue(self.started.wait(1))
        self.assertIn("--execution-data-path", self.argv)
        self.assertNotIn("--no-execution-log", self.argv)
        self.assertTrue(self.request("/api/state")[1]["log_path"].endswith(".jsonl"))
        self.assertTrue(parse_args(["--no-execution-log"]).no_execution_log)
        self.assertFalse(parse_args([]).no_execution_log)

        logger = StepLogger(None, console_enabled=False)
        logger.submit({"action_status": "executed", "processed_frame": "x" * 1024}, 1, 0)
        logger.close()

        client = ModelClient("http://127.0.0.1:8000/v1/chat/completions", "lumine2")
        payload = {"reasoning": True, "force_thinking_steps": 120, "action_window_frames": 120,
                   "max_len": 32768, "reasoning_history_rounds": 15}
        fake_resp = SimpleNamespace(raise_for_status=lambda: None, json=lambda: payload)
        with patch.object(client, "_request", return_value=fake_resp):
            cfg = client.check_server_config(log_path=None)
        self.assertEqual(cfg["max_len"], 32768)
        self.assertFalse((self.root / "execution_data").exists())

    def test_settings_persist_and_listener_switches(self):
        self.assertEqual(self.request("/api/settings", {"lan_enabled": True, "hud_enabled": False})[0], 200)
        self.assertEqual(self.server.httpd.server_address[0], "0.0.0.0")
        self.assertIn("#", self.request("/api/state")[1]["network"]["share_url"])
        self.assertEqual(self.request("/api/settings", {"lan_enabled": False})[0], 200)
        self.assertEqual(self.server.httpd.server_address[0], "127.0.0.1")
        self.assertFalse(DesktopController(root=self.root).snapshot()["settings"]["hud_enabled"])

    def test_routes_reject_foreign_hosts_and_cross_site_requests(self):
        self.assertEqual(self.request("/api/state", headers={"Host": "attacker.invalid"})[0], 403)
        self.assertEqual(self.request("/api/settings", {"hud_enabled": False},
                                      {"Origin": "https://other.invalid"})[0], 403)
        self.assertEqual(self.request("/api/session/start", {}, {"Content-Type": "text/plain"})[0], 415)
        self.assertEqual(self.request("/api/access", {"token": "wrong"})[0], 403)
        self.assertEqual(self.request("/api/settings", {"hud_enabled": "no"})[0], 400)

    def test_health_and_reset_use_selected_endpoint(self):
        with patch.object(self.app, "model_request", return_value={"gpu": "mock GPU"}) as probe:
            self.assertEqual(self.request("/api/server/health", {"server_url": "http://localhost:1234"})[1]["gpu"], "mock GPU")
            probe.assert_called_with("health", "http://localhost:1234")
            self.assertEqual(self.request("/api/server/reset", {"server_url": "http://localhost:1234"})[0], 200)
            probe.assert_called_with("reset", "http://localhost:1234")

    def test_prompt_preview_route(self):
        status, data = self.request("/api/prompt?game=genshin_impact_cn&mode=instant&instruction=Explore")
        self.assertEqual(status, 200)
        self.assertEqual(data["game"], "genshin_impact_cn")
        self.assertEqual(data["mode"], "instant")
        self.assertEqual(data["language"], "zh")
        self.assertIn("Explore", data["content"])
        self.assertGreater(data["char_count"], 100)

        status_r, data_r = self.request("/api/prompt?game=genshin_impact_en&mode=reasoning")
        self.assertEqual(status_r, 200)
        self.assertEqual(data_r["language"], "en")
        self.assertTrue(data_r["mode_file"].endswith("reasoning.en.txt"))

        self.assertEqual(self.request("/api/prompt?game=genshin_impact_cn&mode=invalid")[0], 400)
        self.assertEqual(self.request("/api/prompt?game=../secret&mode=instant")[0], 400)
        self.assertEqual(self.request("/api/prompt?game=missing_game&mode=instant")[0], 404)


class RequestBoundaryTests(unittest.TestCase):
    """Exercise handler authorization as a remote peer without exposing a network port."""
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.app = DesktopController(root=Path(temp.name))
        self.console = ConsoleServer(self.app, "0.0.0.0", 8787)
        self.listener = SimpleNamespace(console=self.console, retired=threading.Event())

    def request(self, path, *, data=None, cookie=None, peer="192.0.2.20", stop_after_event=False):
        payload = json.dumps(data).encode() if data is not None else b""
        headers = [f"{'POST' if data is not None else 'GET'} {path} HTTP/1.0", "Host: 192.0.2.1:8787",
                   "Content-Type: application/json", f"Content-Length: {len(payload)}"]
        if cookie:
            headers.append("Cookie: " + cookie)
        wire = BytesIO(("\r\n".join(headers) + "\r\n\r\n").encode() + payload)
        result = bytearray()

        def sendall(chunk):
            result.extend(chunk)
            if stop_after_event and chunk.startswith(b"data: "):
                self.listener.retired.set()

        sock = SimpleNamespace(makefile=lambda *args: wire, sendall=sendall,
                               getsockname=lambda: ("192.0.2.1", 8787))
        ConsoleHandler(sock, (peer, 12345), self.listener)
        head, body = bytes(result).split(b"\r\n\r\n", 1)
        return int(head.split()[1]), head, body

    def test_remote_exchange_cookie_and_local_only_actions(self):
        self.assertEqual(self.request("/api/state")[0], 403)
        status, headers, _ = self.request("/api/access", data={"token": self.console.token})
        self.assertEqual(status, 200)
        self.assertIn(b"HttpOnly; SameSite=Strict", headers)
        cookie = "lumine_console=" + self.console.token
        status, _, body = self.request("/api/state", cookie=cookie)
        self.assertEqual(status, 200)
        self.assertNotIn(self.console.token.encode(), body)
        self.assertEqual(self.request("/api/elevate", data={}, cookie=cookie)[0], 403)
        self.assertEqual(self.request("/api/settings", data={"lan_enabled": False}, cookie=cookie)[0], 403)
        self.assertEqual(self.request("/api/settings", data={"hud_enabled": False}, cookie=cookie)[0], 200)
        self.assertFalse(self.app.settings["hud_enabled"])
        self.assertEqual(self.request("/api/events")[0], 403)
        status, _, event = self.request("/api/events", cookie=cookie, stop_after_event=True)
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(event.removeprefix(b"data: "))["status"], "stopped")

    def test_running_session_owns_reset_until_worker_finishes(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)
        def run(argv, *, controller):
            controller.publish(status="running", game_window=42, thought="向前走")
            entered.set()
            release.wait(3)
        self.app.runner = run
        self.app.session_factory = FakeSession
        cookie = "lumine_console=" + self.console.token
        self.assertEqual(self.request("/api/session/start", data={}, cookie=cookie)[0], 200)
        self.assertTrue(entered.wait(1))
        for command, status in (("pause", "paused"), ("resume", "running"), ("stop", "stopping")):
            code, _, body = self.request("/api/session/" + command, data={}, cookie=cookie)
            self.assertEqual(code, 200)
            self.assertEqual(json.loads(body)["status"], status)
        self.assertEqual(self.request("/api/server/reset", data={}, cookie=cookie)[0], 409)
        release.set()
        self.app.worker.join(1)
        self.assertFalse(self.app.snapshot()["active"])


class ListenerIntegrationTests(unittest.TestCase):
    def test_loopback_listener_serves_state(self):
        with tempfile.TemporaryDirectory() as root:
            console = ConsoleServer(DesktopController(root=root), "127.0.0.1", 0)
            try:
                console.start()
            except PermissionError as exc:
                self.skipTest(f"The runner cannot bind a local TCP listener: {exc}")
            try:
                conn = http.client.HTTPConnection("127.0.0.1", console.port, timeout=2)
                conn.request("GET", "/api/state")
                response = conn.getresponse()
                self.assertEqual(200, response.status)
                self.assertEqual("stopped", json.loads(response.read())["status"])
                conn.close()
            finally:
                console.close()


class WindowsIntegrationTests(unittest.TestCase):
    def test_visible_games_sort_first_and_token_handles_close(self):
        names = {1: "Notes.exe", 2: "YuanShen.exe", 3: "Hidden.exe"}
        gui = SimpleNamespace(EnumWindows=lambda callback, ctx: [callback(hwnd, ctx) for hwnd in names],
                              IsWindowVisible=lambda hwnd: hwnd != 3, GetWindowText=lambda hwnd: names[hwnd])
        opened = []
        def open_handle(number):
            handle = SimpleNamespace(pid=number, close=Mock())
            opened.append(handle)
            return handle
        libs = {
            "psutil": SimpleNamespace(Process=lambda pid: SimpleNamespace(name=lambda: names[pid]),
                                      AccessDenied=PermissionError, NoSuchProcess=ProcessLookupError),
            "pywintypes": SimpleNamespace(error=OSError),
            "win32api": SimpleNamespace(OpenProcess=lambda access, inherit, pid: open_handle(pid)),
            "win32gui": gui,
            "win32process": SimpleNamespace(GetWindowThreadProcessId=lambda hwnd: (0, hwnd)),
            "win32security": SimpleNamespace(OpenProcessToken=lambda process, access: open_handle(process.pid),
                                             TokenElevation=20, GetTokenInformation=lambda handle, kind: handle.pid == 2),
        }
        with patch.object(sys, "platform", "win32"), patch.dict(sys.modules, libs):
            processes = visible_processes()
        self.assertEqual([p["process_name"] for p in processes], ["YuanShen.exe", "Notes.exe"])
        self.assertEqual(processes[0], dict(process_name="YuanShen.exe", pid=2, window_title="YuanShen.exe",
                                            is_elevated=True))
        for handle in opened:
            handle.close.assert_called_once_with()

    def test_no_browser_is_required_and_hud_is_optional_off_windows(self):
        from lumine2_client.desktop import launcher
        from lumine2_client.desktop.win_hud import start_hud
        with patch.object(sys, "platform", "darwin"), patch.object(launcher.webbrowser, "open", side_effect=OSError):
            self.assertIsNone(launcher.open_browser("http://127.0.0.1:8787/"))
            self.assertIsNone(start_hud(None, None))

    def test_launcher_polls_with_timeout_and_closes_on_ctrl_c(self):
        from lumine2_client.desktop import launcher

        wait_timeouts = []

        class FakeEvent:
            def wait(self, timeout=None):
                wait_timeouts.append(timeout)
                if len(wait_timeouts) == 1:
                    return False
                raise KeyboardInterrupt

        fake_console = SimpleNamespace(
            host="127.0.0.1",
            port=8787,
            lan_enabled=False,
            finished=FakeEvent(),
            start=Mock(),
            close=Mock(),
        )
        fake_hud = SimpleNamespace(join=Mock())

        with patch.object(launcher, "DesktopController", return_value=Mock()), \
             patch.object(launcher, "ConsoleServer", return_value=fake_console), \
             patch.object(launcher, "start_hud", return_value=fake_hud):
            launcher.main(["--no-browser", "--port", "0"])

        self.assertEqual(len(wait_timeouts), 2)
        for timeout in wait_timeouts:
            self.assertIsNotNone(timeout)
            self.assertGreater(timeout, 0)
            self.assertLessEqual(timeout, 0.5)
        fake_console.close.assert_called_once_with()
        fake_hud.join.assert_called_once_with(timeout=2)


if __name__ == "__main__":
    unittest.main()
