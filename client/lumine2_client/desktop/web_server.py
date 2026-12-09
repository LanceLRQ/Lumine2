"""Local desktop HTTP server with opt-in authenticated LAN access."""

from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from ipaddress import ip_address
import json
from pathlib import Path
import secrets
import socket
import threading
from urllib.parse import parse_qs, urlsplit

from .controller import Conflict, elevate, visible_processes

PAGE = Path(__file__).with_name("ui.html")


def local_ip():
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
        try:
            # UDP connect only asks the OS which interface would route this address.
            sock.connect(("192.0.2.1", 9))
            return sock.getsockname()[0]
        except OSError:
            try:
                return next(iter(socket.gethostbyname_ex(socket.gethostname())[2]), "")
            except OSError:
                return ""


class ConsoleServer:
    def __init__(self, controller, host="127.0.0.1", port=8787):
        self.app = controller
        self.host, self.port = host, port
        self.lock = threading.RLock()
        self.httpd = None
        self.finished = threading.Event()
        self.token = secrets.token_urlsafe(24)
        self.lan_ip = ""

    def _listen(self, host):
        lan_ip = local_ip() if host == "0.0.0.0" else host
        server = ThreadingHTTPServer((host, self.port), ConsoleHandler)
        server.console = self
        server.retired = threading.Event()
        self.httpd = server
        self.host, self.port = server.server_address[:2]
        if self.lan_enabled:
            self.lan_ip = lan_ip
        threading.Thread(target=server.serve_forever, args=(0.05,), name="console-http", daemon=True).start()

    def start(self):
        with self.lock:
            self._listen(self.host)

    @property
    def lan_enabled(self):
        return self.host != "localhost" and not ip_address(self.host).is_loopback

    def network(self, local):
        with self.lock:
            url = f"http://{self.lan_ip}:{self.port}/" if self.lan_enabled and self.lan_ip else ""
            return {"can_manage": local, "lan_enabled": self.lan_enabled, "lan_ip": self.lan_ip if url else "",
                    "address": url or f"http://127.0.0.1:{self.port}/",
                    "share_url": f"{url}#{self.token}" if url and local else ""}

    def retire(self):
        server = self.httpd
        if server:
            server.retired.set()
            self.app.changed()
            server.shutdown()
            server.server_close()
            self.httpd = None

    def switch(self, enabled):
        with self.lock:
            if enabled == self.lan_enabled:
                return
            previous = self.host
            self.retire()
            try:
                self._listen("0.0.0.0" if enabled else "127.0.0.1")
            except OSError:
                self._listen(previous)
                raise
            self.token = secrets.token_urlsafe(24)
            self.app.changed()

    def close(self):
        with self.lock:
            self.retire()
            self.finished.set()
        self.app.shutdown()


class ConsoleHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def reply(self, status, data, content_type="application/json", cookie=None):
        payload = data if isinstance(data, bytes) else json.dumps(data, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("X-Frame-Options", "DENY")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'unsafe-inline'; "
                         "script-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        if cookie:
            self.send_header("Set-Cookie", cookie)
        self.end_headers()
        self.wfile.write(payload)

    def allowed(self):
        console = self.server.console
        host = self.headers.get("Host", "")
        try:
            address = urlsplit("//" + host)
            valid = (address.hostname in {"localhost", "127.0.0.1", self.connection.getsockname()[0]}
                     and address.port in (None, console.port) and not address.username and not address.path)
        except ValueError:
            valid = False
        if not valid or self.server.retired.is_set():
            self.reply(403, {"error": "控制台地址无效"})
            return False
        peer = self.client_address[0]
        self.local = ip_address(peer).is_loopback or peer == self.connection.getsockname()[0]
        if self.command == "POST":
            origin = self.headers.get("Origin")
            if ((origin and origin != "http://" + host)
                    or self.headers.get("Sec-Fetch-Site") == "cross-site"):
                self.reply(403, {"error": "请从控制台页面发起操作"})
                return False
        parsed = urlsplit(self.path)
        if self.local or parsed.path in ("/", "/api/access"):
            return True
        cookie = SimpleCookie(self.headers.get("Cookie", "")).get("lumine_console")
        if console.lan_enabled and cookie and secrets.compare_digest(cookie.value.encode(), console.token.encode()):
            return True
        self.reply(403, {"error": "请使用本机控制台提供的局域网访问链接"})
        return False

    def state(self):
        console = self.server.console
        return {**console.app.snapshot(), "network": console.network(self.local)}

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        app = self.server.console.app
        version = -1
        while not self.server.retired.is_set():
            with app.condition:
                changed = app.condition.wait_for(lambda: app.version != version or self.server.retired.is_set(), 12)
                version = app.version
            if self.server.retired.is_set():
                return
            if changed:
                event = json.dumps(self.state(), ensure_ascii=False)
                packet = f"data: {event}\n\n".encode()
            else:
                packet = b": keepalive\n\n"
            self.wfile.write(packet)
            self.wfile.flush()
            # Coalesce rapid input updates into display snapshots without slowing the game.
            self.server.retired.wait(.08)

    def do_GET(self):
        try:
            if not self.allowed():
                return
            parsed = urlsplit(self.path)
            path = parsed.path
            if path == "/":
                self.reply(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            elif path == "/api/state":
                self.reply(200, self.state())
            elif path == "/api/events":
                self.events()
            elif path == "/api/processes":
                self.reply(200, {"processes": visible_processes()})
            elif path == "/api/prompt":
                query = parse_qs(parsed.query)
                game = query.get("game", [""])[0]
                mode = query.get("mode", ["instant"])[0]
                instruction = query.get("instruction", [""])[0]
                self.reply(200, self.server.console.app.prompt_preview(game, mode=mode, instruction=instruction))
            else:
                self.reply(404, {"error": "未知路径"})
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except FileNotFoundError as exc:
            self.reply(404, {"error": str(exc)})
        except ValueError as exc:
            self.reply(400, {"error": str(exc)})
        except (OSError, RuntimeError, ImportError) as exc:
            self.reply(502, {"error": str(exc)})

    def do_POST(self):
        if not self.allowed():
            return
        if self.headers.get_content_type() != "application/json":
            self.reply(415, {"error": "需要 JSON 请求体"})
            return
        console = self.server.console
        app = console.app
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 65536:
                raise ValueError("需要小于 64 KiB 的设置或指令")
            data = json.loads(self.rfile.read(length))
            if not isinstance(data, dict):
                raise ValueError("请求体需要 JSON 对象")
            if self.path == "/api/access":
                token = data.get("token")
                if (not console.lan_enabled or not isinstance(token, str)
                        or not secrets.compare_digest(token.encode(), console.token.encode())):
                    self.reply(403, {"error": "访问链接已失效，请重新复制"})
                    return
                self.reply(200, {"ok": True}, cookie=f"lumine_console={console.token}; Path=/; HttpOnly; SameSite=Strict")
                return
            if self.path == "/api/settings":
                enabled = data.pop("lan_enabled", None)
                if enabled is not None:
                    if not self.local:
                        self.reply(403, {"error": "请在本机修改局域网访问设置"})
                        return
                    if type(enabled) is not bool:
                        raise ValueError("lan_enabled 需要布尔值")
                app.save(data)
                if enabled is not None:
                    console.switch(enabled)
            elif self.path == "/api/session/start":
                app.start(data)
            elif self.path in ("/api/session/stop", "/api/session/pause", "/api/session/resume", "/api/session/instruction"):
                app.control(self.path.rsplit("/", 1)[1], data)
            elif self.path in ("/api/server/health", "/api/server/reset"):
                result = app.server_action(self.path.rsplit("/", 1)[1], data)
                self.reply(200, result)
                return
            elif self.path == "/api/elevate":
                if not self.local:
                    self.reply(403, {"error": "请在本机申请管理员权限"})
                    return
                with app.condition:
                    if app.session or app.resetting:
                        raise Conflict("请先停止会话并等待重置结束")
                    elevate()
                    self.reply(200, {"ok": True})
                    console.finished.set()
                return
            else:
                self.reply(404, {"error": "未知路径"})
                return
            self.reply(200, self.state())
        except Conflict as exc:
            self.reply(409, {"error": str(exc)})
        except (ValueError, UnicodeError) as exc:
            self.reply(400, {"error": str(exc)})
        except (OSError, RuntimeError, ImportError) as exc:
            self.reply(502, {"error": str(exc)})
