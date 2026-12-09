"""Own one client session and publish its latest telemetry to the console and HUD."""

from collections import deque
from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
import threading
from urllib.parse import urlsplit

from lumine2_client.model.frame_size import parse_frame_size
from lumine2_client.paths import CLIENT_ROOT, PROMPT_ROOT

DEFAULTS = {
    "server_url": os.environ.get("MODEL_API_URL") or os.environ.get("MODEL_BASE_URL") or "http://127.0.0.1:8000",
    "game": "genshin_impact_cn", "process_name": "YuanShen.exe", "instruction": "推进游戏主线剧情",
    "frame_size": "dynamic", "stream_actions": True, "action_continuity": "adaptive",
    "user_mouse_pause_ms": 750, "hud_enabled": True, "execution_log": False, "start_delay": 5,
}
GAME_PRIORITY = {"yuanshen.exe": 0, "cyberpunk2077.exe": 1, "spider-man2.exe": 2}
STATUS_LABELS = {"stopped": "已停止", "starting": "启动中", "running": "运行中", "paused": "已暂停",
                 "mouse_takeover": "人工接管", "thinking": "思考中", "stopping": "停止中", "error": "出错"}


class Conflict(RuntimeError):
    """A session or server operation is already in progress."""


def is_elevated():
    if sys.platform != "win32":
        return False
    import ctypes
    return bool(ctypes.windll.shell32.IsUserAnAdmin())


def elevate():
    if sys.platform != "win32" or is_elevated():
        raise ValueError("此操作仅适用于未提权的 Windows 控制台")
    import ctypes
    from ctypes import wintypes
    execute = ctypes.windll.shell32.ShellExecuteW
    execute.argtypes = (wintypes.HWND, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.LPCWSTR,
                        wintypes.LPCWSTR, ctypes.c_int)
    execute.restype = ctypes.c_ssize_t
    args = [*sys.orig_argv[1:]]
    if execute(None, "runas", sys.executable, subprocess.list2cmdline(args), os.getcwd(), 1) <= 32:
        raise RuntimeError("管理员启动未获批准或程序无法启动")


def visible_processes():
    windows = []
    if sys.platform == "win32":
        import psutil
        import pywintypes
        import win32api
        import win32gui
        import win32process
        import win32security

        def collect(hwnd, _):
            if not win32gui.IsWindowVisible(hwnd):
                return True
            title = win32gui.GetWindowText(hwnd)
            if not title:
                return True
            _, pid = win32process.GetWindowThreadProcessId(hwnd)
            try:
                name = psutil.Process(pid).name()
            except (psutil.AccessDenied, psutil.NoSuchProcess):
                return True
            elevated = None
            try:
                with closing(win32api.OpenProcess(0x1000, False, pid)) as process:
                    with closing(win32security.OpenProcessToken(process, 8)) as token:
                        elevated = bool(win32security.GetTokenInformation(token, win32security.TokenElevation))
            except pywintypes.error:
                pass
            windows.append(dict(process_name=name, pid=pid, window_title=title, is_elevated=elevated))
            return True

        win32gui.EnumWindows(collect, None)
    elif sys.platform.startswith("linux"):
        from lumine2_client.env.linux_x11 import open_display
        display = open_display()
        if display:
            import psutil
            try:
                for hwnd in display.client_windows():
                    pid = display.window_pid(hwnd)
                    title = display.window_title(hwnd)
                    if pid and title:
                        try:
                            process = psutil.Process(pid)
                            windows.append(dict(process_name=process.name(), pid=pid, window_title=title,
                                                is_elevated=process.uids().effective == 0))
                        except (psutil.AccessDenied, psutil.NoSuchProcess):
                            continue
            finally:
                display.close()
    return sorted(windows, key=lambda row: (GAME_PRIORITY.get(row["process_name"].casefold(), len(GAME_PRIORITY)),
                                             row["process_name"].casefold(), row["pid"]))


class DesktopController:
    def __init__(self, *, root=CLIENT_ROOT, session_factory=None, runner=None):
        self.root = Path(root)
        self.settings_file = self.root / "ui_settings.json"
        self.games = sorted(p.stem for p in (PROMPT_ROOT / "games").glob("*.txt"))
        self.settings = DEFAULTS.copy()
        self.game_defaults = {}
        config_file = self.root / "config.json"
        if config_file.is_file():
            config = json.loads(config_file.read_text(encoding="utf-8-sig"))
            self.game_defaults = {
                name: {"instruction": data.get("instruction", config.get("default_instruction", "")),
                       "process_name": data.get("process_name", "")} for name, data in config.get("games", {}).items()
                if name in self.games
            }
            self.settings.update(self.game_defaults.get(self.settings["game"], {}))
        if self.settings_file.is_file():
            self.settings.update(self.validate(json.loads(self.settings_file.read_text(encoding="utf-8"))))
        self.condition = threading.Condition()
        self.version = 0
        self.session = None
        self.worker = None
        self.session_factory = session_factory
        self.runner = runner
        self.resetting = False
        self.state = {"status": "stopped"}
        self.logs = deque(maxlen=60)
        self.privileged = is_elevated()

    def validate(self, data):
        if not isinstance(data, dict) or set(data) - DEFAULTS.keys():
            raise ValueError("包含未知设置")
        values = data.copy()
        for key, value in data.items():
            if isinstance(DEFAULTS[key], bool):
                if type(value) is not bool:
                    raise ValueError(f"{key} 需要布尔值")
            elif isinstance(DEFAULTS[key], int):
                if type(value) is not int or not 0 <= value <= (60000 if key == "user_mouse_pause_ms" else 600):
                    raise ValueError(f"{key} 超出范围")
            elif not isinstance(value, str) or not value.strip() and key != "process_name":
                raise ValueError(f"{key} 需要有效文本")
            else:
                values[key] = value.strip()
        if "server_url" in values:
            url = urlsplit(values["server_url"])
            if (url.scheme not in ("http", "https") or not url.hostname or url.username is not None
                    or any(c in values["server_url"] for c in "?#\\") or any(c.isspace() for c in values["server_url"])
                    or url.port == 0):
                raise ValueError("服务地址需要完整的 HTTP 或 HTTPS 地址")
        if "game" in values and values["game"] not in self.games:
            raise ValueError("请选择已有游戏提示词")
        if "frame_size" in values and values["frame_size"] != "dynamic":
            parse_frame_size(values["frame_size"])
        if "action_continuity" in values and values["action_continuity"] not in ("adaptive", "off"):
            raise ValueError("未知动作衔接模式")
        return values

    def changed(self, message=None):
        with self.condition:
            if message:
                self.logs.append(f"{datetime.now():%H:%M:%S}  {message}")
            self.version += 1
            self.condition.notify_all()

    def save(self, data):
        values = self.validate(data)
        with self.condition:
            updated = {**self.settings, **values}
            if not values or (updated == self.settings and self.settings_file.exists()):
                return
            with NamedTemporaryFile(dir=self.root, mode="w", encoding="utf-8", delete=False) as temp:
                json.dump(updated, temp, indent=2, ensure_ascii=False)
            try:
                os.replace(temp.name, self.settings_file)
            finally:
                Path(temp.name).unlink(missing_ok=True)
            self.settings = updated
            self.changed()

    def snapshot(self):
        with self.condition:
            state = self.state.copy()
            if self.session is not None:
                # Subscribers run asynchronously. A REST control response reflects the command just applied.
                state.update(self.session.snapshot())
                if self.session.stop_event.is_set():
                    state["status"] = "stopping"
            return {**state, "active": self.session is not None, "settings": self.settings.copy(),
                    "logs": list(self.logs), "games": self.games, "game_defaults": self.game_defaults,
                    "is_elevated": self.privileged, "platform": sys.platform}

    def prompt_preview(self, game, mode="instant", instruction=""):
        if mode not in ("instant", "reasoning"):
            raise ValueError("模式需为 instant 或 reasoning")
        if not isinstance(game, str) or not game or "/" in game or "\\" in game or ".." in game:
            raise ValueError("无效的游戏提示词名称")
        game_path = PROMPT_ROOT / "games" / f"{game}.txt"
        if not game_path.is_file():
            raise FileNotFoundError(f"未找到游戏提示词文件：{game_path.name}")
        game_body = game_path.read_text(encoding="utf-8-sig").rstrip()
        lang_suffix = ".en" if game.endswith(("_en", "-en")) else ""
        mode_path = PROMPT_ROOT / "modes" / f"{mode}{lang_suffix}.txt"
        mode_body = mode_path.read_text(encoding="utf-8-sig").strip() if mode_path.is_file() else ""
        combined = f"{game_body}\n\n{mode_body}" if mode_body else game_body
        if isinstance(instruction, str) and instruction.strip():
            combined = combined.replace("<instruction>", instruction.strip())
        return {
            "game": game,
            "mode": mode,
            "language": "en" if lang_suffix else "zh",
            "game_file": str(game_path),
            "mode_file": str(mode_path) if mode_path.is_file() else "",
            "content": combined,
            "char_count": len(combined),
        }

    def start(self, options):
        with self.condition:
            if self.session is not None or self.resetting:
                raise Conflict("当前会话或重置操作尚未结束")
            self.save(options)
            settings = self.settings.copy()
            runner, session_factory = self.runner, self.session_factory
            if runner is None or session_factory is None:
                from lumine2_client.run import main as runner, SessionController as session_factory
            session = session_factory()
            log = None
            argv = ["--model-api-url", settings["server_url"]]
            if settings["execution_log"]:
                log = self.root / "execution_data" / f"desktop_{datetime.now():%Y%m%d_%H%M%S_%f}.jsonl"
                argv.extend(["--execution-data-path", str(log)])
            else:
                argv.append("--no-execution-log")
            for name in ("game", "process_name", "instruction", "frame_size", "action_continuity",
                         "user_mouse_pause_ms", "start_delay"):
                if settings[name] != "":
                    argv.extend(["--" + name.replace("_", "-"), str(settings[name])])
            if settings["stream_actions"]:
                argv.append("--stream-actions")

            def publish(data):
                with self.condition:
                    if self.session is not session:
                        return
                    previous = self.state.get("status")
                    previous_step = self.state.get("observation_index")
                    self.state.update(data)
                    status = self.state.get("status")
                    rtt = self.state.get("inference_latency_ms")
                    step = self.state.get("observation_index")
                    message = STATUS_LABELS.get(status, status) if status != previous else None
                    if rtt is not None and step is not None and step != previous_step:
                        ttfa = self.state.get("first_slice_latency_ms")
                        message = f"第 {step + 1} 步 · 推理 {rtt:.0f} ms" + (
                            f" · 首动作 {ttfa:.0f} ms" if ttfa is not None else "")
                    self.changed(message)

            self.session = session
            self.state = {"status": "starting", "instruction": settings["instruction"],
                          "log_path": str(log) if log is not None else None}
            unsubscribe = session.subscribe(publish)

            def work():
                failure = None
                try:
                    runner(argv, controller=session)
                except (Exception, SystemExit) as exc:
                    failure = str(exc)
                finally:
                    unsubscribe()
                    with self.condition:
                        self.state.update(session.snapshot())
                        self.session = None
                        self.state["keys"], self.state["mouse"] = [], [0, 0, 0]
                        if failure is not None:
                            self.state.update(status="error", error=failure)
                        elif self.state.get("status") != "error":
                            self.state["status"] = "stopped"
                        self.changed(self.state.get("error") or "会话已结束")

            self.changed("启动会话 · " + settings["game"])
            self.worker = threading.Thread(target=work, name="game-session", daemon=True)
            self.worker.start()

    def control(self, action, data):
        if action == "instruction":
            instruction = self.validate({"instruction": data.get("instruction")})["instruction"]
            mode = data.get("mode", "reset_context")
            if mode not in ("nudge", "reset_context"):
                raise ValueError("未知指令更新方式")
        with self.condition:
            session = self.session
            if session is None or session.stop_event.is_set():
                raise Conflict("没有可操作的会话")
        # Runtime callbacks can publish on other threads. Never hold our lock across these calls.
        if action == "instruction":
            session.update_instruction(instruction, mode=mode)
            self.changed("已发送指令 · " + instruction)
        elif action == "stop":
            with self.condition:
                if self.session is session:
                    self.state["status"] = "stopping"
                    self.changed("正在停止")
            session.stop()
        elif action == "pause":
            session.pause()
        elif action == "resume":
            session.resume()

    def server_action(self, operation, data):
        values = self.validate({"server_url": data.get("server_url", self.settings["server_url"])})
        with self.condition:
            if operation == "reset":
                if self.session is not None or self.resetting:
                    raise Conflict("请先停止会话，再重置服务")
                self.resetting = True
        try:
            result = self.model_request(operation, values["server_url"])
            self.save(values)
            self.changed("模型服务正常" if operation == "health" else "服务上下文已重置")
            return result
        finally:
            if operation == "reset":
                with self.condition:
                    self.resetting = False

    @staticmethod
    def model_request(operation, endpoint):
        from lumine2_client.model.client import make_model_client
        with make_model_client(endpoint=endpoint) as model:
            if operation == "reset":
                model.reset()
                return {"ok": True}
            response = model._request("get", model._service_route("/health"), headers=model._authorization(), timeout=8)
            response.raise_for_status()
            return response.json()

    def shutdown(self):
        with self.condition:
            session, worker = self.session, self.worker
        if session is not None:
            session.stop()
        if worker is not None:
            worker.join(timeout=5)
