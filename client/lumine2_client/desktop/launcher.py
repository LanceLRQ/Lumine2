"""Launch the local console, preferring a dedicated browser app window on Windows."""

import argparse
import errno
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import time
import webbrowser

from .controller import DesktopController, is_elevated
from .web_server import ConsoleServer
from .win_hud import start_hud


def open_browser(url):
    if sys.platform == "win32":
        for exe, relative in (("msedge", "Microsoft/Edge"), ("chrome", "Google/Chrome")):
            candidates = [shutil.which(exe)]
            for var in ("PROGRAMFILES(X86)", "PROGRAMFILES", "LOCALAPPDATA"):
                if os.environ.get(var):
                    candidates.append(Path(os.environ[var]) / relative / "Application" / (exe + ".exe"))
            for candidate in candidates:
                if not candidate or not Path(candidate).is_file():
                    continue
                try:
                    subprocess.Popen([str(candidate), "--app=" + url, "--window-size=1100,820"])
                    return
                except OSError:
                    continue
    try:
        webbrowser.open(url)
    except (OSError, webbrowser.Error):
        pass


def main(argv=None):
    parser = argparse.ArgumentParser(description="Lumine2 桌面控制台")
    parser.add_argument("--host", default="127.0.0.1", help="监听地址，指定 0.0.0.0 开放局域网")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--no-browser", action="store_true", help="仅启动服务")
    args = parser.parse_args(argv)
    if not 0 <= args.port <= 65535:
        parser.error("--port 需要在 0 到 65535 之间")
    app = DesktopController()
    console = ConsoleServer(app, args.host, args.port)
    # The elevated child can start before the previous process has returned its HTTP response.
    deadline = time.monotonic() + (4 if is_elevated() else 0)
    while True:
        try:
            console.start()
            break
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, 10048) or time.monotonic() >= deadline:
                parser.exit(1, f"无法监听 {args.host}:{args.port} · {exc}\n")
            time.sleep(.15)
    browser_host = "127.0.0.1" if console.host == "0.0.0.0" else console.host
    url = f"http://{browser_host}:{console.port}/"
    print(f"Lumine2 · {url}", flush=True)
    if console.lan_enabled:
        print("局域网访问链接 · " + console.network(True)["share_url"], flush=True)
    hud = start_hud(app, console.finished)
    if not args.no_browser:
        threading.Thread(target=open_browser, args=(url,), name="console-browser", daemon=True).start()
    try:
        # Poll with a short timeout so Windows delivers Ctrl+C (SIGINT) to Python.
        while not console.finished.wait(0.2):
            pass
    except KeyboardInterrupt:
        pass
    finally:
        console.close()
        if hud:
            hud.join(timeout=2)


if __name__ == "__main__":
    main()
