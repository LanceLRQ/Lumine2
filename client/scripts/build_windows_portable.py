"""Build the Windows x64 ZIP on macOS, Linux or Windows using Python 3.11+ and pip."""
import argparse
from email.parser import BytesParser
import hashlib
from pathlib import Path, PurePosixPath
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import tomllib
import urllib.request
import zipfile

try:
    from packaging.requirements import Requirement
    from packaging.utils import canonicalize_name, parse_wheel_filename
except ImportError:
    from pip._vendor.packaging.requirements import Requirement
    from pip._vendor.packaging.utils import canonicalize_name, parse_wheel_filename

CLIENT = Path(__file__).resolve().parents[1]
OUTPUT = CLIENT.parent / "dist" / "Lumine2-Client-win64-portable.zip"
EMBED_NAME = "python-3.12.10-embed-amd64.zip"
EMBED_URL = "https://www.python.org/ftp/python/3.12.10/" + EMBED_NAME
# SHA2_256 in the Python.org release's .zip.sigstore messageDigest.
EMBED_SHA256 = "4acbed6dd1c744b0376e3b1cf57ce906f9dc9e95e68824584c8099a63025a3c3"
TARGET = {"sys_platform": "win32", "os_name": "nt", "platform_system": "Windows",
          "platform_machine": "AMD64", "implementation_name": "cpython",
          "platform_python_implementation": "CPython", "python_version": "3.12",
          "python_full_version": "3.12.10", "implementation_version": "3.12.10"}


def target_requirement(text, extras=()):
    req = Requirement(text)
    if req.marker and not any(req.marker.evaluate({**TARGET, "extra": extra}) for extra in ("", *extras)):
        return None
    req.marker = None
    # windows-capture uses cv2 for frame conversion. Only one cv2 distribution can own its files.
    if canonicalize_name(req.name) == "opencv-python":
        req.name = "opencv-python-headless"
    return req


def select_wheels(cache_dir, work, offline):
    wheelhouse = cache_dir / "wheels"
    wheelhouse.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "pip", "--isolated", "--disable-pip-version-check", "download",
           "--no-cache-dir", "--platform", "win_amd64", "--python-version", "3.12",
           "--implementation", "cp", "--abi", "cp312", "--only-binary=:all:",
           "--find-links", str(wheelhouse), "--dest", str(work)]
    cmd += ["--no-index"] if offline else ["--index-url", "https://pypi.org/simple"]
    with (CLIENT / "pyproject.toml").open("rb") as source:
        deps = tomllib.load(source)["project"]["dependencies"]
    roots = [req for text in deps if (req := target_requirement(text))]
    capture = [str(r) for r in roots if canonicalize_name(r.name) == "windows-capture"]
    regular = [str(r) for r in roots if str(r) not in capture]
    subprocess.run(cmd + regular, check=True)
    subprocess.run(cmd + ["--no-deps", *capture], check=True)

    # pip targets the wheel tags above but may evaluate dependency markers on the host.
    # Follow the selected wheels' metadata for the target, including any Windows-only dependencies.
    def matching_wheel(req):
        matches = []
        for wheel in work.glob("*.whl"):
            name, version, _, _ = parse_wheel_filename(wheel.name)
            if name == canonicalize_name(req.name) and version in req.specifier:
                matches.append((version, wheel))
        return max(matches, default=None)

    selected = {}
    seen = set()
    pending = roots.copy()
    while pending:
        req = pending.pop()
        name = canonicalize_name(req.name)
        if name not in selected:
            match = matching_wheel(req)
            if match is None:
                subprocess.run(cmd + ["--no-deps", str(req)], check=True)
                match = matching_wheel(req)
            if match is None:
                raise ValueError(f"Missing compatible Windows wheel for {req}")
            selected[name] = match
        version, wheel = selected[name]
        if version not in req.specifier:
            raise ValueError(f"Windows dependency conflict: {wheel.name} does not satisfy {req}")
        key = name, frozenset(req.extras)
        if key in seen:
            continue
        seen.add(key)
        with zipfile.ZipFile(wheel) as archive:
            metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            deps = BytesParser().parsebytes(archive.read(metadata)).get_all("Requires-Dist", [])
        pending.extend(dep for text in deps if (dep := target_requirement(text, req.extras)))
    wheels = sorted(w for _, w in selected.values())
    if not offline:
        for wheel in wheels:
            shutil.copyfile(wheel, wheelhouse / wheel.name)
    return wheels


def unpack_wheel(wheel, root):
    site = root / "site-packages"
    schemes = {"purelib": site, "platlib": site, "data": root,
               "headers": root / "include", "scripts": root / "Scripts"}
    with zipfile.ZipFile(wheel) as archive:
        for info in archive.infolist():
            if info.is_dir():
                continue
            path = PurePosixPath(info.filename)
            if path.is_absolute() or ".." in path.parts or "\\" in info.filename or ":" in info.filename:
                raise ValueError(f"Invalid wheel path: {info.filename}")
            parts = path.parts
            dest = (schemes[parts[1]].joinpath(*parts[2:]) if parts[0].endswith(".data")
                    else site.joinpath(*parts))
            dest.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as source, dest.open("wb") as target:
                shutil.copyfileobj(source, target)


SITE_CUSTOMIZE = '''\
import os
from pathlib import Path
import site

packages = Path(__file__).resolve().parent / "site-packages"
# os.add_dll_directory removes the directory when the handle is closed.
_dll_handles = [os.add_dll_directory(str(path)) for path in
                [packages / "pywin32_system32", *packages.glob("*.libs")] if path.is_dir()]
site.addsitedir(str(packages))
'''

NORMAL_BAT = r'''@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
pushd "%~dp0app" || (pause & exit /b 1)
"..\python.exe" -c "import ctypes, sys; sys.exit(0 if ctypes.windll.shell32.IsUserAnAdmin() else 1)"
if errorlevel 1 echo 当前未提权。若游戏以管理员身份运行，请使用“以管理员身份启动控制台.bat”。
"..\python.exe" ui.py %*
set "rc=%errorlevel%"
popd
if not "%rc%"=="0" pause
exit /b %rc%
'''

ADMIN_BAT = r'''@echo off
chcp 65001 >nul
setlocal DisableDelayedExpansion
set "LUMINE2_LAUNCHER=%~dp0启动控制台.bat"
powershell.exe -NoProfile -Command "Start-Process -FilePath $env:LUMINE2_LAUNCHER -Verb RunAs -ErrorAction Stop"
if errorlevel 1 (pause & exit /b 1)
'''

SILENT_VBS = r'''Option Explicit
Dim shell, fs, root
Set shell = CreateObject("WScript.Shell")
Set fs = CreateObject("Scripting.FileSystemObject")
root = fs.GetParentFolderName(WScript.ScriptFullName)
shell.CurrentDirectory = fs.BuildPath(root, "app")
shell.Run Chr(34) & fs.BuildPath(root, "pythonw.exe") & Chr(34) & " ui.py", 0, False
'''

README = """Lumine2 Windows x64 便携客户端

请将整个 ZIP 解压到有写入权限的文件夹。双击「启动控制台.bat」打开控制台。
游戏以管理员身份运行时，请双击「以管理员身份启动控制台.bat」，在 UAC 窗口确认。
「静默启动控制台.vbs」在后台运行。排查启动问题时请使用普通启动脚本查看错误。

控制台会自动打开 Edge 或可用浏览器，也可以访问 http://127.0.0.1:8787/ 。
在控制台填写模型服务地址（例如 http://192.168.1.10:8000），选择游戏进程并启动。
游戏默认配置位于 app/config.json，提示词位于 app/prompts。服务端需单独运行。
"""


def build(cache_dir, output, *, offline=False):
    cache_dir, output = Path(cache_dir).resolve(), Path(output).resolve()
    cache_dir.mkdir(parents=True, exist_ok=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    embed = cache_dir / EMBED_NAME
    with TemporaryDirectory(dir=output.parent) as tmp:
        tmp = Path(tmp)
        if not embed.is_file():
            if offline:
                raise FileNotFoundError(f"Offline cache lacks {embed}")
            downloaded = tmp / EMBED_NAME
            urllib.request.urlretrieve(EMBED_URL, downloaded)
        else:
            downloaded = embed
        if hashlib.sha256(downloaded.read_bytes()).hexdigest() != EMBED_SHA256:
            raise ValueError(f"SHA-256 mismatch for {downloaded}; expected {EMBED_SHA256}")
        if downloaded != embed:
            shutil.copyfile(downloaded, embed)
        work = tmp / "wheels"
        work.mkdir()
        if offline or any((cache_dir / "wheels").glob("*.whl")):
            try:
                wheels = select_wheels(cache_dir, work, True)
            except subprocess.CalledProcessError:
                if offline:
                    raise
                wheels = select_wheels(cache_dir, work, False)
        else:
            wheels = select_wheels(cache_dir, work, False)
        root = tmp / "bundle"
        with zipfile.ZipFile(embed) as archive:
            archive.extractall(root)
        for wheel in wheels:
            unpack_wheel(wheel, root)
        site = root / "site-packages"
        system32 = site / "pywin32_system32"
        for dll in system32.glob("*.dll"):
            shutil.copyfile(dll, root / dll.name)
        for required in ("pywintypes312.dll", "pythoncom312.dll"):
            if not (root / required).is_file():
                raise FileNotFoundError(system32 / required)
        (root / "python312._pth").write_text("python312.zip\n.\n.\\app\n.\\site-packages\nimport site\n", encoding="ascii")
        (site / "pywin32.pth").write_text("win32\nwin32/lib\nPythonwin\n", encoding="ascii")
        (root / "sitecustomize.py").write_text(SITE_CUSTOMIZE, encoding="utf-8")
        for folder in ("lumine2_client", "prompts"):
            shutil.copytree(CLIENT / folder, root / "app" / folder,
                            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
        for file in ("config.json", "run.py", "ui.py", "LICENSE"):
            shutil.copyfile(CLIENT / file, root / "app" / file)
        for name, content, encoding in (("启动控制台.bat", NORMAL_BAT, "utf-8"),
                                        ("以管理员身份启动控制台.bat", ADMIN_BAT, "utf-8"),
                                        ("静默启动控制台.vbs", SILENT_VBS, "utf-16"),
                                        ("使用说明.txt", README, "utf-8-sig")):
            (root / name).write_text(content, encoding=encoding, newline="\r\n")
        zipped = tmp / "bundle.zip"
        with zipfile.ZipFile(zipped, "w", zipfile.ZIP_DEFLATED) as archive:
            for path in sorted(root.rglob("*")):
                if path.is_file():
                    archive.write(path, path.relative_to(root).as_posix())
        zipped.replace(output)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-dir", type=Path, default=CLIENT / ".install-cache" / "windows-portable",
                        help="directory containing the official embed ZIP and wheels/ wheelhouse")
    parser.add_argument("--offline", action="store_true", help="use only --cache-dir, never contact package indexes")
    parser.add_argument("--output", type=Path, default=OUTPUT, help="destination ZIP file")
    args = parser.parse_args()
    print(build(args.cache_dir, args.output, offline=args.offline))
