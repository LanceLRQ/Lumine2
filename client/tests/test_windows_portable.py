"""Build a Windows archive with tiny fixture wheels, without running Windows code."""
import hashlib
import os
import runpy
import shutil
from pathlib import Path
import sys
import zipfile

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))


@pytest.mark.parametrize("offline", (True, False))
def test_archive_layout_and_launchers(tmp_path, monkeypatch, offline):
    import build_windows_portable as portable
    cache = tmp_path / "cache"
    cache.mkdir()
    embed = (cache if offline else tmp_path) / portable.EMBED_NAME
    with zipfile.ZipFile(embed, "w") as archive:
        for name in ("python.exe", "pythonw.exe", "python312.dll", "python312.zip", "python312._pth"):
            archive.writestr(name, b"embed fixture")
    monkeypatch.setattr(portable, "EMBED_SHA256", hashlib.sha256(embed.read_bytes()).hexdigest())
    wheelhouse = (cache if offline else tmp_path) / "wheels"
    wheelhouse.mkdir()
    wheel = wheelhouse / "pywin32-311-cp312-cp312-win_amd64.whl"
    with zipfile.ZipFile(wheel, "w") as archive:
        for path in ("pywin32_system32/pywintypes312.dll", "pywin32_system32/pythoncom312.dll",
                     "pywin32_system32/fixture_runtime.dll",
                     "win32/win32api.pyd", "win32/lib/pywintypes.py", "Pythonwin/dummy.py",
                     "pywin32.pth", "pywin32-311.data/purelib/demo.py",
                     "pywin32-311.data/platlib/demo_native.pyd"):
            archive.writestr(path, path.encode())
    def fetch_wheels(cache_dir, work, only_cached):
        assert only_cached == offline
        return [wheel]
    def fetch_embed(url, dest):
        assert not offline and url == portable.EMBED_URL
        shutil.copyfile(embed, dest)
    monkeypatch.setattr(portable, "select_wheels", fetch_wheels)
    monkeypatch.setattr(portable.urllib.request, "urlretrieve", fetch_embed)
    output = tmp_path / "space 中" / "portable.zip"
    portable.build(cache, output, offline=offline)
    assert (cache / portable.EMBED_NAME).read_bytes() == embed.read_bytes()
    with zipfile.ZipFile(output) as archive:
        names = set(archive.namelist())
        assert {"app/lumine2_client/desktop/ui.html", "app/prompts/games/genshin_impact_cn.txt",
                "app/config.json", "app/run.py", "app/ui.py", "python.exe", "pythonw.exe",
                "pywintypes312.dll", "pythoncom312.dll", "site-packages/demo.py",
                "site-packages/demo_native.pyd", "site-packages/win32/win32api.pyd",
                "启动控制台.bat", "以管理员身份启动控制台.bat", "静默启动控制台.vbs", "使用说明.txt"} <= names
        assert not any("__pycache__" in path for path in names)
        assert archive.read("python312._pth").decode().splitlines() == [
            "python312.zip", ".", r".\app", r".\site-packages", "import site"]
        assert set(archive.read("site-packages/pywin32.pth").decode().splitlines()) == {
            "win32", "win32/lib", "Pythonwin"}
        for dll in ("pywintypes312.dll", "pythoncom312.dll", "fixture_runtime.dll"):
            assert archive.read(dll) == archive.read("site-packages/pywin32_system32/" + dll)
        assert "pythonw.exe" in archive.read("静默启动控制台.vbs").decode("utf-16")
        assert "RunAs" in archive.read("以管理员身份启动控制台.bat").decode("utf-8")
        normal = archive.read("启动控制台.bat").decode("utf8")
        assert "chcp 65001" in normal and "pause" in normal and "%~dp0app" in normal
        assert "IsUserAnAdmin()" in normal and "if errorlevel 1 echo" in normal
        extracted = tmp_path / "relocated"
        archive.extractall(extracted)
    monkeypatch.setattr(sys, "path", sys.path.copy())
    monkeypatch.setattr(os, "add_dll_directory", Path, raising=False)
    state = runpy.run_path(str(extracted / "sitecustomize.py"))
    packages = extracted / "site-packages"
    assert {str(packages / sub) for sub in ("win32", "win32/lib", "Pythonwin")} <= set(sys.path)
    assert packages / "pywin32_system32" in state["_dll_handles"]


def test_missing_offline_embed_and_invalid_digest(tmp_path):
    import build_windows_portable as portable
    with pytest.raises(FileNotFoundError, match="embed"):
        portable.build(tmp_path, tmp_path / "out.zip", offline=True)
    (tmp_path / portable.EMBED_NAME).write_bytes(b"truncated")
    with pytest.raises(ValueError, match="SHA-256"):
        portable.build(tmp_path, tmp_path / "out.zip", offline=True)
    assert not (tmp_path / "out.zip").exists()


def test_target_wheels_and_markers_with_mock_download(tmp_path, monkeypatch):
    import build_windows_portable as portable

    (tmp_path / "pyproject.toml").write_text("""[project]
dependencies = [
  "numpy", "opencv-python>=4.8", "windows-capture>=2; sys_platform == 'win32'",
  "jeepney; sys_platform == 'linux'",
]
""")
    monkeypatch.setattr(portable, "CLIENT", tmp_path)
    work = tmp_path / "selected"
    work.mkdir()
    calls = []

    def download(cmd, check):
        assert check and "--no-index" in cmd and "--index-url" not in cmd
        assert cmd[cmd.index("--platform") + 1] == "win_amd64"
        assert cmd[cmd.index("--python-version") + 1] == "3.12"
        assert "--only-binary=:all:" in cmd
        names = cmd[cmd.index("--no-index") + 1:]
        calls.append(names)
        for spec in names:
            if spec == "--no-deps":
                continue
            name = portable.Requirement(spec).name.replace("-", "_").lower()
            deps = {
                "windows_capture": ["numpy", "opencv-python", "win-addon; os_name == 'nt'",
                                    "linux-only; sys_platform == 'linux'"],
            }.get(name, [])
            with zipfile.ZipFile(work / f"{name}-5.0-py3-none-any.whl", "w") as archive:
                archive.writestr(f"{name}-5.0.dist-info/METADATA",
                                 "Metadata-Version: 2.2\n" + "".join("Requires-Dist: " + dep + "\n" for dep in deps))
    monkeypatch.setattr(portable.subprocess, "run", download)
    files = portable.select_wheels(tmp_path, work, offline=True)
    assert {file.name.split("-")[0] for file in files} == {"numpy", "opencv_python_headless", "windows_capture", "win_addon"}
    assert any("--no-deps" in call and "windows-capture>=2" in call for call in calls)
    assert not any("jeepney" in call or "opencv-python" in call or "linux-only" in call for call in calls)
