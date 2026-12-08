# Build on Windows after running client/install.ps1 and installing PyInstaller 6+ in that environment.
[CmdletBinding()]
param([string]$Python, [string]$DistPath)
$ErrorActionPreference = 'Stop'

if ($env:OS -ne 'Windows_NT') { throw 'PyInstaller needs a native Windows x64 host.' }
$client = Split-Path $PSScriptRoot -Parent
if (-not $Python) { $Python = Join-Path $client '.venv\Scripts\python.exe' }
if (-not $DistPath) { $DistPath = Join-Path (Split-Path $client -Parent) 'dist' }
if (-not (Test-Path -LiteralPath $Python)) { throw 'Run client/install.ps1 or pass -Python with a Windows x64 Python executable.' }

& $Python -c "import sys, struct; assert sys.platform == 'win32' and struct.calcsize('P') == 8; import PyInstaller, cv2, gymnasium, numpy, orjson, psutil, requests, windows_capture, win32gui, pywintypes"
if ($LASTEXITCODE -ne 0) { throw 'The selected Windows environment needs the client dependencies and PyInstaller 6+.' }
$work = Join-Path $client 'build\windows-exe'
New-Item -ItemType Directory -Force -Path $work | Out-Null
# Keep config, desktop settings and logs beside the EXE even if launched from another directory.
$hook = Join-Path $work 'client_cwd.py'
Set-Content -LiteralPath $hook -Encoding Ascii -Value 'import os, sys; os.chdir(os.path.dirname(sys.executable))'
$opts = @(
    '--onedir', '--windowed', '--noconfirm', '--contents-directory', '.', '--name', 'Lumine2-Client',
    '--workpath', $work, '--specpath', $work, '--distpath', $DistPath, '--paths', $client,
    '--runtime-hook', $hook,
    '--add-data', "${client}\lumine2_client\desktop\ui.html:lumine2_client/desktop",
    '--add-data', "${client}\prompts:prompts", '--add-data', "${client}\config.json:.",
    '--collect-all', 'windows_capture', '--collect-binaries', 'cv2',
    '--hidden-import', 'win32api', '--hidden-import', 'win32gui', '--hidden-import', 'win32process',
    '--hidden-import', 'win32security', '--hidden-import', 'pywintypes', '--hidden-import', 'pythoncom',
    (Join-Path $client 'ui.py')
)
& $Python -m PyInstaller @opts
if ($LASTEXITCODE -ne 0) { throw "PyInstaller exited with code $LASTEXITCODE." }
$bundle = Join-Path $DistPath 'Lumine2-Client'
foreach ($file in @('Lumine2-Client.exe', 'config.json', 'lumine2_client\desktop\ui.html', 'prompts\games')) {
    if (-not (Test-Path -LiteralPath (Join-Path $bundle $file))) { throw "Incomplete build: missing $file." }
}
Write-Host "Windows application built in $bundle"
