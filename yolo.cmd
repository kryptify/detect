@echo off
rem The standard Ultralytics "yolo" command, kept offline and inside this project:  yolo predict model=... source=...
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%.venv\Scripts\yolo.exe" (
    echo .venv not found. Run: powershell -ExecutionPolicy Bypass -File "%ROOT%scripts\setup_windows.ps1"
    exit /b 1
)
set "PYTHONPATH=%ROOT%;%PYTHONPATH%"
"%ROOT%.venv\Scripts\python.exe" -c "from detect.env import configure; configure()" || exit /b 1
set "YOLO_CONFIG_DIR=%ROOT%vendor"
if not defined YOLO_OFFLINE set "YOLO_OFFLINE=true"
if not defined YOLO_AUTOINSTALL set "YOLO_AUTOINSTALL=false"
"%ROOT%.venv\Scripts\yolo.exe" %*
