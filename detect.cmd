@echo off
rem Run the project CLI with the project's .venv:  detect <command> [options]
setlocal
set "ROOT=%~dp0"
if not exist "%ROOT%.venv\Scripts\python.exe" (
    echo .venv not found. Run: powershell -ExecutionPolicy Bypass -File "%ROOT%scripts\setup_windows.ps1"
    exit /b 1
)
set "PYTHONPATH=%ROOT%;%PYTHONPATH%"
"%ROOT%.venv\Scripts\python.exe" -m detect %*
