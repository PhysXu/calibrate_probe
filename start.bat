@echo off
cd /d "%~dp0"
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" -B calibrate_probe.py %*
) else (
    python -B calibrate_probe.py %*
)
if errorlevel 1 pause
