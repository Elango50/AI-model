@echo off
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo ERROR: .venv not found in D:\AI-Model\.venv
    pause
    exit /b 1
)
".venv\Scripts\python.exe" run_cockpit.py
