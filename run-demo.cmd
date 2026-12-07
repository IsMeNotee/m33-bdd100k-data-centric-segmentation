@echo off
setlocal
cd /d "%~dp0"

set "PY="
if exist ".venv\Scripts\python.exe" set "PY=.venv\Scripts\python.exe"
if "%PY%"=="" if exist "..\m33-semantic-segmentation\.venv\Scripts\python.exe" set "PY=..\m33-semantic-segmentation\.venv\Scripts\python.exe"

if "%PY%"=="" (
    echo [M33] Chua tim thay moi truong Python .venv. Hay chay setup-env.cmd truoc!
    pause
    exit /b 1
)

echo [M33] Dang khoi dong M33 SegVision Demo...
"%PY%" -X utf8 -B scripts\launch_demo.py
if errorlevel 1 pause
