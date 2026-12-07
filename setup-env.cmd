@echo off
setlocal
cd /d "%~dp0"

echo [M33] Tao moi truong ao .venv doc lap va cai dat thu vien...
python -m venv .venv
if errorlevel 1 (
    echo [LOI] Khong tao duoc .venv. Kiem tra Python 3.10+ trong PATH.
    pause
    exit /b 1
)

.venv\Scripts\python.exe -m pip install --upgrade pip
.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.venv\Scripts\python.exe -m pip install -r requirements.txt
echo [M33] Hoan tat cai dat moi truong .venv!
pause
