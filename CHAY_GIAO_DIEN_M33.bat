@echo off
chcp 65001 >nul
cd /d "D:\AI-Projects\m33-bdd100k-segmentation"
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set HF_HOME=D:\AI-Cache\huggingface
set TEMP=D:\AI-Temp
set TMP=D:\AI-Temp
echo [M33 SegVision] Dang khoi dong giao dien he thong phan doan da kien truc...
"D:\AI-Projects\m33-bdd100k-segmentation\.venv\Scripts\python.exe" scripts\launch_demo.py %*
if errorlevel 1 pause
