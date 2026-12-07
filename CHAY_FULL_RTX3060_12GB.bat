@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo ============================================================================
echo [M33 · RTX 3060 12GB NATIVE-HD SOTA PIPELINE] (Dataset v6 · 1,245 Images)
echo ============================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [1/5] Dang khoi tao moi truong Python .venv va cai dat PyTorch CUDA...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    ".venv\Scripts\python.exe" -m pip install transformers scipy opencv-python-headless matplotlib customtkinter pillow tqdm huggingface_hub
)

set "ST_IMGS=data\student_masks\v6_extra_images"
if exist "data\student_masks\v6_all_1250_images" (
    set "ST_IMGS=data\student_masks\v6_all_1250_images"
)

if not exist "data\bdd100k\images\10k\val" (
    echo [CANH BAO] Chua thay thu muc data\bdd100k\images\10k\val va labels\sem_seg\masks\val!
    echo Hay copy hoac giai nen tap BDD100K 10K vao thu muc data\bdd100k truoc khi chay!
    pause
    exit /b 1
)

echo [2/5] Train Kien truc 1/3: SegFormer-B5 (85M) Native-HD 704x1280 bf16...
".venv\Scripts\python.exe" scripts\run_study.py --study student-v6-segformer-b5-hd --student-masks data\student_masks\student_curated_v6_1250_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_12gb_segformer_b5_704x1280.json --skip-official-control --eval-tta --examples 8 --overwrite
if errorlevel 1 (
    pause
    exit /b 1
)

echo [3/5] Train Kien truc 2/3: DINOv2-Large UPerNet (339M) Native-HD 700x1260 bf16...
".venv\Scripts\python.exe" scripts\run_study.py --study student-v6-dinov2-large-hd --student-masks data\student_masks\student_curated_v6_1250_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_12gb_dinov2_large_700x1260.json --skip-official-control --eval-tta --examples 8 --overwrite
if errorlevel 1 (
    pause
    exit /b 1
)

echo [4/5] Train Kien truc 3/3: ConvNeXt-Large UPerNet (234M) HD 640x1152 bf16...
".venv\Scripts\python.exe" scripts\run_study.py --study student-v6-convnext-large-hd --student-masks data\student_masks\student_curated_v6_1250_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_12gb_convnext_large_640x1152.json --skip-official-control --eval-tta --examples 8 --overwrite
if errorlevel 1 (
    pause
    exit /b 1
)

echo [5/5] Gop & Cham diem 658M Native-HD Tri-Architecture SOTA Ensemble tren 998 Val...
".venv\Scripts\python.exe" scripts\build_ensemble_v6.py --student-images "%ST_IMGS%"
if errorlevel 1 (
    pause
    exit /b 1
)

echo ============================================================================
echo [HOAN TAT 100%%] Dang mo giao dien M33 SegVision Dashboard...
echo ============================================================================
".venv\Scripts\python.exe" scripts\launch_demo.py
pause
