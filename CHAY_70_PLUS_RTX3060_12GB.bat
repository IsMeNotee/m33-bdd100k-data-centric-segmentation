@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True"
set "HF_HOME=%~dp0checkpoints\.cache\hf"
echo ============================================================================
echo [M33 · 70%%+ GRANDMASTER PIPELINE FOR RTX 3060 12GB] (Dataset v7 · 3,500 Imgs)
echo  5 Architectures · 4 Distinct Families (~2.09B Params) · Smart Auto-Resume!
echo ============================================================================

if not exist ".venv\Scripts\python.exe" (
    echo [0/6] Dang khoi tao moi truong Python .venv va cai dat PyTorch CUDA + timm...
    python -m venv .venv
    ".venv\Scripts\python.exe" -m pip install --upgrade pip
    ".venv\Scripts\python.exe" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
    ".venv\Scripts\python.exe" -m pip install "transformers>=4.51" timm safetensors scipy opencv-python-headless matplotlib customtkinter pillow tqdm huggingface_hub
) else (
    ".venv\Scripts\python.exe" -c "import timm, safetensors, scipy; from transformers import EomtForUniversalSegmentation, Dinov2WithRegistersModel" 2>nul
    if errorlevel 1 (
        echo [0/6] Dang nang cap transformers>=4.51, timm, safetensors, scipy cho bo 70%%+...
        ".venv\Scripts\python.exe" -m pip install --upgrade "transformers>=4.51" timm safetensors scipy
    )
)

set "ST_IMGS=data\student_masks\v7_extra_images"
if exist "data\student_masks\v7_all_3500_images" (
    set "ST_IMGS=data\student_masks\v7_all_3500_images"
)

if not exist "data\bdd100k\images\10k\val" (
    echo [CANH BAO] Chua thay thu muc data\bdd100k\images\10k\val va labels\sem_seg\masks\val!
    echo Hay copy thu muc bdd100k (it nhat gom 10k\val; hoac du 10k\train+test+val neu clone tu Git) vao data\bdd100k!
    pause
    exit /b 1
)

if not exist "checkpoints\studies\student-v7-eomt-large-hd\pilot_student\training.json" (
    echo [1/6] Train STAR #1: EoMT-DINOv2-Large (CVPR 2025 · 317M · 704x1280 bf16)...
    ".venv\Scripts\python.exe" -u scripts\run_study.py --study student-v7-eomt-large-hd --student-masks data\student_masks\student_curated_v7_3500_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_v7_eomt_large_704x1280.json --skip-official-control --eval-tta --examples 8 --overwrite
    if errorlevel 1 (
        echo [LOI] Model 1/5 gap loi! Chay lai .bat se tu tiep tuc.
        pause
        exit /b 1
    )
) else (
    echo [1/6] BO QUA EoMT-DINOv2-Large (da train xong tu phien truoc!)
)

if not exist "checkpoints\studies\student-v7-eva02-clip-large-hd\pilot_student\training.json" (
    echo [2/6] Train VLTSEG #2: EVA-02-CLIP-Large (2B-CLIP Pretrain · 315M · 672x1176 bf16)...
    ".venv\Scripts\python.exe" -u scripts\run_study.py --study student-v7-eva02-clip-large-hd --student-masks data\student_masks\student_curated_v7_3500_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_v7_eva02_clip_large_672x1176.json --skip-official-control --eval-tta --examples 8 --overwrite
    if errorlevel 1 (
        echo [LOI] Model 2/5 gap loi! Chay lai .bat se tu tiep tuc tu Model 2.
        pause
        exit /b 1
    )
) else (
    echo [2/6] BO QUA EVA-02-CLIP-Large (da train xong tu phien truoc!)
)

if not exist "checkpoints\studies\student-v7-dinov2-giant-lora-hd\pilot_student\training.json" (
    echo [3/6] Train GIANT #3: DINOv2-Giant-Registers 1.14B + 40L LoRA (672x1176 bf16)...
    ".venv\Scripts\python.exe" -u scripts\run_study.py --study student-v7-dinov2-giant-lora-hd --student-masks data\student_masks\student_curated_v7_3500_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_v7_dinov2_giant_lora_672x1176.json --skip-official-control --eval-tta --examples 8 --overwrite
    if errorlevel 1 (
        echo [LOI] Model 3/5 gap loi! Chay lai .bat se tu tiep tuc tu Model 3.
        pause
        exit /b 1
    )
) else (
    echo [3/6] BO QUA DINOv2-Giant-1.14B (da train xong tu phien truoc!)
)

if not exist "checkpoints\studies\student-v7-convnext-large-hd\pilot_student\training.json" (
    echo [4/6] Train CNN #4: ConvNeXt-Large UPerNet HD (235M · 640x1152 bf16)...
    ".venv\Scripts\python.exe" -u scripts\run_study.py --study student-v7-convnext-large-hd --student-masks data\student_masks\student_curated_v7_3500_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_v7_convnext_large_640x1152.json --skip-official-control --eval-tta --examples 8 --overwrite
    if errorlevel 1 (
        echo [LOI] Model 4/5 gap loi! Chay lai .bat se tu tiep tuc tu Model 4.
        pause
        exit /b 1
    )
) else (
    echo [4/6] BO QUA ConvNeXt-Large (da train xong tu phien truoc!)
)

if not exist "checkpoints\studies\student-v7-segformer-b5-hd\pilot_student\training.json" (
    echo [5/6] Train MixViT #5: SegFormer-B5 Native-HD (85M · 704x1280 bf16)...
    ".venv\Scripts\python.exe" -u scripts\run_study.py --study student-v7-segformer-b5-hd --student-masks data\student_masks\student_curated_v7_3500_cvat.zip --student-images "%ST_IMGS%" --val-mode full10k --config configs\rtx3060_v7_segformer_b5_704x1280.json --skip-official-control --eval-tta --examples 8 --overwrite
    if errorlevel 1 (
        echo [LOI] Model 5/5 gap loi! Chay lai .bat se tu tiep tuc tu Model 5.
        pause
        exit /b 1
    )
) else (
    echo [5/6] BO QUA SegFormer-B5 (da train xong tu phien truoc!)
)

echo [6/6] Gop & Cham diem GRANDMASTER 2.09B Multi-Family Ensemble + Adaptive MS-TTA tren 998 Val...
".venv\Scripts\python.exe" -u scripts\build_ensemble_v7.py --student-images "%ST_IMGS%"
if errorlevel 1 (
    pause
    exit /b 1
)

echo ============================================================================
echo [HOAN TAT 100%%] Dang mo giao dien M33 SegVision Dashboard...
echo ============================================================================
".venv\Scripts\python.exe" scripts\launch_demo.py
pause
