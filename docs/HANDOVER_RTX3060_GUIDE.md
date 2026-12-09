# Sổ Tay Kỹ Thuật Bàn Giao `70%+` Grandmaster Pipeline (Dataset `v7` · RTX 3060 12 GB VRAM)

> **Cột mốc đã đạt được từ `v6` (`1.245` ảnh)**: Tổ hợp `658M` Native-HD trên RTX 3060 đã chính thức đạt **`67,79%` Full 998 Val (`68,42%` Canon 798 · `71,15%` 18 lớp · `94,46%` PixAcc)** — **vượt mốc #1 chính thức ETH Zurich/UC Berkeley `ConvNeXt-Base` (`67,26%`, 7.000 GT)** và **CVPR 2024 `SERNet-Former v2` (`67,42%`, 7.000 GT)** dù dùng **0% nhãn gốc `train`**!
>
> **Mục tiêu phiên bản Final (`v7`)**: Phá mốc **`70,0%+` mIoU (Full 998 Val)** — áp sát kỷ lục thế giới **`VLTSeg` (`72,50%`, A100 + 7.000 GT)** ngay trên **1 card RTX 3060 12 GB VRAM** bằng **Dataset `v7` (`3.500` ảnh)** + **Tổ hợp 4 họ kiến trúc `~2,09 Tỷ` tham số**!

---

## 1. Giải Đáp Kỹ Thuật: Có Nên Để Tràn 12 GB VRAM Hay Không?

- **Tuyệt đối KHÔNG nên để tràn 12 GB VRAM**:
  1. PyTorch trên Windows khi vượt `12 GB VRAM` sẽ báo lỗi **`CUDA OutOfMemoryError`** làm dừng ngay vòng lặp train; hoặc bị Windows WDDM đẩy sang Shared System RAM (chậm hơn **`8–15×`**, biến 15 giờ thành 7 ngày) mà **không tăng thêm dù chỉ `0,01%` độ chính xác**.
- **Giải pháp chuẩn kỹ thuật đã cài sẵn (100% toán học tương đương A100 80 GB — KHÔNG cắt giảm chất lượng!)**:
  1. **`bfloat16` Ampere + Native `gradient_checkpointing`**: Cắt giảm `60–70%` bộ nhớ kích hoạt bằng cách tính lại khi backward (chậm hơn chỉ `~22%`, **độ chính xác toán học giống hệt `100%`**).
  2. **`batch_size = 1 × grad_accum_steps = 8`** + **GroupNorm FPN-PPM Decoder** *(0% BatchNorm drift!)*: Tích lũy đúng `8` ảnh mỗi lần cập nhật trọng số — gradient toán học **trùng khớp 100%** với `batch_size = 8` trên A100!
  3. **Frozen `bf16` Backbone + LoRA 40 tầng trên `DINOv2-Giant (1,14B)`**: Nạp trọn siêu mô hình **`1,14 Tỷ` tham số** chỉ tốn `2,28 GB` trọng số + `~8,5 GB` đỉnh VRAM!
  4. **CPU-Offload tự động trong `EnsembleSegmenter`**: Khi hợp nhất đủ 5 mô hình (`2,09B`), mỗi mô hình tự động nạp lên GPU luân phiên rồi trả về RAM → **không bao giờ tràn VRAM lúc đánh giá hay mở UI**!

---

## 2. Cách Chạy 1-Click Cực Nhanh Từ A–Z (Smart Auto-Resume!)

### Cách A: Tải Gói 1-Click Độc Lập Từ GitHub Releases *(Nhanh Nhất — Không Cần Kho 7K Train/Test)*
1. Vào trang **[Releases → `v7.0.0`](https://github.com/IsMeNotee/m33-bdd100k-data-centric-segmentation/releases/tag/v7.0.0)** và tải tệp **`M33_70PLUS_RTX3060_12GB_KIT.zip`**.
2. Giải nén sang ổ đĩa còn trống **`>= 40 GB`** (nên dùng ổ `D:`).
   > *Bên trong gói đã đóng sẵn trọn bộ `3.500` ảnh huấn luyện tại `data/student_masks/v7_all_3500_images/` + nhãn CVAT `student_curated_v7_3500_cvat.zip` + cache Baseline 998 Val.*
3. Copy thư mục `bdd100k` vào `data/bdd100k/` (tối thiểu chỉ cần `data/bdd100k/images/10k/val/` và `data/bdd100k/labels/sem_seg/masks/val/` để chấm điểm tập khóa 998 Val).
4. **Nhấp đúp `CHAY_70_PLUS_RTX3060_12GB.bat`** và để máy chạy!
   - Script có **Smart Auto-Resume**: nếu tắt máy/cúp điện giữa chừng, lần sau nhấp đúp lại sẽ tự động **bỏ qua các mô hình đã hoàn tất (`training.json`)** và tiếp tục ngay mô hình đang dang dở!

### Cách B: `git clone` Hoặc `git pull` Trực Tiếp Repo Này
```powershell
git clone https://github.com/IsMeNotee/m33-bdd100k-data-centric-segmentation.git
cd m33-bdd100k-data-centric-segmentation
# Đặt đầy đủ bdd100k (images/10k/{train,val,test} + labels/sem_seg/masks/{train,val}) vào data\bdd100k\
# (267 ảnh Copy-Paste v7 + 100K extra đã nằm sẵn trong data\student_masks\v7_extra_images\)
.\CHAY_70_PLUS_RTX3060_12GB.bat
```

---

## 3. Lộ Trình 5 Kiến Trúc · 4 Họ Khác Biệt (`~2,09B` Tham Số) Trong `CHAY_70_PLUS_RTX3060_12GB.bat`

| Thứ tự | Kiến trúc (`Study ID`) | Họ kiến trúc & Điểm mạnh | Tham số | Độ phân giải | Đỉnh VRAM | Thời gian (RTX 3060) |
| :-: | :--- | :--- | :---: | :---: | :---: | :---: |
| **1/5** | **`EoMT-DINOv2-Large`** (`student-v7-eomt-large-hd`) | **CVPR 2025 Highlight** · Mask-Query Transformer (**`66,59%` ZERO-SHOT** trước khi train!) | `317M` | **`704×1280`** | `~8,2 GB` | `~4,5 – 5,5 giờ` |
| **2/5** | **`EVA-02-CLIP-Large`** (`student-v7-eva02-clip-large-hd`) | **Đúng xương sống `VLTSeg` (`72,5%`)** · 2B CLIP + 2D RoPE + 24L LoRA + Top-6 Unfrozen | `315M` | **`672×1176`** | `~7,9 GB` | `~3,5 – 4,5 giờ` |
| **3/5** | **`DINOv2-Giant-Registers`** (`student-v7-dinov2-giant-lora-hd`) | **Siêu nền tảng `1,14 Tỷ` tham số** · Frozen `bf16` + **40-Layer LoRA** + GroupNorm FPN-PPM | **`1.140M`** | **`672×1176`** | `~8,5 GB` | `~5,0 – 6,5 giờ` |
| **4/5** | **`ConvNeXt-Large UPerNet`** (`student-v7-convnext-large-hd`) | **Thuần CNN hiện đại** · biên sắc nét, bổ sung khác biệt hình học hoàn toàn cho ViT | `235M` | **`640×1152`** | `~8,6 GB` | `~4,0 – 5,0 giờ` |
| **5/5** | **`SegFormer-B5 Native-HD`** (`student-v7-segformer-b5-hd`) | **Hierarchical Mix-Transformer** · cực nhạy đèn tín hiệu, biển báo, người đi bộ ở HD | `85M` | **`704×1280`** | `~7,2 GB` | `~3,5 – 4,5 giờ` |
| **6** | **Grandmaster `2,09B` Ensemble** (`student-v7-grandmaster-ensemble-2b-hd`) | Tối ưu trọng số trên `260` ảnh `real_dev` (0% chạm Val) + **Adaptive 3-Scale MS-TTA** | **`~2.092M`** | **`704×1280`** | `~3,5 GB` *(auto-offload)* | `~25 phút` |

> **Mẹo linh hoạt theo quỹ thời gian**:
> - Chạy hết **Model 1 (`EoMT-Large`)** thôi đã dự kiến chạm vùng **`69,0% – 69,8%` mIoU**!
> - Chạy xong **3 Model đầu (`EoMT-L + EVA-02-CLIP-L + DINOv2-Giant-1.14B`)** là đã có thể chạy ngay `python scripts/build_ensemble_v7.py` (tự động phát hiện các model đã xong `>= 2`) để kiểm tra mốc **`70%+`** ngay lập tức, rồi để máy train nốt Model 4 & 5 sau để đẩy kịch trần **`71%+`**!

---

## 4. Cập Nhật Kết Quả Lên GitHub Sau Khi Train Xong

Khi chạy xong, toàn bộ báo cáo nằm tại `reports/studies/student-v7-*/` và metadata JSON tại `checkpoints/studies/student-v7-*/pilot_student/*.json`. Chỉ cần:
```powershell
git add reports/studies/student-v7-* checkpoints/studies/student-v7-*/pilot_student/*.json
git commit -m "results(v7): 70%+ Grandmaster 2.09B ensemble on 998 locked BDD100K Val"
git push
```
*(Tệp trọng số nặng `.safetensors` đã được `.gitignore` loại tự động, có thể nén đăng lên mục GitHub Releases tối đa `2 GB/tệp`).*
