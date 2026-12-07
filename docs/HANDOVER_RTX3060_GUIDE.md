# Sổ Tay Kỹ Thuật Bàn Giao Huấn Luyện Tiếp Theo (Dataset `v6` · RTX 3060 12 GB VRAM)

> Tài liệu này dành cho đồng đội tiếp nhận dự án để đẩy thành tích vượt mốc **`65,97%` mIoU** hiện tại (đã đạt bằng `v5` trên RTX 2060 6GB) lên vùng **`~68%+` mIoU** bằng **Dataset `v6` (`1.245` ảnh)** ở **độ phân giải gốc HD (`bfloat16`)** trên **RTX 3060 12 GB VRAM**.

---

## 1. Bối Cảnh Bàn Giao (Đã Xong Gì — Việc Tiếp Theo Là Gì?)

| Hạng mục | Trạng thái | Ghi chú chi tiết |
| :--- | :---: | :--- |
| **Dataset `v5` (`1.020` ảnh) + Train `545M` Ensemble** | **Hoàn tất 100%** | Đạt **`65,97%` mIoU 19 lớp / `69,64%` 18 lớp / `94,11%` PixAcc** trên 998 Val. |
| **Dataset `v6` (`1.245` ảnh Super-Res + US-Ontology)** | **Hoàn tất 100%** | Đã duyệt mắt, kiểm toán `94,78%` khớp GT, `0%` rò rỉ Val, sẵn sàng nạp train. |
| **3 Cấu hình Native-HD `bfloat16` cho RTX 3060 12GB** | **Hoàn tất 100%** | Nằm sẵn trong `configs/rtx3060_12gb_*.json` + script `CHAY_FULL_RTX3060_12GB.bat`. |
| **Huấn luyện `658M` Native-HD Ensemble trên Dataset `v6`** | **Đang chờ bạn chạy!** | Chỉ cần GPU `>= 12 GB VRAM` (RTX 3060 / 3080 / 4060 Ti 16GB / Colab T4-L4). |

---

## 2. Hai Cách Chạy Cực Nhanh Từ A–Z

### Cách A: Tải Gói 1-Click Độc Lập Từ GitHub Releases *(Nhanh Nhất — Không Cần Kho 7K Train/Test)*
1. Mở trang **[Releases → `v6.0.0`](https://github.com/IsMeNotee/m33-bdd100k-data-centric-segmentation/releases/tag/v6.0.0)** của repo này và tải tệp **`M33_RTX3060_12GB_KIT.zip` (`159,8 MB`)**.
2. Giải nén sang ổ đĩa còn trống **`>= 25 GB`** (nên dùng ổ `D:`).
   > *Bên trong gói đã đóng sẵn toàn bộ `1.245` ảnh JPG huấn luyện tại `data/student_masks/v6_all_1250_images/` và nhãn CVAT tại `data/student_masks/student_curated_v6_1250_cvat.zip`.*
3. Copy thư mục `bdd100k` vào `data/bdd100k/` (tối thiểu chỉ cần có `data/bdd100k/images/10k/val/` và `data/bdd100k/labels/sem_seg/masks/val/` để chấm điểm tập khóa 998 Val).
4. Nhấp đúp **`CHAY_FULL_RTX3060_12GB.bat`** và để máy chạy qua đêm.

### Cách B: `git clone` Trực Tiếp Repo Này
1. Clone repo về máy:
   ```powershell
   git clone https://github.com/IsMeNotee/m33-bdd100k-data-centric-segmentation.git
   cd m33-bdd100k-data-centric-segmentation
   ```
2. Đặt đầy đủ thư mục `bdd100k` (`images/10k/{train,val,test}` và `labels/sem_seg/masks/{train,val}`) vào `data/bdd100k/`. *(Lưu ý: `150` ảnh ghép Copy-Paste và `17` ảnh tàu từ `100k/train` đã nằm sẵn trong `data/student_masks/v6_extra_images/` của repo).*
3. Nhấp đúp **`CHAY_FULL_RTX3060_12GB.bat`**, hoặc chạy từng bước theo bảng dưới đây.

---

## 3. Kế Hoạch 3 Kiến Trúc `658M` Native-HD Trên RTX 3060 (12 GB VRAM)

Kiến trúc Ampere của RTX 3060 hỗ trợ tăng tốc phần cứng **`bfloat16`** (ổn định số học hơn `fp16`, không tràn gradient với ViT/ConvNeXt lớn) và dung lượng `12 GB VRAM` đủ để huấn luyện ở **độ phân giải HD gần như nguyên gốc** (`batch_size=2 × grad_accum=4`, effective batch = `8`):

| Thứ tự | Kiến trúc (`Study ID`) | Số tham số | Độ phân giải | File cấu hình | Ước tính VRAM | Thời gian (RTX 3060) |
| :-: | :--- | :---: | :---: | :--- | :---: | :---: |
| **1/3** | `SegFormer-B5 Native-HD` (`student-v6-segformer-b5-hd`) | `84,6M` | **`704×1280`** | `configs/rtx3060_12gb_segformer_b5_704x1280.json` | `~7,5 GB` | `~1,8 – 2,2 giờ` |
| **2/3** | `DINOv2-Large UPerNet Native-HD` (`student-v6-dinov2-large-hd`) | `338,7M` | **`700×1260`** | `configs/rtx3060_12gb_dinov2_large_700x1260.json` | `~8,8 GB` | `~2,2 – 2,8 giờ` |
| **3/3** | `ConvNeXt-Large UPerNet HD` (`student-v6-convnext-large-hd`) | `234,0M` | **`640×1152`** | `configs/rtx3060_12gb_convnext_large_640x1152.json` | `~9,2 GB` | `~2,0 – 2,5 giờ` |
| **4** | **Hợp nhất `658M` SOTA Ensemble** (`student-v6-sota-ensemble-658m-hd`) | **`657,3M`** | **`704×1280`** | `scripts/build_ensemble_v6.py` | `~4,5 GB` | `~15 phút` |

> **Mẹo xử lý nhanh nếu có máy VRAM chật hơn (ví dụ 8–10 GB)**: Trong file `configs/rtx3060_12gb_*.json`, chỉ cần đổi `"batch_size": 1` và `"grad_accum_steps": 8` — giữ nguyên độ phân giải HD và chất lượng hội tụ!

---

## 4. Chạy Từng Lệnh Thủ Công (Nếu Muốn Quan Sát Từng Mô Hình)

```powershell
# Khởi tạo biến đường dẫn ảnh bổ sung (tự chọn v6_all_1250_images nếu dùng Kit, hoặc v6_extra_images nếu clone git)
$ST_IMGS = "data\student_masks\v6_extra_images"

# 1. SegFormer-B5 Native-HD (85M)
.\.venv\Scripts\python.exe scripts\run_study.py --study student-v6-segformer-b5-hd `
  --student-masks data\student_masks\student_curated_v6_1250_cvat.zip --student-images $ST_IMGS `
  --val-mode full10k --config configs\rtx3060_12gb_segformer_b5_704x1280.json `
  --skip-official-control --eval-tta --examples 8 --overwrite

# 2. DINOv2-Large UPerNet Native-HD (339M)
.\.venv\Scripts\python.exe scripts\run_study.py --study student-v6-dinov2-large-hd `
  --student-masks data\student_masks\student_curated_v6_1250_cvat.zip --student-images $ST_IMGS `
  --val-mode full10k --config configs\rtx3060_12gb_dinov2_large_700x1260.json `
  --skip-official-control --eval-tta --examples 8 --overwrite

# 3. ConvNeXt-Large UPerNet HD (234M)
.\.venv\Scripts\python.exe scripts\run_study.py --study student-v6-convnext-large-hd `
  --student-masks data\student_masks\student_curated_v6_1250_cvat.zip --student-images $ST_IMGS `
  --val-mode full10k --config configs\rtx3060_12gb_convnext_large_640x1152.json `
  --skip-official-control --eval-tta --examples 8 --overwrite

# 4. Tối ưu trọng số trên tập dev (0% chạm Val) & Chấm 658M Native-HD Ensemble trên 998 Val
.\.venv\Scripts\python.exe scripts\build_ensemble_v6.py --student-images $ST_IMGS

# 5. Mở giao diện M33 SegVision Dashboard để trực quan hóa & xuất báo cáo
.\.venv\Scripts\python.exe scripts\launch_demo.py
```

---

## 5. Quy Ước Báo Cáo & Cập Nhật Kết Quả Lên GitHub Sau Khi Train Xong

Khi cả 3 kiến trúc `v6` và bản `658M Ensemble` chạy xong:
1. Toàn bộ báo cáo tự động sinh nằm tại `reports/studies/student-v6-*/` (`summary.json`, `per_class_3way.csv`, `study_report.md`, `examples/`).
2. Chỉ cần `git add reports/studies/student-v6-* checkpoints/studies/student-v6-*/pilot_student/*.json` (`.gitignore` đã tự động loại bỏ các tệp trọng số `.safetensors` nặng trên 100 MB) rồi commit & push để cập nhật bảng xếp hạng trên trang chủ GitHub!
3. Các trọng số nặng `best/*.safetensors` có thể nén lại và đính kèm thêm vào mục **GitHub Releases** (hỗ trợ tối đa `2 GB / tệp`).
