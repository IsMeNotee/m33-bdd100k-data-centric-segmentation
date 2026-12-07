# Môi Trường, Cấu Trúc Thư Viện & Cẩm Nang Vận Hành

Tài liệu ghi nhận chính xác môi trường Python, phiên bản thư viện đã kiểm chứng, cấu hình phần cứng/VRAM, cơ chế cache offline và cách xử lý các lỗi thường gặp.

---

## 1. Phần Cứng & Runtime Đã Kiểm Chứng

| Thành phần | Giá trị thực tế đã chạy thành công |
|---|---|
| Hệ điều hành | Windows 11 (PowerShell) |
| Python | `3.11.9` |
| GPU | **NVIDIA GeForce RTX 3050 Laptop GPU** (~4 GB VRAM, CUDA `12.8`) |
| Môi trường `.venv` đang dùng | Dùng chung `D:\VisualCode\m33-semantic-segmentation\.venv\Scripts\python.exe` (tự nhận diện qua `m33/bootstrap.py`, `run-demo.cmd`, `.vscode/settings.json`) |
| Lưu ý VRAM 4 GB | `384×672`: `batch_size=4, grad_accum_steps=2` (~2,4 GB VRAM).<br>`448×768`: `batch_size=2, grad_accum_steps=4` (~3,1 GB VRAM, AMP `fp16` bật). |

---

## 2. Cấu Trúc Thư Viện Python (Verified Stack)

Toàn bộ các gói dưới đây đã được kiểm tra thực tế đang hoạt động ổn định trong `.venv`:

| Thư viện | Phiên bản kiểm chứng | Vai trò trong dự án | Module sử dụng |
|---|---:|---|---|
| `torch` | `2.11.0+cu128` | Nền tảng Tensor, AMP (`torch.autocast`), CUDA training & inference | `model.py`, `trainer.py`, `inference.py` |
| `transformers` | `4.57.6` | Nạp kiến trúc & trọng số `SegformerForSemanticSegmentation` | `model.py` |
| `safetensors` | `0.8.0` | Định dạng lưu/nạp checkpoint `model.safetensors` an toàn & nhanh | `model.py`, `study_adapter.py` |
| `huggingface_hub` | `0.36.2` | Quản lý cache cục bộ tại `checkpoints/.cache/` | `model.py` |
| `numpy` | `2.4.6` | Xử lý mask `uint8`, ma trận nhầm lẫn `19×19`, overlay RGB, Copy-Paste | Hầu hết các module trong `m33/` |
| `pillow` (`PIL`) | `13.0.0` | Đọc/ghi ảnh JPG/PNG, resize mask nearest-neighbor, ghép panel | `dataset.py`, `importer.py`, `trainer.py`, `inference.py`, `visualize.py` |
| `opencv-python-headless` | `5.1.0.95` | Đọc Video/Webcam (`VideoCapture`), ghi MP4 (`VideoWriter`), resize nhanh | `inference.py`, `video.py` |
| `matplotlib` | `3.11.2` | Xuất biểu đồ PNG báo cáo (`Agg`) & vẽ biểu đồ nhúng trang Analytics (`TkAgg`) | `reporting.py`, `demo_app.py` |
| `customtkinter` | `6.0.0` | Framework giao diện Desktop hiện đại Sáng/Tối **M33 SegVision** | `demo_app.py` |
| `darkdetect` | `0.8.0` | Tự động hỗ trợ theme Sáng/Tối cho CustomTkinter | `customtkinter` |
| `tqdm` | `4.70.1` | Thanh tiến độ huấn luyện và đánh giá trên Terminal | `trainer.py` |

> **Lưu ý quan trọng về thư viện**:
> - Dự án **không** dùng `torchvision` (toàn bộ transform/augmentation viết thuần bằng `PIL` + `NumPy` + `torch.nn.functional` để nhẹ và dễ kiểm soát mask `NEAREST`).
> - Dự án dùng `opencv-python-headless` thay vì `opencv-python` đầy đủ để tránh xung đột GUI với Tkinter/CustomTkinter — do đó **không gọi** `cv2.imshow()`.

---

## 3. Cơ Chế Tự Chuyển `.venv` & Chạy Offline

### 3.1. Cơ chế `m33/bootstrap.py`
Mọi script trong `scripts/` đều gọi `ensure_project_venv(__file__)` ngay đầu file. Khi bạn lỡ chạy `python scripts/launch_demo.py` từ một Python hệ thống hoặc một `.venv` khác bị thiếu gói (`torch`, `customtkinter`, `transformers`, ...), `bootstrap.py` tự động tìm theo thứ tự:
1. `<PROJECT_ROOT>\.venv\Scripts\python.exe` *(nếu bạn đã chạy `setup-env.cmd` tạo `.venv` riêng)*
2. `..\m33-semantic-segmentation\.venv\Scripts\python.exe` *(môi trường chuẩn đang chia sẻ)*

và tự khởi chạy lại tiến trình bằng đúng interpreter chuẩn.

### 3.2. Dựng `.venv` hoàn toàn độc lập (khi chuyển máy khác)
Chạy trực tiếp `setup-env.cmd` hoặc lệnh PowerShell:
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu128
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3.3. Cache HuggingFace Offline
- Trọng số nền `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (revision `21b3847fae21ddee674abd31129307b6a1235bd9`) đã được lưu sẵn trong `checkpoints/.cache/`.
- `m33/model.py` ưu tiên `local_files_only=True` từ `checkpoints/.cache/` nên chạy 100% offline không cần internet.
- Nếu phiên sau muốn thử backbone mới (vd `nvidia/segformer-b1-finetuned-cityscapes-1024-1024`), chỉ cần bỏ `HF_HUB_OFFLINE=1` ở lần tải đầu tiên để cache tự lưu vào `checkpoints/.cache/`.

---

## 4. Cẩm Nang Lệnh CLI Chuẩn

Tất cả lệnh chạy từ thư mục gốc `D:\VisualCode\m33-bdd100k-segmentation` (chỉ cần dùng `python` vì `bootstrap.py` tự chuyển `.venv`, hoặc gọi trực tiếp qua VS Code **Terminal → Run Task…**):

```powershell
# 1. Chấm Baseline (mặc định 384x672; thêm --config configs\study_10k_v2.json để chấm 448x768)
python scripts/run_baseline.py

# 2. Kiểm toán QC nhanh chất lượng mask học viên (mù vs mask chính thức)
python scripts/audit_masks.py --student-masks "data\student_masks\student_100_cvat.zip" --out-dir "reports\mask_audit_100"

# 3. Chạy đối chứng 3 chiều bản v1 (384x672, 20 epochs)
python scripts/run_study.py --study student-100 --student-masks "data\student_masks\student_100_cvat.zip" --overwrite

# 4. Chạy đối chứng 3 chiều bản v2 (448x768 + RFS + Copy-Paste + Domain Aug + Upward MS-TTA)
python scripts/run_study.py --config configs\study_10k_v2.json --study student-100-v2 --student-masks "data\student_masks\student_100_cvat.zip" --eval-tta --overwrite

# 5. Mở giao diện Demo M33 SegVision
python scripts/launch_demo.py
# Hoặc nhấp đúp: run-demo.cmd
```

---

## 5. Danh Sách Lỗi Đã Gặp & Cách Xử Lý (Troubleshooting)

| Triệu chứng / Lỗi | Nguyên nhân | Cách xử lý đã áp dụng / cần nhớ |
|---|---|---|
| `ModuleNotFoundError: No module named 'customtkinter'` | Terminal VS Code đang kích hoạt một `.venv` khác không có `customtkinter` | Đã xử lý tự động qua `m33/bootstrap.py` (`required=("customtkinter", ...)` trong `launch_demo.py`). Nếu tạo `.venv` mới, cài đủ `requirements.txt`. |
| Không ghép được ảnh–mask BDD100K (`tổng=0`) | File mask chính thức có hậu tố `_train_id.png` còn ảnh là `.jpg` | Luôn dùng `normalize_image_id()` trong `m33/dataset.py`. |
| `ValueError: Invalid class ID on an evaluated pixel` khi chạy audit mask | Mask học viên có pixel chưa vẽ (`255`) nằm trên pixel có nhãn của GT chính thức | Đã sửa trong `m33/importer.py`: tính riêng `all_pixels` (coi `255` là miss/FN) và `labeled_only` (chỉ tính vùng học viên đã vẽ). |
| Cảnh báo `lr_scheduler.step() before optimizer.step()` | AMP GradScaler bỏ qua bước update khi gặp gradient overflow (`inf/nan`) | Đã sửa trong `m33/trainer.py`: chỉ gọi `scheduler.step()` khi `scaler.get_scale() >= prev_scale`. |
| `CUDA out of memory` khi tăng độ phân giải (vd `512×896` hoặc SegFormer-B1/B2) | VRAM GPU Laptop 4 GB bị vượt ngưỡng | Giảm `batch_size` xuống `1` hoặc `2` và tăng `grad_accum_steps` tương ứng (giữ `batch_size × grad_accum_steps = 8`). |
| Cảnh báo `customtkinter... Preferred drawing method 'font_shapes' can not be used` | Cảnh báo vô hại của CustomTkinter trên Windows khi chưa đăng ký font icon tùy chỉnh | Bỏ qua hoàn toàn, không ảnh hưởng giao diện hay chức năng. |
