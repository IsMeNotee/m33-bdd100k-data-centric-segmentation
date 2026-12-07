# Đặt gói export mask học viên tuần 1 vào thư mục này

Hệ thống chấp nhận **mọi định dạng export phổ biến**:
1. **File CVAT `.zip`** xuất theo định dạng **Segmentation mask 1.1** (bên trong có `labelmap.txt` và `SegmentationClass/*.png`).
2. **Thư mục CVAT đã giải nén** (chứa `labelmap.txt` + `SegmentationClass/`).
3. **Thư mục chứa trực tiếp ảnh PNG mask** (8-bit train-ID `0..18`, `255` bỏ qua, hoặc PNG màu RGB theo bảng màu BDD100K/Cityscapes).

## Checklist 3 lỗi gán nhãn cần tránh trên CVAT
- Không gộp `sidewalk` (vỉa hè) và `terrain` (đất/cỏ) vào `road` (mặt đường).
- Không gộp `wall` (tường), `pole` (cột) và `vegetation` (cây cối) vào `building` (công trình).
- Gán đầy đủ các đối tượng nhỏ (`traffic light`, `traffic sign`, `person`, `rider`, `bicycle`, `motorcycle`) khi chúng xuất hiện rõ trên ảnh.

## Lệnh chạy ngay sau khi đặt file vào đây

1. **Kiểm toán QC nhanh (~5 giây, không cần GPU)** trước khi train:
   ```powershell
   & ..\m33-semantic-segmentation\.venv\Scripts\python.exe -X utf8 -B -u scripts\audit_masks.py --student-masks "data\student_masks\week1_cvat.zip"
   ```
2. **Chạy trọn luồng đối chứng 3 chiều** (Baseline vs Mask học viên vs Mask chính thức):
   ```powershell
   & ..\m33-semantic-segmentation\.venv\Scripts\python.exe -X utf8 -B -u scripts\run_study.py --study week1-team --student-masks "data\student_masks\week1_cvat.zip"
   ```
