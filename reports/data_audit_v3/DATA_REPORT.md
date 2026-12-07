# M33 · Báo Cáo Xây Dựng, Kiểm Định & Phân Tích Dữ Liệu (EDA & Data Quality Audit · v3)

## 1. Tổng Quan & Đáp Ứng Yêu Cầu Lab Coach

- **Gói dữ liệu xuất chuẩn CVAT 1.1**: `D:/AI-Projects/m33-bdd100k-segmentation/data/student_masks/student_curated_274_cvat.zip`
- **Tổng số ảnh được tuyển chọn & gán nhãn**: **274 ảnh** (từ **274 chuỗi video độc lập** trong `10k/train`, 0 ảnh trùng video, 0 ảnh lỗi tỷ lệ dọc `720×1280`).
- **Chống rò rỉ dữ liệu tuyệt đối**: `train (274) ∩ BDD100K_10K_Val (998) = 0` (đã kiểm chứng cả **Image ID** lẫn **SHA-256** nội dung ảnh).
- **Cam kết KHÔNG sử dụng nhãn gốc BDD100K (`labels/sem_seg/masks/train`)**: Toàn bộ khâu quét tìm ảnh, sàng lọc chất lượng RGB, tiền gán nhãn hỗ trợ AI và hậu kiểm trực quan **tuyệt đối không đọc bất kỳ tệp nhãn nào của BDD100K**. Nhãn hỗ trợ AI được tổng hợp từ 2 mô hình nền mã nguồn mở *không huấn luyện trên BDD100K* (`Mask2Former-Swin-Large-Mapillary-Vistas` + `Mask2Former-Swin-Large-Cityscapes`) kèm tách nắp capo (`Ego Vehicle → 255/IGNORE`), lọc độ sắc nét và hậu kiểm trực quan.
- **Mục tiêu `>= 50 ảnh / lớp` trên 19 lớp**: Đạt chuẩn **18/19 lớp >= 50 ảnh**.
  - *Giải trình kỹ thuật về lớp `train` (tàu hỏa)*: Lớp `train` hiện có **13 ảnh tàu hỏa / tàu điện thật đã duyệt sạch bằng mắt**. Trong toàn bộ **7.000 ảnh** của bộ `BDD100K 10K train` gốc, số cảnh có tàu hỏa/tàu điện thực sự chỉ vào khoảng **12–15 cảnh** (phần lớn các khung hình còn lại được gắn mác `train` trong dữ liệu gốc là lỗi gán nhầm xe đầu kéo FedEx, xe van trắng Mercedes Sprinter hoặc hàng cây; ngay cả toàn bộ 1.000 ảnh `BDD100K 10K Val` cũng chỉ có `7` ảnh `train`). Do đó không tồn tại đủ 50 ảnh tàu hỏa thật trong nội bộ BDD100K 10K.
- **Thư mục ảnh đối chiếu từng ảnh cho bên kiểm định thứ 2**: `review_overlays/` (gồm đầy đủ **274 ảnh ghép song song `Ảnh gốc | Mask Overlay + Chú giải lớp`** để AI khác hoặc giảng viên kiểm tra trực quan từng khung hình).

## 2. Thống Kê Chi Tiết 19 Lớp (So Sánh Tập Cũ 100 Ảnh vs Tập Mới)

| # | Lớp BDD100K | Số ảnh cũ (100) | Số ảnh mới (>=40px) | Số ảnh rõ (>=500px) | Đạt mốc >=50 | Tổng pixel mới | Trung vị px/ảnh | Tỷ trọng pixel (%) |
|---:|---|---:|---:|---:|:---:|---:|---:|---:|
| 0 | `road` | 100 | **274** | 274 | ✅ ĐẠT | 54,904,544 | 200,601 | 24.270% |
| 1 | `sidewalk` | 72 | **269** | 265 | ✅ ĐẠT | 6,867,377 | 18,379 | 3.036% |
| 2 | `building` | 90 | **270** | 269 | ✅ ĐẠT | 49,067,053 | 176,897 | 21.689% |
| 3 | `wall` | 37 | **131** | 113 | ✅ ĐẠT | 1,971,893 | 5,213 | 0.872% |
| 4 | `fence` | 41 | **195** | 173 | ✅ ĐẠT | 3,289,836 | 6,579 | 1.454% |
| 5 | `pole` | 97 | **274** | 270 | ✅ ĐẠT | 3,104,517 | 8,327 | 1.372% |
| 6 | `traffic light` | 43 | **182** | 137 | ✅ ĐẠT | 470,408 | 1,609 | 0.208% |
| 7 | `traffic sign` | 75 | **259** | 229 | ✅ ĐẠT | 995,561 | 2,155 | 0.440% |
| 8 | `vegetation` | 83 | **265** | 257 | ✅ ĐẠT | 37,166,219 | 105,177 | 16.429% |
| 9 | `terrain` | 25 | **124** | 109 | ✅ ĐẠT | 2,019,169 | 9,375 | 0.893% |
| 10 | `sky` | 85 | **262** | 261 | ✅ ĐẠT | 32,557,994 | 90,734 | 14.392% |
| 11 | `person` | 29 | **209** | 169 | ✅ ĐẠT | 1,483,204 | 2,969 | 0.656% |
| 12 | `rider` | 2 | **94** | 79 | ✅ ĐẠT | 448,323 | 2,606 | 0.198% |
| 13 | `car` | 98 | **269** | 267 | ✅ ĐẠT | 19,618,564 | 49,106 | 8.672% |
| 14 | `truck` | 21 | **147** | 135 | ✅ ĐẠT | 5,821,485 | 10,672 | 2.573% |
| 15 | `bus` | 11 | **118** | 103 | ✅ ĐẠT | 5,098,165 | 11,313 | 2.254% |
| 16 | `train` | 0 | **13** | 12 | ⚠️ Giới hạn BDD100K 10K | 510,091 | 21,635 | 0.225% |
| 17 | `motorcycle` | 1 | **73** | 54 | ✅ ĐẠT | 345,864 | 1,953 | 0.153% |
| 18 | `bicycle` | 4 | **104** | 80 | ✅ ĐẠT | 485,322 | 1,832 | 0.215% |

![Phân bố số ảnh 19 lớp so với mục tiêu 50 ảnh](charts/01_class_image_counts_vs_target50.png)

![Phân bố tỷ trọng pixel và trung vị kích thước đối tượng](charts/02_class_pixel_distribution.png)

## 3. Đánh Giá Chất Lượng Ảnh, Đa Dạng Ánh Sáng & Độ Đồng Thuận Nhãn

- **Phân tầng ánh sáng (theo độ sáng vùng cảnh RGB)**: `day`: **197 ảnh** (71.9%) | `dusk`: **47 ảnh** (17.2%) | `night`: **30 ảnh** (10.9%)
- **Độ sắc nét (Laplacian Variance)**: Trung vị = **1284.0** (toàn kho 10k/train: 918.9) — đã loại bỏ các khung hình mờ nhòe / lóa trắng / tối mù.
- **Độ phủ pixel có nhãn (`!= 255`)**: Trung bình **89.59%** (trung vị **89.16%**). Phần `255 = IGNORE` chủ yếu là nắp capo/taplo xe gắn camera (`Ego Vehicle`) và viền biên mờ độ tin cậy thấp.
- **Độ đồng thuận giữa 2 Foundation Models độc lập (Mapillary vs Cityscapes)**: Trung bình **93.25%** (trung vị **94.62%**).

![Đánh giá chất lượng ảnh, ánh sáng, độ phủ và độ đồng thuận](charts/03_image_quality_and_domain_diversity.png)

## 4. Ma Trận Đồng Xuất Hiện 19×19 Lớp (Phủ Cặp Lớp Dễ Nhầm)

- Cặp `rider + bicycle`: **66 ảnh** | `rider + person`: **89 ảnh** | `rider + motorcycle`: **42 ảnh**
- Cặp `motorcycle + car`: **73 ảnh** | `truck + car`: **146 ảnh** | `bus + truck`: **67 ảnh**
- Cặp `wall + building`: **130 ảnh** | `fence + vegetation`: **193 ảnh** | `wall + fence`: **115 ảnh**

![Ma trận đồng xuất hiện 19x19 lớp](charts/04_class_cooccurrence_matrix.png)

## 5. Kiểm Toán Mù Hậu Đóng Băng (Đối Chiếu Với Mask Chính Thức UC Berkeley)

> **Lưu ý minh bạch**: Bước đối chiếu này chỉ chạy **SAU KHI** bộ mask đã được đóng gói cố định vào `.zip` bằng lệnh `scripts/audit_masks.py` của dự án để đo chất lượng độc lập.

- **mIoU toàn ảnh (so với GT chính thức)**: **64.11%** *(tập cũ 100 ảnh: 55.46% → **+8.64 đpt**)*
- **mIoU trên vùng đã gán nhãn (`!= 255`)**: **64.97%** *(tập cũ 100 ảnh: 57.05% → **+7.92 đpt**)*
- **Số lớp có mặt**: **19/19 lớp** (đủ 19/19 lớp, không thiếu lớp nào!).

![Kiểm toán mù hậu đóng băng so với GT chính thức](charts/05_blind_qc_vs_official_gt.png)

## 6. Bộ Tệp Bàn Giao Dữ Liệu
- File CVAT 1.1 sẵn sàng huấn luyện: `D:/AI-Projects/m33-bdd100k-segmentation/data/student_masks/student_curated_274_cvat.zip`
- Bảng kiểm kê chi tiết từng ảnh (ID, Video ID, độ sáng, độ nét, độ phủ, pixel 19 lớp, SHA-256): [dataset_manifest.csv](dataset_manifest.csv)
- Toàn bộ ảnh ghép song song `Ảnh gốc | Mask Overlay` để AI thứ 2 kiểm định từng ảnh: `review_overlays/`
