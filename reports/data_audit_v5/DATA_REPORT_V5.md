# Báo Cáo Dữ Liệu Tinh Tuyển M33 v5 (`1.020` Ảnh = `900` Thực + `120` Smart Copy-Paste)

- **Tổng số ảnh huấn luyện + dev**: **`1020` ảnh** (`900` video độc lập thực tế + `120` ảnh ghép Copy-Paste có kiểm soát ánh sáng/viền).
- **Cam kết học thuật**: **0% sử dụng nhãn gốc BDD100K** trong quá trình chọn ảnh & tạo mask; **0% rò rỉ dữ liệu** với 998 ảnh BDD100K 10K Val (kiểm tra kép bằng cả ID và SHA-256).
- **Độ đồng thuận nội bộ 2 mô hình nền tảng (`Mapillary + Cityscapes`)**: trung bình **`93.80%`**, độ phủ nhãn **`88.77%`**.
- **Kiểm định hậu kỳ (read-only) so với nhãn chuẩn UC Berkeley trên 900 ảnh**: trung vị khớp từng pixel đạt **`94.75%`** (trung bình `92.05%`, `738/900` ảnh khớp `>= 90%`, mIoU vùng vẽ đạt **`64.72%`**).
- **Phân bố ánh sáng & cảnh thực tế khó**: Ban ngày `650` ảnh, Chạng vạng `167` ảnh, Ban đêm `83` ảnh (`27.8%` là điều kiện ánh sáng yếu/khó).

## Thống Kê Số Ảnh Theo 19 Lớp (Trước & Sau Smart Copy-Paste)

| ID | Lớp BDD100K | Ảnh thực (`900`) | Ảnh Copy-Paste (`+120`) | Tổng (`1.020`) | Trạng thái (`>=50`) |
|---:|:---|---:|---:|---:|:---:|
| 0 | `road` | 900 | 120 | **1020** | PASS |
| 1 | `sidewalk` | 870 | 116 | **986** | PASS |
| 2 | `building` | 891 | 119 | **1010** | PASS |
| 3 | `wall` | 347 | 52 | **399** | PASS |
| 4 | `fence` | 556 | 60 | **616** | PASS |
| 5 | `pole` | 895 | 120 | **1015** | PASS |
| 6 | `traffic light` | 588 | 80 | **668** | PASS |
| 7 | `traffic sign` | 826 | 110 | **936** | PASS |
| 8 | `vegetation` | 867 | 115 | **982** | PASS |
| 9 | `terrain` | 371 | 47 | **418** | PASS |
| 10 | `sky` | 871 | 117 | **988** | PASS |
| 11 | `person` | 685 | 94 | **779** | PASS |
| 12 | `rider` | 275 | 82 | **357** | PASS |
| 13 | `car` | 895 | 116 | **1011** | PASS |
| 14 | `truck` | 386 | 47 | **433** | PASS |
| 15 | `bus` | 319 | 48 | **367** | PASS |
| 16 | `train` | 29 | 44 | **73** | PASS |
| 17 | `motorcycle` | 217 | 71 | **288** | PASS |
| 18 | `bicycle` | 363 | 84 | **447** | PASS |
