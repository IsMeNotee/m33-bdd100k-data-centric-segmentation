# M33 · Báo Cáo Tăng Cường Dữ Liệu Object-Level Copy-Paste (`v4`)

## 1. Thiết Kế Chống Rò Rỉ & Quy Trình Cắt–Biến Đổi–Ghép
- **Nguồn vật thể & ảnh nền**: Trích xuất **100% nội bộ từ `233` ảnh `real_train`** (tuyệt đối không chạm vào `41` ảnh `dev` hay `998` ảnh `BDD100K 10K Val`).
- **Số ảnh ghép tạo thêm**: **96 ảnh** → tổng bộ dữ liệu **`370` ảnh** (`329` train + `41` dev thực), **đạt đủ `19/19` lớp `>= 50 ảnh`**!
- **Kỹ thuật tinh chỉnh vật thể khi dán**:
  1. Cắt đúng từng đối tượng liên thông (`connected component`); giữ nguyên cặp `rider + bicycle` và `rider + motorcycle` không tách rời.
  2. Lật ngang (`H-Flip`), xoay nhẹ (`±4,5°` cho vật đứng tự do), co giãn tỷ lệ (`0,80× – 1,18×`), giữ neo biên cho tàu hỏa/xe buýt chạm mép ảnh.
  3. Khớp nhóm ánh sáng (`day → day`, `dusk → dusk`, `night → night`) + cân chỉnh độ sáng/màu theo vùng đích.
  4. Làm mềm viền bằng **Gaussian Alpha Feathering** + tạo bóng tiếp đất nhẹ dưới bánh xe + kiểm tra **chống che lấp** các đối tượng tiền cảnh hiếm khác.

![So sánh cân bằng lớp trước và sau Copy-Paste](charts/01_copypaste_before_after_balance.png)

## 2. Thống Kê Trước & Sau Copy-Paste (Đủ 19/19 Lớp >= 50 Ảnh)

| # | Lớp | Số ảnh trước (274) | Số ảnh sau (370) | Đạt >= 50 | Tổng pixel trước | Tổng pixel sau | Tăng pixel |
|---:|---|---:|---:|:---:|---:|---:|---:|
| 0 | `road` | 274 | **370** | ✅ ĐẠT | 54,904,544 | 73,512,938 | +33.9% |
| 1 | `sidewalk` | 269 | **363** | ✅ ĐẠT | 6,867,377 | 9,053,473 | +31.8% |
| 2 | `building` | 270 | **365** | ✅ ĐẠT | 49,067,053 | 64,993,567 | +32.5% |
| 3 | `wall` | 131 | **183** | ✅ ĐẠT | 1,971,893 | 2,804,908 | +42.2% |
| 4 | `fence` | 195 | **261** | ✅ ĐẠT | 3,289,836 | 4,223,751 | +28.4% |
| 5 | `pole` | 274 | **370** | ✅ ĐẠT | 3,104,517 | 4,114,724 | +32.5% |
| 6 | `traffic light` | 182 | **250** | ✅ ĐẠT | 470,408 | 611,084 | +29.9% |
| 7 | `traffic sign` | 259 | **351** | ✅ ĐẠT | 995,561 | 1,405,367 | +41.2% |
| 8 | `vegetation` | 265 | **358** | ✅ ĐẠT | 37,166,219 | 49,634,160 | +33.5% |
| 9 | `terrain` | 124 | **173** | ✅ ĐẠT | 2,019,169 | 2,769,086 | +37.1% |
| 10 | `sky` | 262 | **354** | ✅ ĐẠT | 32,557,994 | 42,363,626 | +30.1% |
| 11 | `person` | 209 | **278** | ✅ ĐẠT | 1,483,204 | 1,904,462 | +28.4% |
| 12 | `rider` | 94 | **150** | ✅ ĐẠT | 448,323 | 821,660 | +83.3% |
| 13 | `car` | 269 | **364** | ✅ ĐẠT | 19,618,564 | 26,458,672 | +34.9% |
| 14 | `truck` | 147 | **201** | ✅ ĐẠT | 5,821,485 | 7,320,694 | +25.8% |
| 15 | `bus` | 118 | **173** | ✅ ĐẠT | 5,098,165 | 8,644,099 | +69.6% |
| 16 | `train` | 13 | **57** | ✅ ĐẠT | 510,091 | 2,322,433 | +355.3% |
| 17 | `motorcycle` | 73 | **127** | ✅ ĐẠT | 345,864 | 684,200 | +97.8% |
| 18 | `bicycle` | 104 | **157** | ✅ ĐẠT | 485,322 | 777,554 | +60.2% |

## 3. Ảnh Minh Họa Quy Trình Cắt–Ghép (4 Cột)
- Thư mục 15 thẻ minh họa 4 cột (`Ảnh nền | Vật thể cắt | Ảnh ghép | Mask mới`): `showcase_cards/`
- Thư mục 4 lưới duyệt toàn bộ 96 ảnh ghép: `qa_sheets/`
- Gói CVAT 1.1 tổng hợp sẵn sàng huấn luyện: `D:/AI-Projects/m33-bdd100k-segmentation/data/student_masks/student_curated_274_plus_cp96_cvat.zip`
- Thư mục ảnh bổ sung truyền qua `--student-images`: `D:/AI-Projects/m33-bdd100k-segmentation/data/student_masks/aug_copypaste_v4/images`
