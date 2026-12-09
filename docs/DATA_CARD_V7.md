# Data Card — M33 BDD100K Grandmaster Curated Dataset `v7` (`3.500` Images)

> **Mục tiêu thiết kế**: Tối đa hóa năng lực học ở quy mô dữ liệu lớn (**`2,8×` `v6`**, **`35×` `v2`**) để phối hợp với tổ hợp 4 họ kiến trúc **`~2,09B` tham số** (`EoMT-DINOv2-Large` + `EVA-02-CLIP-Large` + `DINOv2-Giant-1.14B` + `ConvNeXt-Large` + `SegFormer-B5`) vượt mốc **`70%+` mIoU** trên tập khóa 998 Val bằng **0% nhãn gốc `train` BDD100K**.

---

## 1. Hồ Sơ Nguồn Gốc & Quản Trị Dữ Liệu (Dataset Lineage & Governance)

| Thuộc tính | Giá trị kiểm chứng (`v7`) |
| :--- | :--- |
| **Tên bộ dữ liệu** | `student_curated_v7_3500_cvat.zip` (`38.54 MB`) |
| **Tổng số mẫu** | **`3.500` ảnh** (`3.250` video thực độc lập + `250` ảnh Road-Plane Copy-Paste v7) |
| **Phân chia huấn luyện / dev nội bộ (`seed=33`)** | `3.240` ảnh `train` (`2.990` thực + `250` CP) · **`260` ảnh `real_dev`** (0% ảnh ghép) |
| **Nguồn khung hình gốc (100% BDD100K)** | `10k/train`: `2.463` · `10k/test`: `772` · `100k/train`: `15` |
| **Phân bố điều kiện ánh sáng (Active Night/Rain Rescue)** | Ban ngày `2.111` (`65.0%`) · Chạng vạng/Mưa `886` (`27.3%`) · Ban đêm `253` (`7.8%`) |
| **Độ phủ pixel có nhãn sạch (`Mean Labeled Coverage`)** | **`89.09%`** (vùng mờ/bất đồng & mui xe tự hành để `255 IGNORE`) |
| **Kiểm toán vùng xe tự hành (`Ego-Hood Zero-Leak`)** | **`92.70%`** pixel mui xe xóa sạch về `255` · Tỷ lệ lọt `car` giảm xuống chỉ còn **`0.44%`** (so với `0,83%` ở `v6`) |
| **Kiểm toán hậu kỳ vs UC Berkeley GT (`2.463` ảnh `10k/train`)** | Trung vị khớp pixel: **`94.54%`** · Trung bình: **`91.70%`** · Ảnh `>=90%`: **`79.6%`** · mIoU vùng vẽ: **`61.19%`** |
| **Kiểm tra chống rò rỉ tập khóa 998 Val** | **`0` trùng ID · `0` trùng Video Clip Prefix · `0` trùng SHA-256** |
| **Tỷ lệ dùng nhãn gốc `train` BDD100K để train** | **`0,00%`** (chỉ đọc hậu kỳ ở Bước 5 sau khi đã đóng băng tập dữ liệu) |

---

## 2. Những Nâng Cấp Cốt Lõi Từ `v6` (`1.245` ảnh · `67,79%`) Lên `v7` (`3.500` ảnh · Target `70%+`)

1. **Mở rộng quy mô dữ liệu sạch gấp `2,8×`**: Bổ sung `+2.155` video thực độc lập (tuyển chọn Active Learning từ `10k/train` & `10k/test` chưa dùng) bằng cùng động cơ **Dual-AI Super-Resolution `832×1472` + HFlip-TTA + US-Ontology** đã giúp `v6` vượt kỷ lục ConvNeXt & CVPR 2024.
2. **Cứu cảnh Ban đêm & Chạng vạng/Mưa (`Active Night/Rain Rescue`)**: Chủ động săn thêm **`+133` video ban đêm** và **`+298` video chạng vạng/râm mưa** để khắc phục điểm yếu lớn nhất trên 998 Val (`night ~53–56%`, `rainy ~57–60%`), cùng **`+1.724` cảnh giàu lớp khó** (`wall`, `fence`, `terrain`, `truck`, `rider`, `motorcycle`, `bicycle`, `traffic light`).
3. **Bộ lọc Xóa Sạch Nắp Capo Xe Tự Hành (`Ego-Hood Zero-Leak Filter`)**: Xử lý triệt để hiện tượng `0,83%` lọt nắp capo bóng/cong sang lớp `car (13)` từng bị phát hiện khi kiểm tra trực quan trên UI — áp dụng đồng thời ngưỡng xác suất `p_ego >= 0,20` ở dải `22%` đáy ảnh và bộ kiểm tra hình học khối chạm đáy (`w >= 42%`, `w/h >= 3,0`, `mean_p_ego >= 0,08`).
4. **Tăng cường Road-Plane Perspective-Aware Copy-Paste `v7` (`+250` ảnh)**: Cắt 100% từ tập `real_train` (`0%` chạm `dev`/`val`), đảm bảo **19/19 lớp đều vượt chuẩn `>= 100` ảnh/lớp**.

---

## 3. Phân Bố Chi Tiết 19 Lớp (`v7` — `3.500` Ảnh)

| ID | Lớp BDD100K | `v6` (`1.245`) | `v7` Thực (`Real`) | `v7` Copy-Paste (`+CP`) | **Tổng `v7` (`3.500`)** | Hệ số tăng (`v7 / v6`) | Tỷ trọng Pixel `v7` |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `road` | 1,245 | 3,244 | +250 | **3,494** | `×2.81` | `25.84%` |
| `1` | `sidewalk` | 1,210 | 3,098 | +233 | **3,331** | `×2.75` | `3.01%` |
| `2` | `building` | 1,234 | 3,200 | +241 | **3,441** | `×2.79` | `19.33%` |
| `3` | `wall` | 556 | 1,776 | +146 | **1,922** | `×3.46` | `0.93%` |
| `4` | `fence` | 834 | 2,262 | +170 | **2,432** | `×2.92` | `1.55%` |
| `5` | `pole` | 1,237 | 3,222 | +246 | **3,468** | `×2.80` | `1.33%` |
| `6` | `traffic light` | 843 | 2,104 | +160 | **2,264** | `×2.69` | `0.20%` |
| `7` | `traffic sign` | 1,158 | 2,979 | +224 | **3,203** | `×2.77` | `0.48%` |
| `8` | `vegetation` | 1,213 | 3,180 | +243 | **3,423** | `×2.82` | `16.50%` |
| `9` | `terrain` | 545 | 1,655 | +127 | **1,782** | `×3.27` | `0.90%` |
| `10` | `sky` | 1,214 | 3,174 | +244 | **3,418** | `×2.82` | `17.43%` |
| `11` | `person` | 919 | 2,038 | +167 | **2,205** | `×2.40` | `0.46%` |
| `12` | `rider` | 412 | 477 | +166 | **643** | `×1.56` | `0.06%` |
| `13` | `car` | 1,235 | 3,209 | +245 | **3,454** | `×2.80` | `9.55%` |
| `14` | `truck` | 613 | 1,478 | +117 | **1,595** | `×2.60` | `1.43%` |
| `15` | `bus` | 392 | 816 | +53 | **869** | `×2.22` | `0.74%` |
| `16` | `train` | 78 | 23 | +81 | **104** | `×1.33` | `0.09%` |
| `17` | `motorcycle` | 338 | 406 | +136 | **542** | `×1.60` | `0.09%` |
| `18` | `bicycle` | 493 | 643 | +153 | **796** | `×1.61` | `0.09%` |
