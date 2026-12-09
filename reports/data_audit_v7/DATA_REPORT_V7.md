# Báo Cáo Dữ Liệu Quy Mô Lớn M33 v7 (`3500` Ảnh · Active Night/Rain Rescue + Ego-Hood Zero-Leak)

- **Quy mô**: **`3500` ảnh** (`3250` video thực độc lập từ `10k/train + 10k/test + 100k/train` + `250` ảnh ghép phối cảnh mặt đường).
- **Phân bố ánh sáng thực**: Ban ngày `2111` (`65.0%`) · Chạng vạng/Mưa `886` (`27.3%`) · Ban đêm `253` (`7.8%`).
- **Kiểm định hậu kỳ so với nhãn gốc UC Berkeley (`2463` ảnh `10k/train`)**: trung vị khớp pixel đạt **`94.54%`** (`79.6%` ảnh `>= 90%`, mIoU vùng vẽ `61.19%`), **0% rò rỉ 998 Val (0 ID · 0 Clip · 0 SHA-256)**.
- **Kiểm toán vùng xe tự hành (Ego-Hood Zero-Leak)**: **`92.70%`** pixel nắp capo được xóa sạch về `255 IGNORE`, tỷ lệ lọt `car` giảm xuống chỉ còn **`0.44%`**.

| ID | Lớp BDD100K | Ảnh thực (`Real`) | Ảnh Copy-Paste (`+CP`) | Tổng (`v7`) | Tỷ trọng Pixel | Trạng thái (`>=100`) |
|---:|:---|---:|---:|---:|---:|:---:|
| 0 | `road` | 3244 | 250 | **3494** | `25.84%` | PASS |
| 1 | `sidewalk` | 3098 | 233 | **3331** | `3.01%` | PASS |
| 2 | `building` | 3200 | 241 | **3441** | `19.33%` | PASS |
| 3 | `wall` | 1776 | 146 | **1922** | `0.93%` | PASS |
| 4 | `fence` | 2262 | 170 | **2432** | `1.55%` | PASS |
| 5 | `pole` | 3222 | 246 | **3468** | `1.33%` | PASS |
| 6 | `traffic light` | 2104 | 160 | **2264** | `0.20%` | PASS |
| 7 | `traffic sign` | 2979 | 224 | **3203** | `0.48%` | PASS |
| 8 | `vegetation` | 3180 | 243 | **3423** | `16.50%` | PASS |
| 9 | `terrain` | 1655 | 127 | **1782** | `0.90%` | PASS |
| 10 | `sky` | 3174 | 244 | **3418** | `17.43%` | PASS |
| 11 | `person` | 2038 | 167 | **2205** | `0.46%` | PASS |
| 12 | `rider` | 477 | 166 | **643** | `0.06%` | PASS |
| 13 | `car` | 3209 | 245 | **3454** | `9.55%` | PASS |
| 14 | `truck` | 1478 | 117 | **1595** | `1.43%` | PASS |
| 15 | `bus` | 816 | 53 | **869** | `0.74%` | PASS |
| 16 | `train` | 23 | 81 | **104** | `0.09%` | PASS |
| 17 | `motorcycle` | 406 | 136 | **542** | `0.09%` | PASS |
| 18 | `bicycle` | 643 | 153 | **796** | `0.09%` | PASS |
