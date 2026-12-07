# Báo Cáo Dữ Liệu Tinh Tuyển Hoàn Hảo M33 v6 (`1245` Ảnh · Super-Res `832×1472` + US-Ontology)

- **Quy mô**: **`1245` ảnh** (`1095` video thực độc lập từ `10k/train + 10k/test + 100k/train` + `150` ảnh ghép phối cảnh mặt đường).
- **Lớp siêu hiếm `train`**: tăng vọt lên **`23` video tàu/tàu điện/cable-car thật đã duyệt bằng mắt 100%** + `55` ảnh ghép = **`78` ảnh** (loại bỏ hoàn toàn nhận nhầm xe tải/cầu vượt).
- **Nâng cấp độ sắc nét & quy ước Mỹ (`v6`)**: gán nhãn ở độ phân giải cao `832×1472 + HFlip-TTA`, hiệu chỉnh `Truck + Semi-Trailer + US Pickup` (`+5,4%` IoU `truck`) và `Wall` (`+8,8%` IoU `wall`).
- **Kiểm định hậu kỳ so với nhãn gốc UC Berkeley**: trung vị khớp pixel đạt **`94.78%`**, mIoU vùng vẽ đạt **`62.57%`**, **0% rò rỉ tập 998 Val**.

| ID | Lớp BDD100K | Ảnh thực (`Real`) | Ảnh Copy-Paste (`+CP`) | Tổng (`v6`) | Trạng thái (`>=50`) |
|---:|:---|---:|---:|---:|:---:|
| 0 | `road` | 1095 | 150 | **1245** | PASS |
| 1 | `sidewalk` | 1066 | 144 | **1210** | PASS |
| 2 | `building` | 1086 | 148 | **1234** | PASS |
| 3 | `wall` | 496 | 60 | **556** | PASS |
| 4 | `fence` | 728 | 106 | **834** | PASS |
| 5 | `pole` | 1088 | 149 | **1237** | PASS |
| 6 | `traffic light` | 746 | 97 | **843** | PASS |
| 7 | `traffic sign` | 1019 | 139 | **1158** | PASS |
| 8 | `vegetation` | 1065 | 148 | **1213** | PASS |
| 9 | `terrain` | 478 | 67 | **545** | PASS |
| 10 | `sky` | 1065 | 149 | **1214** | PASS |
| 11 | `person` | 817 | 102 | **919** | PASS |
| 12 | `rider` | 299 | 113 | **412** | PASS |
| 13 | `car` | 1086 | 149 | **1235** | PASS |
| 14 | `truck` | 527 | 86 | **613** | PASS |
| 15 | `bus` | 353 | 39 | **392** | PASS |
| 16 | `train` | 23 | 55 | **78** | PASS |
| 17 | `motorcycle` | 249 | 89 | **338** | PASS |
| 18 | `bicycle` | 399 | 94 | **493** | PASS |
