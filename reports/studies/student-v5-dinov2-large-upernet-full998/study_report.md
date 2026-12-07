# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-v5-dinov2-large-upernet-full998`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `D:\AI-Temp\m33_work\dino_ep4_ckpt` (chưa train trên BDD100K, revision `None`)
- **Cấu hình cố định**: `448 × 896`, `seed = 33`, `epochs <= 5`, `LR = 1.8e-05` (`head × 6.0`), `CE + Dice (0.25)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 930` ảnh | `dev = 90` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **45.14%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (88.7% phủ pixel) | 930 | 9 | **62.85%** | **+17.71 đpt** | — |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 930 | 9 | **64.22%** | **+19.08 đpt** | — |

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 46.03% | **62.90%** | +16.87 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 39.25% | **59.03%** | +19.79 đpt |
| Ban đêm (night) | 33 | 15 | 30.57% | **52.36%** | +21.79 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 45.68% | **63.47%** | +17.79 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 39.11% | **54.63%** | +15.51 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 45.67% | **63.87%** | +18.19 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 43.66% | **59.45%** | +15.79 đpt |
| Trời mưa (rainy) | 57 | 19 | 35.95% | **55.02%** | +19.07 đpt |
| Có tuyết (snowy) | 90 | 18 | 44.12% | **53.20%** | +9.08 đpt |

![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện Loss & Dev mIoU](training_curves.png)

## 3. Kiểm toán trực tiếp chất lượng mask học viên

- Tổng ảnh học viên: **1020** (khớp BDD100K 10K chính thức: **900** ảnh).
- Độ phủ pixel đã gán (`!= 255`): **88.66%** | Số lớp có mặt: **19/19**.
- Độ khớp trực tiếp **Mask học viên vs Mask chính thức (toàn ảnh)**: mIoU = **63.87%**.
- Độ khớp **chỉ trên vùng học viên đã gán**: mIoU = **64.72%**.

| Nhãn chuẩn BDD100K | Học viên gán thành | Số pixel lệch | Tỷ lệ trên lớp chuẩn |
|---|---|---:|---:|
| `sidewalk` | `road` | 2,887,813 | 14.2% |
| `pole` | `building` | 1,392,965 | 15.9% |
| `truck` | `car` | 1,263,197 | 12.4% |
| `fence` | `building` | 940,827 | 12.7% |
| `terrain` | `sidewalk` | 707,437 | 14.8% |
| `wall` | `building` | 688,615 | 25.1% |
| `traffic light` | `building` | 614,222 | 34.9% |
| `terrain` | `vegetation` | 476,563 | 10.0% |

## 4. Bảng IoU chi tiết đủ 19 lớp trên BDD100K 10K Val

| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| `road` | 198,206,875 | 212,476,221 | 89.72% | **95.64%** | +5.92 đpt |
| `sidewalk` | 18,870,661 | 26,090,742 | 50.20% | **68.25%** | +18.05 đpt |
| `building` | 137,033,711 | 197,646,207 | 76.48% | **86.59%** | +10.11 đpt |
| `wall` | 3,282,730 | 4,714,883 | 16.44% | **35.81%** | +19.37 đpt |
| `fence` | 7,419,645 | 8,941,935 | 27.07% | **51.55%** | +24.48 đpt |
| `pole` | 8,917,697 | 10,771,015 | 37.02% | **42.82%** | +5.79 đpt |
| `traffic light` | 1,247,325 | 1,618,851 | 34.47% | **51.83%** | +17.37 đpt |
| `traffic sign` | 2,124,253 | 3,983,855 | 34.13% | **53.24%** | +19.11 đpt |
| `vegetation` | 142,140,543 | 122,390,281 | 81.23% | **85.77%** | +4.54 đpt |
| `terrain` | 8,394,806 | 5,790,441 | 38.72% | **50.90%** | +12.18 đpt |
| `sky` | 165,069,223 | 119,158,529 | 90.67% | **94.31%** | +3.64 đpt |
| `person` | 2,279,864 | 5,358,756 | 55.18% | **70.41%** | +15.23 đpt |
| `rider` | 91,022 | 1,162,255 | 29.20% | **52.02%** | +22.82 đpt |
| `car` | 83,391,630 | 84,030,782 | 80.91% | **89.32%** | +8.41 đpt |
| `truck` | 9,351,817 | 12,070,292 | 26.37% | **52.68%** | +26.31 đpt |
| `bus` | 5,795,084 | 12,271,340 | 22.70% | **85.91%** | +63.22 đpt |
| `train` | 109,005 | 1,781,728 | 0.00% | **0.00%** | +0.00 đpt |
| `motorcycle` | 218,461 | 1,695,528 | 35.85% | **66.43%** | +30.58 đpt |
| `bicycle` | 145,602 | 1,461,837 | 31.38% | **60.65%** | +29.27 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)
- [7d6eb8b3-208131ff (day / rainy / wet)](examples/7d6eb8b3-208131ff.png)
- [80d076fe-4bba34cb (day / snowy / wet)](examples/80d076fe-4bba34cb.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
