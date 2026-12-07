# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-v5-segformer-b5-full998`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b5-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `None`)
- **Cấu hình cố định**: `512 × 896`, `seed = 33`, `epochs <= 18`, `LR = 3.2e-05` (`head × 3.5`), `CE + Dice (0.25)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 930` ảnh | `dev = 90` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **55.51%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (88.7% phủ pixel) | 930 | 8 | **62.51%** | **+7.01 đpt** | — |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 930 | 8 | **63.74%** | **+8.24 đpt** | — |

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 55.85% | **62.55%** | +6.70 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 50.54% | **58.60%** | +8.07 đpt |
| Ban đêm (night) | 33 | 15 | 41.86% | **52.80%** | +10.94 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 56.04% | **62.79%** | +6.75 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 48.62% | **58.01%** | +9.39 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 56.34% | **63.14%** | +6.80 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 53.07% | **59.04%** | +5.96 đpt |
| Trời mưa (rainy) | 57 | 19 | 44.13% | **53.01%** | +8.88 đpt |
| Có tuyết (snowy) | 90 | 18 | 52.63% | **59.56%** | +6.93 đpt |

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
| `road` | 198,206,875 | 212,476,221 | 93.78% | **95.39%** | +1.61 đpt |
| `sidewalk` | 18,870,661 | 26,090,742 | 60.07% | **66.25%** | +6.18 đpt |
| `building` | 137,033,711 | 197,646,207 | 82.37% | **86.39%** | +4.02 đpt |
| `wall` | 3,282,730 | 4,714,883 | 22.54% | **30.74%** | +8.19 đpt |
| `fence` | 7,419,645 | 8,941,935 | 35.18% | **39.38%** | +4.20 đpt |
| `pole` | 8,917,697 | 10,771,015 | 47.35% | **54.46%** | +7.11 đpt |
| `traffic light` | 1,247,325 | 1,618,851 | 46.36% | **57.56%** | +11.20 đpt |
| `traffic sign` | 2,124,253 | 3,983,855 | 45.50% | **55.01%** | +9.51 đpt |
| `vegetation` | 142,140,543 | 122,390,281 | 83.33% | **86.51%** | +3.18 đpt |
| `terrain` | 8,394,806 | 5,790,441 | 43.83% | **49.18%** | +5.35 đpt |
| `sky` | 165,069,223 | 119,158,529 | 92.43% | **94.54%** | +2.11 đpt |
| `person` | 2,279,864 | 5,358,756 | 69.31% | **74.58%** | +5.27 đpt |
| `rider` | 91,022 | 1,162,255 | 39.13% | **52.33%** | +13.20 đpt |
| `car` | 83,391,630 | 84,030,782 | 86.93% | **89.96%** | +3.03 đpt |
| `truck` | 9,351,817 | 12,070,292 | 41.28% | **50.37%** | +9.09 đpt |
| `bus` | 5,795,084 | 12,271,340 | 56.82% | **82.30%** | +25.47 đpt |
| `train` | 109,005 | 1,781,728 | 3.06% | **0.00%** | -3.06 đpt |
| `motorcycle` | 218,461 | 1,695,528 | 58.71% | **65.72%** | +7.01 đpt |
| `bicycle` | 145,602 | 1,461,837 | 46.62% | **57.04%** | +10.42 đpt |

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
