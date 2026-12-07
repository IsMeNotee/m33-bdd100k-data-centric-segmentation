# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-v4-copypaste-b0-full998`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Cấu hình cố định**: `448 × 768`, `seed = 33`, `epochs <= 34`, `LR = 4.5e-05` (`head × 3.5`), `CE + Dice (0.25)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 329` ảnh | `dev = 41` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **45.14%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (89.3% phủ pixel) | 329 | 14 | **52.09%** | **+6.94 đpt** | — |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 329 | 14 | **54.17%** | **+9.02 đpt** | — |

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 46.03% | **52.43%** | +6.40 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 39.25% | **48.10%** | +8.86 đpt |
| Ban đêm (night) | 33 | 15 | 30.57% | **40.41%** | +9.84 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 45.68% | **52.35%** | +6.67 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 39.11% | **48.54%** | +9.43 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 45.67% | **53.15%** | +7.48 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 43.66% | **48.65%** | +4.99 đpt |
| Trời mưa (rainy) | 57 | 19 | 35.95% | **47.72%** | +11.77 đpt |
| Có tuyết (snowy) | 90 | 18 | 44.12% | **47.76%** | +3.64 đpt |

![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện Loss & Dev mIoU](training_curves.png)

## 3. Kiểm toán trực tiếp chất lượng mask học viên

- Tổng ảnh học viên: **370** (khớp BDD100K 10K chính thức: **274** ảnh).
- Độ phủ pixel đã gán (`!= 255`): **89.27%** | Số lớp có mặt: **19/19**.
- Độ khớp trực tiếp **Mask học viên vs Mask chính thức (toàn ảnh)**: mIoU = **64.11%**.
- Độ khớp **chỉ trên vùng học viên đã gán**: mIoU = **64.97%**.

| Nhãn chuẩn BDD100K | Học viên gán thành | Số pixel lệch | Tỷ lệ trên lớp chuẩn |
|---|---|---:|---:|
| `sidewalk` | `road` | 1,439,650 | 20.7% |
| `truck` | `car` | 553,256 | 9.1% |
| `pole` | `road` | 457,570 | 15.2% |
| `pole` | `building` | 367,489 | 12.2% |
| `fence` | `building` | 314,252 | 9.9% |
| `terrain` | `sidewalk` | 312,690 | 16.3% |
| `fence` | `road` | 284,857 | 9.0% |
| `wall` | `fence` | 243,580 | 18.4% |

## 4. Bảng IoU chi tiết đủ 19 lớp trên BDD100K 10K Val

| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| `road` | 198,206,875 | 73,512,938 | 89.72% | **93.05%** | +3.33 đpt |
| `sidewalk` | 18,870,661 | 9,053,473 | 50.20% | **57.25%** | +7.06 đpt |
| `building` | 137,033,711 | 64,993,567 | 76.48% | **81.82%** | +5.34 đpt |
| `wall` | 3,282,730 | 2,804,908 | 16.44% | **26.94%** | +10.50 đpt |
| `fence` | 7,419,645 | 4,223,751 | 27.07% | **31.67%** | +4.60 đpt |
| `pole` | 8,917,697 | 4,114,724 | 37.02% | **40.15%** | +3.13 đpt |
| `traffic light` | 1,247,325 | 611,084 | 34.47% | **41.65%** | +7.18 đpt |
| `traffic sign` | 2,124,253 | 1,405,367 | 34.13% | **40.81%** | +6.68 đpt |
| `vegetation` | 142,140,543 | 49,634,160 | 81.23% | **82.91%** | +1.68 đpt |
| `terrain` | 8,394,806 | 2,769,086 | 38.72% | **43.14%** | +4.43 đpt |
| `sky` | 165,069,223 | 42,363,626 | 90.67% | **93.42%** | +2.75 đpt |
| `person` | 2,279,864 | 1,904,462 | 55.18% | **60.89%** | +5.71 đpt |
| `rider` | 91,022 | 821,660 | 29.20% | **25.15%** | -4.05 đpt |
| `car` | 83,391,630 | 26,458,672 | 80.91% | **85.81%** | +4.89 đpt |
| `truck` | 9,351,817 | 7,320,694 | 26.37% | **39.25%** | +12.88 đpt |
| `bus` | 5,795,084 | 8,644,099 | 22.70% | **64.15%** | +41.46 đpt |
| `train` | 109,005 | 2,322,433 | 0.00% | **0.00%** | +0.00 đpt |
| `motorcycle` | 218,461 | 684,200 | 35.85% | **41.83%** | +5.98 đpt |
| `bicycle` | 145,602 | 777,554 | 31.38% | **39.76%** | +8.38 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
