# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-v4-copypaste-b2-full998`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b2-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `None`)
- **Cấu hình cố định**: `512 × 896`, `seed = 33`, `epochs <= 30`, `LR = 3.5e-05` (`head × 3.5`), `CE + Dice (0.25)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 329` ảnh | `dev = 41` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **52.00%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (89.3% phủ pixel) | 329 | 15 | **59.88%** | **+7.88 đpt** | — |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 329 | 15 | **60.95%** | **+8.94 đpt** | — |

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 53.02% | **60.12%** | +7.10 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 47.85% | **54.47%** | +6.62 đpt |
| Ban đêm (night) | 33 | 15 | 31.43% | **45.66%** | +14.24 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 52.87% | **60.22%** | +7.35 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 44.51% | **55.12%** | +10.61 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base |
|---|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 52.41% | **60.54%** | +8.13 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 51.11% | **56.39%** | +5.28 đpt |
| Trời mưa (rainy) | 57 | 19 | 45.17% | **53.13%** | +7.96 đpt |
| Có tuyết (snowy) | 90 | 18 | 43.85% | **54.53%** | +10.68 đpt |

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
| `road` | 198,206,875 | 73,512,938 | 92.21% | **94.60%** | +2.39 đpt |
| `sidewalk` | 18,870,661 | 9,053,473 | 54.77% | **62.93%** | +8.16 đpt |
| `building` | 137,033,711 | 64,993,567 | 79.83% | **84.88%** | +5.05 đpt |
| `wall` | 3,282,730 | 2,804,908 | 25.16% | **31.04%** | +5.89 đpt |
| `fence` | 7,419,645 | 4,223,751 | 31.87% | **36.96%** | +5.09 đpt |
| `pole` | 8,917,697 | 4,114,724 | 45.54% | **52.29%** | +6.75 đpt |
| `traffic light` | 1,247,325 | 611,084 | 43.87% | **54.09%** | +10.23 đpt |
| `traffic sign` | 2,124,253 | 1,405,367 | 43.93% | **52.89%** | +8.96 đpt |
| `vegetation` | 142,140,543 | 49,634,160 | 82.63% | **85.91%** | +3.27 đpt |
| `terrain` | 8,394,806 | 2,769,086 | 41.61% | **46.60%** | +4.99 đpt |
| `sky` | 165,069,223 | 42,363,626 | 90.87% | **94.35%** | +3.48 đpt |
| `person` | 2,279,864 | 1,904,462 | 64.15% | **71.26%** | +7.10 đpt |
| `rider` | 91,022 | 821,660 | 39.11% | **44.58%** | +5.47 đpt |
| `car` | 83,391,630 | 26,458,672 | 85.52% | **89.33%** | +3.80 đpt |
| `truck` | 9,351,817 | 7,320,694 | 37.15% | **46.61%** | +9.45 đpt |
| `bus` | 5,795,084 | 8,644,099 | 33.46% | **77.25%** | +43.79 đpt |
| `train` | 109,005 | 2,322,433 | 0.00% | **0.00%** | +0.00 đpt |
| `motorcycle` | 218,461 | 684,200 | 53.42% | **59.06%** | +5.64 đpt |
| `bicycle` | 145,602 | 777,554 | 42.94% | **53.13%** | +10.19 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
