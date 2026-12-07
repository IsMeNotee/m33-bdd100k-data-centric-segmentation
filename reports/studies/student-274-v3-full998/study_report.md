# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-274-v3-full998`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Cấu hình cố định**: `448 × 768`, `seed = 33`, `epochs <= 34`, `LR = 5e-05` (`head × 3.5`), `CE + Dice (0.3)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 233` ảnh | `dev = 41` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **45.14%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (89.6% phủ pixel) | 233 | 12 | **51.20%** | **+6.06 đpt** | -0.15 đpt |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 233 | 12 | **53.59%** | **+8.45 đpt** | +2.24 đpt |
| **Control · Mask chính thức** | Mask BDD100K 10K của **đúng cùng 274 ảnh** | 233 | 18 | **51.35%** | **+6.21 đpt** | — |

### Trả lời trực tiếp 2 câu hỏi thí nghiệm
1. **Fine-tune bằng mask học viên giúp model tốt lên bao nhiêu?** Trên **998 ảnh BDD100K 10K Val** chưa từng thấy, mIoU thay đổi từ **45.14%** → **51.20%** (**+6.06 đpt**).
2. **Chất lượng mask học viên ảnh hưởng tới model đến đâu?** Huấn luyện lại trên **đúng cùng danh sách ảnh và cấu hình** bằng mask chính thức BDD100K 10K đạt **51.35%** (**+6.21 đpt** vs Baseline). Độ chênh giữa hai lần fine-tune là **-0.15 đpt** (mask học viên giữ được **97.6%** mức cải thiện của mask chính thức).

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 46.03% | **51.56%** | +5.53 đpt | 51.82% | -0.25 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 39.25% | **47.62%** | +8.37 đpt | 47.05% | +0.57 đpt |
| Ban đêm (night) | 33 | 15 | 30.57% | **40.26%** | +9.69 đpt | 39.29% | +0.97 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 45.68% | **51.56%** | +5.88 đpt | 51.72% | -0.16 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 39.11% | **46.81%** | +7.70 đpt | 46.58% | +0.24 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 45.67% | **52.19%** | +6.52 đpt | 52.27% | -0.08 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 43.66% | **48.03%** | +4.38 đpt | 48.53% | -0.50 đpt |
| Trời mưa (rainy) | 57 | 19 | 35.95% | **45.36%** | +9.41 đpt | 45.68% | -0.32 đpt |
| Có tuyết (snowy) | 90 | 18 | 44.12% | **48.85%** | +4.73 đpt | 47.08% | +1.77 đpt |

![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện Loss & Dev mIoU](training_curves.png)

## 3. Kiểm toán trực tiếp chất lượng mask học viên

- Tổng ảnh học viên: **274** (khớp BDD100K 10K chính thức: **274** ảnh).
- Độ phủ pixel đã gán (`!= 255`): **89.59%** | Số lớp có mặt: **19/19**.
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

| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| `road` | 198,206,875 | 54,904,544 | 89.72% | **92.85%** | +3.13 đpt | 92.81% | +0.04 đpt |
| `sidewalk` | 18,870,661 | 6,867,377 | 50.20% | **57.25%** | +7.05 đpt | 56.03% | +1.21 đpt |
| `building` | 137,033,711 | 49,067,053 | 76.48% | **81.13%** | +4.65 đpt | 81.09% | +0.04 đpt |
| `wall` | 3,282,730 | 1,971,893 | 16.44% | **28.71%** | +12.27 đpt | 33.75% | -5.04 đpt |
| `fence` | 7,419,645 | 3,289,836 | 27.07% | **30.52%** | +3.44 đpt | 29.75% | +0.77 đpt |
| `pole` | 8,917,697 | 3,104,517 | 37.02% | **40.16%** | +3.14 đpt | 39.08% | +1.08 đpt |
| `traffic light` | 1,247,325 | 470,408 | 34.47% | **40.68%** | +6.21 đpt | 40.62% | +0.06 đpt |
| `traffic sign` | 2,124,253 | 995,561 | 34.13% | **40.10%** | +5.97 đpt | 38.75% | +1.35 đpt |
| `vegetation` | 142,140,543 | 37,166,219 | 81.23% | **82.57%** | +1.34 đpt | 82.36% | +0.21 đpt |
| `terrain` | 8,394,806 | 2,019,169 | 38.72% | **43.85%** | +5.13 đpt | 43.32% | +0.53 đpt |
| `sky` | 165,069,223 | 32,557,994 | 90.67% | **93.20%** | +2.53 đpt | 93.45% | -0.26 đpt |
| `person` | 2,279,864 | 1,483,204 | 55.18% | **58.79%** | +3.62 đpt | 61.02% | -2.23 đpt |
| `rider` | 91,022 | 448,323 | 29.20% | **22.12%** | -7.08 đpt | 26.71% | -4.60 đpt |
| `car` | 83,391,630 | 19,618,564 | 80.91% | **85.33%** | +4.42 đpt | 85.49% | -0.15 đpt |
| `truck` | 9,351,817 | 5,821,485 | 26.37% | **39.18%** | +12.81 đpt | 39.68% | -0.50 đpt |
| `bus` | 5,795,084 | 5,098,165 | 22.70% | **59.70%** | +37.00 đpt | 57.66% | +2.04 đpt |
| `train` | 109,005 | 510,091 | 0.00% | **0.00%** | +0.00 đpt | 0.00% | +0.00 đpt |
| `motorcycle` | 218,461 | 345,864 | 35.85% | **41.28%** | +5.42 đpt | 39.06% | +2.21 đpt |
| `bicycle` | 145,602 | 485,322 | 31.38% | **35.47%** | +4.09 đpt | 35.02% | +0.45 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
