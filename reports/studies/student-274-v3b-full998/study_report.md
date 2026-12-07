# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-274-v3b-full998`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Cấu hình cố định**: `448 × 768`, `seed = 33`, `epochs <= 34`, `LR = 4.5e-05` (`head × 3.5`), `CE + Dice (0.25)`, `EMA (0.985)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 233` ảnh | `dev = 41` ảnh | `eval (10K Val khóa) = 998` ảnh (`19/19` lớp có GT, chế độ `full10k`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **45.14%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (89.6% phủ pixel) | 233 | 18 | **52.52%** | **+7.37 đpt** | +0.39 đpt |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 233 | 18 | **55.22%** | **+10.07 đpt** | +3.09 đpt |
| **Control · Mask chính thức** | Mask BDD100K 10K của **đúng cùng 274 ảnh** | 233 | 17 | **52.13%** | **+6.98 đpt** | — |

### Trả lời trực tiếp 2 câu hỏi thí nghiệm
1. **Fine-tune bằng mask học viên giúp model tốt lên bao nhiêu?** Trên **998 ảnh BDD100K 10K Val** chưa từng thấy, mIoU thay đổi từ **45.14%** → **52.52%** (**+7.37 đpt**).
2. **Chất lượng mask học viên ảnh hưởng tới model đến đâu?** Huấn luyện lại trên **đúng cùng danh sách ảnh và cấu hình** bằng mask chính thức BDD100K 10K đạt **52.13%** (**+6.98 đpt** vs Baseline). Độ chênh giữa hai lần fine-tune là **+0.39 đpt** (mask học viên giữ được **105.6%** mức cải thiện của mask chính thức).

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ban ngày (day) | 923 | 19 | 46.03% | **52.96%** | +6.93 đpt | 52.70% | +0.26 đpt |
| Hoàng hôn / Bình minh (other) | 42 | 19 | 39.25% | **47.57%** | +8.32 đpt | 45.38% | +2.18 đpt |
| Ban đêm (night) | 33 | 15 | 30.57% | **39.37%** | +8.80 đpt | 39.73% | -0.36 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đường khô (dry) | 895 | 19 | 45.68% | **52.87%** | +7.19 đpt | 52.31% | +0.56 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | 39.11% | **47.97%** | +8.86 đpt | 48.70% | -0.73 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 580 | 19 | 45.67% | **53.47%** | +7.80 đpt | 53.03% | +0.44 đpt |
| Âm u / Nhiều mây (overcast) | 271 | 19 | 43.66% | **49.05%** | +5.39 đpt | 48.28% | +0.77 đpt |
| Trời mưa (rainy) | 57 | 19 | 35.95% | **46.29%** | +10.34 đpt | 47.15% | -0.86 đpt |
| Có tuyết (snowy) | 90 | 18 | 44.12% | **49.48%** | +5.36 đpt | 48.01% | +1.47 đpt |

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
| `road` | 198,206,875 | 54,904,544 | 89.72% | **93.03%** | +3.31 đpt | 92.65% | +0.38 đpt |
| `sidewalk` | 18,870,661 | 6,867,377 | 50.20% | **57.68%** | +7.48 đpt | 55.73% | +1.95 đpt |
| `building` | 137,033,711 | 49,067,053 | 76.48% | **81.66%** | +5.18 đpt | 81.43% | +0.22 đpt |
| `wall` | 3,282,730 | 1,971,893 | 16.44% | **27.78%** | +11.34 đpt | 33.47% | -5.69 đpt |
| `fence` | 7,419,645 | 3,289,836 | 27.07% | **30.07%** | +3.00 đpt | 30.08% | -0.01 đpt |
| `pole` | 8,917,697 | 3,104,517 | 37.02% | **40.17%** | +3.14 đpt | 36.98% | +3.18 đpt |
| `traffic light` | 1,247,325 | 470,408 | 34.47% | **41.19%** | +6.73 đpt | 40.50% | +0.69 đpt |
| `traffic sign` | 2,124,253 | 995,561 | 34.13% | **40.89%** | +6.76 đpt | 38.25% | +2.64 đpt |
| `vegetation` | 142,140,543 | 37,166,219 | 81.23% | **82.70%** | +1.48 đpt | 82.81% | -0.10 đpt |
| `terrain` | 8,394,806 | 2,019,169 | 38.72% | **43.95%** | +5.24 đpt | 42.15% | +1.81 đpt |
| `sky` | 165,069,223 | 32,557,994 | 90.67% | **93.20%** | +2.53 đpt | 93.74% | -0.54 đpt |
| `person` | 2,279,864 | 1,483,204 | 55.18% | **61.39%** | +6.21 đpt | 61.72% | -0.33 đpt |
| `rider` | 91,022 | 448,323 | 29.20% | **28.24%** | -0.96 đpt | 29.84% | -1.60 đpt |
| `car` | 83,391,630 | 19,618,564 | 80.91% | **85.92%** | +5.01 đpt | 85.85% | +0.07 đpt |
| `truck` | 9,351,817 | 5,821,485 | 26.37% | **39.96%** | +13.59 đpt | 40.03% | -0.06 đpt |
| `bus` | 5,795,084 | 5,098,165 | 22.70% | **62.14%** | +39.44 đpt | 61.36% | +0.77 đpt |
| `train` | 109,005 | 510,091 | 0.00% | **0.00%** | +0.00 đpt | 0.00% | +0.00 đpt |
| `motorcycle` | 218,461 | 345,864 | 35.85% | **45.40%** | +9.55 đpt | 43.79% | +1.61 đpt |
| `bicycle` | 145,602 | 485,322 | 31.38% | **42.46%** | +11.08 đpt | 40.03% | +2.43 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
