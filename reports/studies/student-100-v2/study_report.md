# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-100-v2`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Cấu hình cố định**: `448 × 768`, `seed = 33`, `epochs <= 26`, `LR = 5e-05` (`head × 3.5`), `CE + Dice (0.3)`, `EMA (0.975)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 100` ảnh | `dev = 200` ảnh | `eval (10K Val khóa) = 798` ảnh (`19/19` lớp có GT, chế độ `split`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `b6715d8f11b9a1d80ca70a18b4f535ae9c49ef91979eebca30c30d22872ecb3a`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **45.56%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (81.4% phủ pixel) | 100 | 26 | **49.15%** | **+3.58 đpt** | -0.77 đpt |
| **Pilot · Mask học viên + MS-TTA** | Cùng checkpoint Pilot + Upward MS-TTA (`1.0×/1.25×` + Flip) | 100 | 26 | **51.04%** | **+5.48 đpt** | +1.12 đpt |
| **Control · Mask chính thức** | Mask BDD100K 10K của **đúng cùng 100 ảnh** | 100 | 26 | **49.92%** | **+4.35 đpt** | — |

### Trả lời trực tiếp 2 câu hỏi thí nghiệm
1. **Fine-tune bằng mask học viên giúp model tốt lên bao nhiêu?** Trên **798 ảnh BDD100K 10K Val** chưa từng thấy, mIoU thay đổi từ **45.56%** → **49.15%** (**+3.58 đpt**).
2. **Chất lượng mask học viên ảnh hưởng tới model đến đâu?** Huấn luyện lại trên **đúng cùng danh sách ảnh và cấu hình** bằng mask chính thức BDD100K 10K đạt **49.92%** (**+4.35 đpt** vs Baseline). Độ chênh giữa hai lần fine-tune là **-0.77 đpt** (mask học viên giữ được **82.2%** mức cải thiện của mask chính thức).

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ban ngày (day) | 738 | 19 | 46.29% | **49.41%** | +3.13 đpt | 50.24% | -0.83 đpt |
| Hoàng hôn / Bình minh (other) | 34 | 19 | 39.90% | **45.17%** | +5.27 đpt | 45.41% | -0.24 đpt |
| Ban đêm (night) | 26 | 15 | 29.79% | **33.57%** | +3.78 đpt | 33.81% | -0.24 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đường khô (dry) | 720 | 19 | 46.11% | **49.87%** | +3.76 đpt | 50.56% | -0.69 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 78 | 19 | 37.62% | **39.33%** | +1.72 đpt | 40.95% | -1.61 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 472 | 19 | 46.49% | **50.66%** | +4.17 đpt | 51.28% | -0.62 đpt |
| Âm u / Nhiều mây (overcast) | 213 | 19 | 43.68% | **45.77%** | +2.10 đpt | 46.89% | -1.12 đpt |
| Trời mưa (rainy) | 39 | 17 | 37.57% | **42.34%** | +4.77 đpt | 43.48% | -1.14 đpt |
| Có tuyết (snowy) | 74 | 18 | 43.83% | **43.86%** | +0.03 đpt | 46.00% | -2.14 đpt |

![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)

![Đường cong huấn luyện Loss & Dev mIoU](training_curves.png)

## 3. Kiểm toán trực tiếp chất lượng mask học viên

- Tổng ảnh học viên: **100** (khớp BDD100K 10K chính thức: **100** ảnh).
- Độ phủ pixel đã gán (`!= 255`): **81.43%** | Số lớp có mặt: **18/19**.
- Lớp chưa xuất hiện trong mask học viên: `train`.
- Độ khớp trực tiếp **Mask học viên vs Mask chính thức (toàn ảnh)**: mIoU = **55.46%**.
- Độ khớp **chỉ trên vùng học viên đã gán**: mIoU = **57.05%**.

| Nhãn chuẩn BDD100K | Học viên gán thành | Số pixel lệch | Tỷ lệ trên lớp chuẩn |
|---|---|---:|---:|
| `vegetation` | `building` | 1,251,761 | 12.2% |
| `sidewalk` | `road` | 421,628 | 25.6% |
| `wall` | `vegetation` | 206,934 | 35.0% |
| `pole` | `building` | 197,630 | 22.5% |
| `fence` | `vegetation` | 150,557 | 17.3% |
| `terrain` | `vegetation` | 123,018 | 15.7% |
| `terrain` | `road` | 85,128 | 10.8% |
| `pole` | `vegetation` | 77,608 | 8.8% |

## 4. Bảng IoU chi tiết đủ 19 lớp trên BDD100K 10K Val

| Lớp BDD100K | Pixel GT (Val) | Pixel train HV | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| `road` | 159,604,362 | 21,378,338 | 89.87% | **91.63%** | +1.76 đpt | 90.98% | +0.65 đpt |
| `sidewalk` | 14,868,233 | 2,075,012 | 51.70% | **53.97%** | +2.27 đpt | 55.59% | -1.62 đpt |
| `building` | 108,134,367 | 15,373,868 | 76.11% | **76.63%** | +0.52 đpt | 80.46% | -3.83 đpt |
| `wall` | 1,916,378 | 1,722,505 | 10.03% | **15.90%** | +5.87 đpt | 17.21% | -1.31 đpt |
| `fence` | 6,287,522 | 1,074,603 | 26.87% | **28.13%** | +1.26 đpt | 35.62% | -7.49 đpt |
| `pole` | 7,218,564 | 1,014,484 | 38.39% | **39.00%** | +0.61 đpt | 39.53% | -0.53 đpt |
| `traffic light` | 1,008,277 | 145,539 | 34.32% | **36.68%** | +2.36 đpt | 37.81% | -1.13 đpt |
| `traffic sign` | 1,747,490 | 393,420 | 34.53% | **37.57%** | +3.04 đpt | 36.70% | +0.87 đpt |
| `vegetation` | 114,937,699 | 10,091,761 | 81.29% | **80.33%** | -0.96 đpt | 82.36% | -2.03 đpt |
| `terrain` | 6,788,846 | 887,624 | 39.79% | **42.83%** | +3.04 đpt | 43.41% | -0.58 đpt |
| `sky` | 131,574,972 | 12,446,104 | 90.35% | **90.93%** | +0.58 đpt | 92.48% | -1.56 đpt |
| `person` | 1,915,742 | 312,664 | 57.31% | **58.35%** | +1.05 đpt | 61.36% | -3.00 đpt |
| `rider` | 84,894 | 4,208 | 34.99% | **35.11%** | +0.13 đpt | 36.38% | -1.27 đpt |
| `car` | 66,134,794 | 6,941,250 | 80.39% | **83.12%** | +2.73 đpt | 83.41% | -0.29 đpt |
| `truck` | 7,290,322 | 661,630 | 25.83% | **29.85%** | +4.02 đpt | 31.27% | -1.42 đpt |
| `bus` | 5,037,963 | 510,941 | 23.10% | **57.62%** | +34.52 đpt | 54.92% | +2.70 đpt |
| `train` | 109,005 | 0 | 0.00% | **0.00%** | +0.00 đpt | 0.00% | +0.00 đpt |
| `motorcycle` | 216,545 | 1,924 | 38.12% | **40.89%** | +2.77 đpt | 35.09% | +5.80 đpt |
| `bicycle` | 128,455 | 8,996 | 32.75% | **35.22%** | +2.47 đpt | 33.89% | +1.33 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
