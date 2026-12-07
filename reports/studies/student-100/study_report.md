# M33 · Báo cáo đối chứng chất lượng mask học viên (`student-100`)

## 1. Tổng hợp kết quả trên BDD100K 10K Val

- **Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Cấu hình cố định**: `384 × 672`, `seed = 33`, `epochs <= 20`, `LR = 4e-05` (`head × 3.0`), `CE + Dice (0.25)`, `EMA (0.97)`.
- **Chống rò rỉ dữ liệu (`train ∩ eval = 0`)**: `train = 100` ảnh | `dev = 200` ảnh | `eval (10K Val khóa) = 798` ảnh (`19/19` lớp có GT, chế độ `split`) | ảnh trùng loại khỏi eval = `0`.
- **Chữ ký tập đánh giá (SHA-256)**: `b6715d8f11b9a1d80ca70a18b4f535ae9c49ef91979eebca30c30d22872ecb3a`

| Mô hình | Nguồn mask train | Số ảnh | Best Epoch | mIoU 10K Val | Δ vs Baseline | Δ HV − Chính thức |
|---|---|---:|---:|---:|---:|---:|
| **Baseline** | Cityscapes (chưa train BDD100K) | 0 | — | **43.87%** | — | — |
| **Pilot · Mask học viên** | Mask học viên (81.4% phủ pixel) | 100 | 20 | **48.98%** | **+5.11 đpt** | +0.74 đpt |
| **Control · Mask chính thức** | Mask BDD100K 10K của **đúng cùng 100 ảnh** | 100 | 12 | **48.24%** | **+4.37 đpt** | — |

### Trả lời trực tiếp 2 câu hỏi thí nghiệm
1. **Fine-tune bằng mask học viên giúp model tốt lên bao nhiêu?** Trên **798 ảnh BDD100K 10K Val** chưa từng thấy, mIoU thay đổi từ **43.87%** → **48.98%** (**+5.11 đpt**).
2. **Chất lượng mask học viên ảnh hưởng tới model đến đâu?** Huấn luyện lại trên **đúng cùng danh sách ảnh và cấu hình** bằng mask chính thức BDD100K 10K đạt **48.24%** (**+4.37 đpt** vs Baseline). Độ chênh giữa hai lần fine-tune là **+0.74 đpt** (mask học viên giữ được **117.1%** mức cải thiện của mask chính thức).

## 2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

### Theo ánh sáng (Ngày / Hoàng hôn / Đêm)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ban ngày (day) | 738 | 19 | 44.40% | **49.40%** | +5.00 đpt | 48.58% | +0.82 đpt |
| Hoàng hôn / Bình minh (other) | 34 | 19 | 38.83% | **42.70%** | +3.88 đpt | 42.74% | -0.04 đpt |
| Ban đêm (night) | 26 | 15 | 30.36% | **33.49%** | +3.13 đpt | 33.70% | -0.21 đpt |

### Theo mặt đường (Đường khô vs Mưa / Đường ướt / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Đường khô (dry) | 720 | 19 | 44.47% | **49.57%** | +5.10 đpt | 48.90% | +0.67 đpt |
| Mưa / Đường ướt / Tuyết (wet) | 78 | 19 | 35.92% | **38.88%** | +2.96 đpt | 37.94% | +0.94 đpt |

### Chi tiết thời tiết (Quang đãng / Âm u / Mưa / Tuyết)

| Điều kiện | Số ảnh | Lớp GT | Baseline | Mask học viên | Δ HV vs Base | Mask chính thức | Δ HV − Chính thức |
|---|---:|---:|---:|---:|---:|---:|---:|
| Quang đãng (clear) | 472 | 19 | 45.05% | **49.93%** | +4.88 đpt | 49.03% | +0.90 đpt |
| Âm u / Nhiều mây (overcast) | 213 | 19 | 42.11% | **46.10%** | +3.99 đpt | 46.05% | +0.06 đpt |
| Trời mưa (rainy) | 39 | 17 | 35.88% | **41.39%** | +5.51 đpt | 40.15% | +1.24 đpt |
| Có tuyết (snowy) | 74 | 18 | 43.31% | **43.05%** | -0.26 đpt | 43.46% | -0.41 đpt |

![Biểu đồ 3 chiều 19 lớp và điều kiện](per_class_comparison.png)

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
| `road` | 159,604,362 | 21,378,338 | 89.52% | **91.73%** | +2.21 đpt | 91.08% | +0.65 đpt |
| `sidewalk` | 14,868,233 | 2,075,012 | 48.87% | **51.33%** | +2.47 đpt | 51.30% | +0.03 đpt |
| `building` | 108,134,367 | 15,373,868 | 75.84% | **76.60%** | +0.76 đpt | 79.53% | -2.93 đpt |
| `wall` | 1,916,378 | 1,722,505 | 9.60% | **13.56%** | +3.97 đpt | 14.57% | -1.00 đpt |
| `fence` | 6,287,522 | 1,074,603 | 25.10% | **25.09%** | -0.01 đpt | 29.96% | -4.87 đpt |
| `pole` | 7,218,564 | 1,014,484 | 36.15% | **37.83%** | +1.69 đpt | 35.84% | +1.99 đpt |
| `traffic light` | 1,008,277 | 145,539 | 31.97% | **34.21%** | +2.24 đpt | 30.11% | +4.11 đpt |
| `traffic sign` | 1,747,490 | 393,420 | 31.21% | **35.18%** | +3.97 đpt | 32.57% | +2.61 đpt |
| `vegetation` | 114,937,699 | 10,091,761 | 80.66% | **80.07%** | -0.59 đpt | 81.64% | -1.57 đpt |
| `terrain` | 6,788,846 | 887,624 | 39.50% | **42.60%** | +3.10 đpt | 42.26% | +0.35 đpt |
| `sky` | 131,574,972 | 12,446,104 | 90.35% | **90.89%** | +0.55 đpt | 92.74% | -1.85 đpt |
| `person` | 1,915,742 | 312,664 | 54.11% | **61.43%** | +7.31 đpt | 60.59% | +0.84 đpt |
| `rider` | 84,894 | 4,208 | 31.42% | **44.07%** | +12.65 đpt | 43.60% | +0.47 đpt |
| `car` | 66,134,794 | 6,941,250 | 79.76% | **82.85%** | +3.09 đpt | 82.32% | +0.53 đpt |
| `truck` | 7,290,322 | 661,630 | 24.17% | **29.18%** | +5.01 đpt | 29.40% | -0.22 đpt |
| `bus` | 5,037,963 | 510,941 | 20.48% | **53.57%** | +33.09 đpt | 38.80% | +14.77 đpt |
| `train` | 109,005 | 0 | 0.00% | **0.00%** | +0.00 đpt | 0.00% | +0.00 đpt |
| `motorcycle` | 216,545 | 1,924 | 36.08% | **38.44%** | +2.35 đpt | 39.44% | -1.00 đpt |
| `bicycle` | 128,455 | 8,996 | 28.79% | **42.06%** | +13.27 đpt | 40.81% | +1.25 đpt |

## 5. Ảnh đối chiếu trực quan 5 cột trên tập 10K Val

- [7e23ea75-d0830001 (night / clear / dry)](examples/7e23ea75-d0830001.png)
- [7d22891c-224788c0 (day / rainy / wet)](examples/7d22891c-224788c0.png)
- [7ee2f122-4dbd9d07 (day / snowy / wet)](examples/7ee2f122-4dbd9d07.png)
- [7d5040af-1a6f933f (other / clear / dry)](examples/7d5040af-1a6f933f.png)
- [7d06fefd-f7be05a6 (day / snowy / dry)](examples/7d06fefd-f7be05a6.png)
- [7ed0f644-ac730000 (night / rainy / wet)](examples/7ed0f644-ac730000.png)

![Đối chiếu trực quan 7e23ea75-d0830001](examples/7e23ea75-d0830001.png)

[Bảng CSV 19 lớp](per_class_3way.csv) · [Dữ liệu tổng hợp JSON](summary.json)
