# M33 · Báo cáo Baseline chuẩn trên BDD100K 10K Val

- **Mô hình Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Kích thước đầu vào**: `384 × 672` | Chế độ đánh giá: `split`
- **Số ảnh BDD100K 10K Val**: **798 ảnh** (đủ **19/19 lớp** có GT)
- **Chữ ký tập đánh giá (SHA-256)**: `b6715d8f11b9a1d80ca70a18b4f535ae9c49ef91979eebca30c30d22872ecb3a`
- **Baseline mIoU tổng**: **`43.87%`** | Pixel Accuracy: **`88.08%`**

## 1. Baseline mIoU theo điều kiện Ngày/Đêm & Mưa/Khô

![Tổng quan Baseline 10K Val](baseline_overview.png)

| Nhóm điều kiện | Giá trị | Số ảnh | Lớp GT | Baseline mIoU | Chênh vs Toàn tập |
|---|---|---:|---:|---:|---:|
| Ánh sáng | Ban ngày (day) | 738 | 19 | **44.40%** | +0.53 đpt |
| Ánh sáng | Hoàng hôn / Bình minh (other) | 34 | 19 | **38.83%** | -5.05 đpt |
| Ánh sáng | Ban đêm (night) | 26 | 15 | **30.36%** | -13.51 đpt |
| Mặt đường | Đường khô (dry) | 720 | 19 | **44.47%** | +0.60 đpt |
| Mặt đường | Mưa / Đường ướt / Tuyết (wet) | 78 | 19 | **35.92%** | -7.95 đpt |
| Thời tiết | Quang đãng (clear) | 472 | 19 | **45.05%** | +1.18 đpt |
| Thời tiết | Âm u / Nhiều mây (overcast) | 213 | 19 | **42.11%** | -1.76 đpt |
| Thời tiết | Trời mưa (rainy) | 39 | 17 | **35.88%** | -7.99 đpt |
| Thời tiết | Có tuyết (snowy) | 74 | 18 | **43.31%** | -0.57 đpt |

## 2. Baseline IoU chi tiết đủ 19 lớp BDD100K

| Lớp BDD100K | Pixel GT | Pixel dự đoán | Baseline IoU |
|---|---:|---:|---:|
| `road` | 159,604,362 | 154,905,129 | **89.52%** |
| `sidewalk` | 14,868,233 | 14,997,719 | **48.87%** |
| `building` | 108,134,367 | 119,226,017 | **75.84%** |
| `wall` | 1,916,378 | 2,791,605 | **9.60%** |
| `fence` | 6,287,522 | 4,686,986 | **25.10%** |
| `pole` | 7,218,564 | 4,876,709 | **36.15%** |
| `traffic light` | 1,008,277 | 684,861 | **31.97%** |
| `traffic sign` | 1,747,490 | 1,100,028 | **31.21%** |
| `vegetation` | 114,937,699 | 115,412,889 | **80.66%** |
| `terrain` | 6,788,846 | 6,673,444 | **39.50%** |
| `sky` | 131,574,972 | 125,824,172 | **90.35%** |
| `person` | 1,915,742 | 2,381,884 | **54.11%** |
| `rider` | 84,894 | 165,651 | **31.42%** |
| `car` | 66,134,794 | 73,787,388 | **79.76%** |
| `truck` | 7,290,322 | 3,572,210 | **24.17%** |
| `bus` | 5,037,963 | 1,997,817 | **20.48%** |
| `train` | 109,005 | 1,400,414 | **0.00%** |
| `motorcycle` | 216,545 | 293,982 | **36.08%** |
| `bicycle` | 128,455 | 225,525 | **28.79%** |
