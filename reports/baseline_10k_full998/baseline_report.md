# M33 · Báo cáo Baseline chuẩn trên BDD100K 10K Val

- **Mô hình Baseline**: `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (chưa train trên BDD100K, revision `21b3847fae21ddee674abd31129307b6a1235bd9`)
- **Kích thước đầu vào**: `448 × 768` | Chế độ đánh giá: `full10k`
- **Số ảnh BDD100K 10K Val**: **998 ảnh** (đủ **19/19 lớp** có GT)
- **Chữ ký tập đánh giá (SHA-256)**: `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf`
- **Baseline mIoU tổng**: **`45.14%`** | Pixel Accuracy: **`88.48%`**

## 1. Baseline mIoU theo điều kiện Ngày/Đêm & Mưa/Khô

![Tổng quan Baseline 10K Val](baseline_overview.png)

| Nhóm điều kiện | Giá trị | Số ảnh | Lớp GT | Baseline mIoU | Chênh vs Toàn tập |
|---|---|---:|---:|---:|---:|
| Ánh sáng | Ban ngày (day) | 923 | 19 | **46.03%** | +0.89 đpt |
| Ánh sáng | Hoàng hôn / Bình minh (other) | 42 | 19 | **39.25%** | -5.90 đpt |
| Ánh sáng | Ban đêm (night) | 33 | 15 | **30.57%** | -14.57 đpt |
| Mặt đường | Đường khô (dry) | 895 | 19 | **45.68%** | +0.53 đpt |
| Mặt đường | Mưa / Đường ướt / Tuyết (wet) | 103 | 19 | **39.11%** | -6.03 đpt |
| Thời tiết | Quang đãng (clear) | 580 | 19 | **45.67%** | +0.53 đpt |
| Thời tiết | Âm u / Nhiều mây (overcast) | 271 | 19 | **43.66%** | -1.49 đpt |
| Thời tiết | Trời mưa (rainy) | 57 | 19 | **35.95%** | -9.19 đpt |
| Thời tiết | Có tuyết (snowy) | 90 | 18 | **44.12%** | -1.02 đpt |

## 2. Baseline IoU chi tiết đủ 19 lớp BDD100K

| Lớp BDD100K | Pixel GT | Pixel dự đoán | Baseline IoU |
|---|---:|---:|---:|
| `road` | 198,206,875 | 192,735,703 | **89.72%** |
| `sidewalk` | 18,870,661 | 18,578,749 | **50.20%** |
| `building` | 137,033,711 | 151,935,593 | **76.48%** |
| `wall` | 3,282,730 | 3,677,517 | **16.44%** |
| `fence` | 7,419,645 | 5,808,762 | **27.07%** |
| `pole` | 8,917,697 | 6,219,307 | **37.02%** |
| `traffic light` | 1,247,325 | 910,124 | **34.47%** |
| `traffic sign` | 2,124,253 | 1,420,284 | **34.13%** |
| `vegetation` | 142,140,543 | 142,287,051 | **81.23%** |
| `terrain` | 8,394,806 | 7,952,522 | **38.72%** |
| `sky` | 165,069,223 | 157,363,340 | **90.67%** |
| `person` | 2,279,864 | 2,740,492 | **55.18%** |
| `rider` | 91,022 | 200,625 | **29.20%** |
| `car` | 83,391,630 | 92,626,352 | **80.91%** |
| `truck` | 9,351,817 | 4,568,823 | **26.37%** |
| `bus` | 5,795,084 | 2,545,090 | **22.70%** |
| `train` | 109,005 | 1,944,071 | **0.00%** |
| `motorcycle` | 218,461 | 280,651 | **35.85%** |
| `bicycle` | 145,602 | 294,898 | **31.38%** |
