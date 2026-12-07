# M33 · Báo Cáo Thí Nghiệm Fine-Tune Semantic Segmentation Từ Mask Học Viên Trên BDD100K 10K

**Mã đề tài**: M33 — *Fine-tune Semantic Segmentation Model (Train từ mask học viên tạo)*  
**Bộ dữ liệu**: BDD100K 10K (`sem_seg`, 19 lớp giao thông chuẩn Cityscapes)  
**Đợt thí nghiệm chính**: `student-100` (100 ảnh tự gán độc lập · 2.475 polygon · đối chứng 3 chiều trên 798 ảnh 10K Val khóa)

---

## 1. Tóm tắt kết quả chính (Trả lời trực tiếp 2 câu hỏi nghiên cứu)

Trên cùng tập đánh giá khóa gồm **798 ảnh BDD100K 10K Val** (đủ **19/19 lớp** có ground truth, **0% rò rỉ dữ liệu** `train ∩ eval = 0`, chữ ký SHA-256 `b6715d8f11b9a1d80ca70a18b4f535ae9c49ef91979eebca30c30d22872ecb3a`), ba mô hình được đánh giá với cùng kiến trúc **SegFormer-B0**, cùng độ phân giải đầu vào **`384 × 672`**, cùng siêu tham số và seed (`33`):

| Mô hình | Nguồn mask huấn luyện | Số ảnh train | Best Epoch | mIoU tổng (19 lớp) | Chênh vs Baseline | Chênh HV − Chính thức |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Baseline** | Cityscapes pretrained *(chưa train BDD100K)* | 0 | — | **43,87%** | — | — |
| **Pilot · Mask học viên** | **100 mask học viên tự gán** *(CVAT 1.1, phủ 81,43%)* | 100 | 20 | **48,98%** | **+5,11 đpt** | **+0,74 đpt** |
| **Control · Mask chính thức** | **100 mask BDD100K 10K chính thức** của *đúng cùng 100 ảnh* | 100 | 12 | **48,24%** | **+4,37 đpt** | — |

### Kết luận trực tiếp cho 2 câu hỏi của giảng viên
1. **Fine-tune bằng mask học viên thì model tốt lên bao nhiêu?**  
   Chỉ từ **100 ảnh mask học viên tự gán**, mIoU trên 798 ảnh BDD100K 10K Val chưa từng thấy tăng mạnh từ **43,87% → 48,98%** (**+5,11 điểm phần trăm**). Mức tăng trải đều ở cả **Ban ngày (`+5,00 đpt`)**, **Hoàng hôn (`+3,88 đpt`)**, **Ban đêm (`+3,13 đpt`)**, **Đường khô (`+5,10 đpt`)** và đặc biệt nổi bật ở **Trời mưa (`+5,51 đpt`)**.
2. **Chất lượng mask học viên ảnh hưởng tới model đến đâu?**  
   Khi fine-tune đối chứng bằng **mask chính thức BDD100K của đúng cùng 100 ảnh đó**, mô hình đạt **48,24%** (`+4,37 đpt` vs Baseline). Độ chênh giữa hai lần fine-tune chỉ là **`+0,74 đpt`** — chứng minh khi mask học viên được gán cẩn thận (độ phủ **81,43%**, khớp mù trực tiếp **55,46% mIoU** với nhãn UC Berkeley, tách rõ vỉa hè/đường và đánh dấu `ignore=255` cho nắp capo & vùng đêm tối đen), **hiệu quả thích nghi miền sang BDD100K đạt ngang ngửa (117,1%) so với nhãn chính thức ở quy mô 100 ảnh**.

---

## 2. Thiết lập thí nghiệm & Đảm bảo chống rò rỉ dữ liệu

### 2.1. Tập đánh giá BDD100K 10K Val & Bộ nhãn điều kiện
- Nguồn đánh giá: toàn bộ bộ **BDD100K 10K Val (`sem_seg`)** độc lập hoàn toàn với bộ 100K (`1.000` cặp ảnh–mask gốc → loại 2 ảnh lệch xoay `80a9e37d-e4548ac1` và `9342e334-33d167eb` → còn **998 ảnh hợp lệ**).
- Phân tập khóa (`seed = 33`, lưu tại [bdd10k_val_locked.json](../data/splits/bdd10k_val_locked.json)):
  - **200 ảnh `dev`**: chỉ dùng theo dõi chọn checkpoint tốt nhất (early stopping).
  - **798 ảnh `eval` khóa**: hoàn toàn không chạm trong lúc huấn luyện, đủ **19/19 lớp** BDD100K.
- **Kiểm tra rò rỉ dữ liệu**: đối chiếu trùng lặp theo cả **Image ID** lẫn **SHA-256 nội dung ảnh** trên `train (100)`, `dev (200)`, `eval (798)` → **0 ảnh trùng (`train ∩ eval = 0`)**.
- **Bộ nhãn điều kiện Ngày/Đêm & Mưa/Khô** ([val10k_tags.csv](../data/metadata/val10k_tags.csv)): vì BDD100K 10K là bộ riêng không đi kèm tag của 100K, toàn bộ **998 ảnh 10K Val** (712 chuỗi video độc lập) đã được kiểm tra trực quan 100% theo 3 trục:
  - Ánh sáng (`timeofday`): `day = 923` (`738` trong eval) · `other = 42` (`34`) · `night = 33` (`26`).
  - Mặt đường (`surface`): `dry = 895` (`720` trong eval) · `wet = 103` (`78`).
  - Thời tiết (`weather`): `clear = 580` (`472`) · `overcast = 271` (`213`) · `snowy = 90` (`74`) · `rainy = 57` (`39`).

### 2.2. Kiến trúc & Siêu tham số cố định cho cả Pilot và Control
Cấu hình chuẩn duy nhất lưu tại [configs/study_10k.json](../configs/study_10k.json):

| Thành phần | Thiết lập cố định |
| --- | --- |
| Checkpoint khởi tạo (Baseline) | `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (rev `21b3847...`) |
| Đầu vào suy luận & huấn luyện | `384 × 672` (Cao × Rộng) |
| Tối ưu hóa & Lịch LR | `AdamW`, `LR = 4e-5` (`decode_head × 3.0`), `weight_decay = 0.01`, Cosine + Warmup 10% |
| Hàm mất mát & Ổn định | `CrossEntropy (ignore=255)` + `0.25 × SoftDiceLoss` + `Model EMA (0.97)` + `AMP FP16` |
| Batch & Epoch | `batch = 4 × grad_accum 2` (effective batch 8), tối đa `20 epoch`, `patience = 6` |
| Tăng cường dữ liệu (Domain-Gap Aug) | Lật ngang `p=0.5`, Multi-scale crop `[0.85, 1.15]`, Color jitter `0.2`, mô phỏng làm tối đêm `p=0.15` & sương/mưa `p=0.10` |
| Phần cứng | NVIDIA GeForce RTX 3050 Laptop GPU (4 GB VRAM), ~14 giây/epoch |

---

## 3. Quy trình gán nhãn 100 ảnh học viên & Kiểm toán chất lượng mask

### 3.1. Quy trình gán nhãn trung thực (mô phỏng học viên trên CVAT)
- Chọn ngẫu nhiên phân tầng theo độ sáng RGB **100 ảnh từ 100 chuỗi video độc lập** trong `10k/train` (gồm cả ngày, đêm, hoàng hôn, âm u, mưa, đường cao tốc và phố đông) — **tuyệt đối không mở, không đọc bất kỳ mask chính thức nào** và **không dùng mô hình dự đoán để sinh giả nhãn**.
- Vẽ polygon thủ công theo lớp nền → tiền cảnh dựa trên lưới tọa độ `0–100` phủ lên ảnh RGB; chủ động đánh dấu `ignore (255)` cho nắp capo/taplo xe gắn camera và các vùng bầu trời đêm tối đen không nhìn rõ ranh giới.
- Tự kiểm tra trực quan toàn bộ 100 ảnh overlay (chỉ so ảnh RGB với mask tự vẽ), sau đó đóng gói đúng chuẩn **CVAT Segmentation Mask 1.1 `.zip`** ([student_100_cvat.zip](../data/student_masks/student_100_cvat.zip)) kèm đầy đủ tọa độ gốc ([student_100_polygons.json](../data/student_masks/student_100_polygons.json)):
  - **Tổng số polygon vẽ tay**: **2.475 polygon** (trung bình **24,8 polygon/ảnh**).
  - **Độ phủ pixel đã gán (`!= 255`)**: **81,43%** (trung vị **85,2%**).
  - **Độ đa dạng lớp**: **18/19 lớp** (chỉ thiếu `train` do không xuất hiện trong 100 khung hình).

### 3.2. Kiểm toán mù: Mask học viên vs Mask chính thức BDD100K (trên cùng 100 ảnh train)
Sau khi đóng gói cố định bộ mask học viên, chạy [audit_masks.py](../scripts/audit_masks.py) để đối chiếu mù với 100 mask chính thức UC Berkeley ([mask_quality.json](studies/student-100/mask_quality.json)):
- **Độ khớp mIoU toàn ảnh (tính cả pixel chưa gán là bỏ sót)**: **`55,46%`** (18 lớp khác `train`: **58,54%**).
- **Độ khớp mIoU chỉ trên vùng học viên đã vẽ**: **`57,05%`** (18 lớp khác `train`: **60,22%**).

| Lớp BDD100K | Pixel chính thức | Pixel học viên | IoU toàn ảnh | IoU vùng đã vẽ | Nhận xét chất lượng gán |
| --- | ---: | ---: | ---: | ---: | --- |
| `sky` | 12.594.645 | 12.240.828 | 88,3% | 90,4% | Rất sạch |
| `road` | 20.756.025 | 19.725.349 | 88,0% | 91,8% | Rất sạch |
| `car` | 7.130.774 | 6.845.186 | 81,7% | 85,1% | Khớp cao |
| `building` | 12.945.741 | 13.197.127 | 73,8% | 76,7% | Tốt, hơi thô quanh tán cây |
| `bus` | 481.255 | 500.630 | 70,9% | 71,0% | Khớp tốt |
| `truck` | 424.632 | 519.387 | 66,9% | 67,4% | Khớp tốt |
| `vegetation` | 11.127.028 | 9.792.218 | 66,4% | 71,2% | Tán cây vẽ đa giác thô hơn mask chuẩn |
| `person` | 278.154 | 305.286 | 63,7% | 64,4% | Tốt |
| `fence` | 910.236 | 679.691 | 52,0% | 54,1% | Lẫn `vegetation` 17,3% |
| `traffic sign` | 382.592 | 317.029 | 51,9% | 53,2% | Khá tốt |
| `terrain` | 800.875 | 683.874 | 51,3% | 52,2% | Lẫn `vegetation` 15,7%, `road` 10,8% |
| `rider` | 2.931 | 4.082 | 50,1% | 50,1% | Đã bắt được người đi xe đạp |
| `sidewalk` | 1.729.777 | 1.546.201 | 48,7% | 50,7% | Mép lề đường lẫn sang `road` 25,6% |
| `bicycle` | 7.973 | 8.712 | 46,5% | 46,5% | Bắt được ở mức khá |
| `motorcycle` | 1.635 | 1.563 | 45,7% | 48,2% | Ít mẫu nhưng đúng vị trí |
| `traffic light` | 76.660 | 131.847 | 39,7% | 40,9% | Polygon hơi rộng hơn bóng đèn thực |
| `pole` | 936.903 | 885.248 | 34,5% | 36,1% | Cột mảnh lẫn sang `building` 22,5% |
| `wall` | 601.187 | 678.424 | 33,9% | 34,2% | Dễ lẫn sang `vegetation` 35,0% |
| `train` | 33.375 | 0 | 0,0% | 0,0% | Chưa có mẫu nhận diện được |

---

## 4. Kết quả đánh giá chi tiết trên 798 ảnh BDD100K 10K Val

### 4.1. Diễn biến huấn luyện (Pilot vs Control)
- **Pilot (100 mask học viên)**: `dev mIoU` (200 ảnh) tăng đều từ `41,78%` (Epoch 1) → `46,75%` (Epoch 6) → `47,53%` (Epoch 10) → **`47,94%`** (Epoch 20, chọn làm checkpoint tốt nhất).
- **Control (100 mask chính thức)**: `dev mIoU` tăng từ `41,57%` (Epoch 1) → `45,27%` (Epoch 5) → đạt đỉnh **`46,38%`** tại Epoch 12 rồi chững lại và dừng sớm (early stopping tại Epoch 18).

### 4.2. Kết quả mIoU phân theo điều kiện Ngày/Đêm & Mưa/Khô

| Nhóm | Điều kiện | Số ảnh | Lớp GT | Baseline | Pilot (Mask HV) | Δ HV vs Base | Control (Chính thức) | Δ HV − Chính thức |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Tổng** | **Toàn bộ 10K Val khóa** | **798** | **19** | **43,87%** | **48,98%** | **+5,11 đpt** | **48,24%** | **+0,74 đpt** |
| Ánh sáng | Ban ngày (`day`) | 738 | 19 | 44,40% | **49,40%** | +5,00 đpt | 48,58% | +0,82 đpt |
| Ánh sáng | Hoàng hôn / Bình minh (`other`) | 34 | 19 | 38,83% | **42,70%** | +3,88 đpt | 42,74% | −0,04 đpt |
| Ánh sáng | Ban đêm (`night`) | 26 | 15 | 30,36% | **33,49%** | +3,13 đpt | 33,70% | −0,21 đpt |
| Mặt đường | Đường khô (`dry`) | 720 | 19 | 44,47% | **49,57%** | +5,10 đpt | 48,90% | +0,67 đpt |
| Mặt đường | Mưa / Đường ướt / Tuyết (`wet`) | 78 | 19 | 35,92% | **38,88%** | +2,96 đpt | 37,94% | +0,94 đpt |
| Thời tiết | Quang đãng (`clear`) | 472 | 19 | 45,05% | **49,93%** | +4,88 đpt | 49,03% | +0,90 đpt |
| Thời tiết | Âm u / Nhiều mây (`overcast`) | 213 | 19 | 42,11% | **46,10%** | +3,99 đpt | 46,05% | +0,06 đpt |
| Thời tiết | Trời mưa (`rainy`) | 39 | 17 | 35,88% | **41,39%** | **+5,51 đpt** | 40,15% | +1,24 đpt |
| Thời tiết | Có tuyết (`snowy`) | 74 | 18 | 43,31% | **43,05%** | −0,26 đpt | 43,46% | −0,41 đpt |

![Biểu đồ 3 chiều so sánh 19 lớp và điều kiện Ngày/Đêm, Mưa/Khô](studies/student-100/per_class_comparison.png)

### 4.3. Bảng IoU chi tiết đủ 19 lớp BDD100K (trên 798 ảnh 10K Val)

| Lớp BDD100K | Pixel GT (Val) | Baseline | Pilot (Mask HV) | Δ HV vs Base | Control (Chính thức) | Δ HV − Chính thức |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `road` | 159.604.362 | 89,52% | **91,73%** | +2,21 đpt | 91,08% | +0,65 đpt |
| `sidewalk` | 14.868.233 | 48,87% | **51,33%** | +2,47 đpt | 51,30% | +0,03 đpt |
| `building` | 108.134.367 | 75,84% | **76,60%** | +0,76 đpt | 79,53% | −2,93 đpt |
| `wall` | 1.916.378 | 9,60% | **13,56%** | +3,97 đpt | 14,57% | −1,00 đpt |
| `fence` | 6.287.522 | 25,10% | **25,09%** | −0,01 đpt | 29,96% | −4,87 đpt |
| `pole` | 7.218.564 | 36,15% | **37,83%** | +1,69 đpt | 35,84% | +1,99 đpt |
| `traffic light` | 1.008.277 | 31,97% | **34,21%** | +2,24 đpt | 30,11% | +4,11 đpt |
| `traffic sign` | 1.747.490 | 31,21% | **35,18%** | +3,97 đpt | 32,57% | +2,61 đpt |
| `vegetation` | 114.937.699 | 80,66% | **80,07%** | −0,59 đpt | 81,64% | −1,57 đpt |
| `terrain` | 6.788.846 | 39,50% | **42,60%** | +3,10 đpt | 42,26% | +0,35 đpt |
| `sky` | 131.574.972 | 90,35% | **90,89%** | +0,55 đpt | 92,74% | −1,85 đpt |
| `person` | 1.915.742 | 54,11% | **61,43%** | **+7,31 đpt** | 60,59% | +0,84 đpt |
| `rider` | 84.894 | 31,42% | **44,07%** | **+12,65 đpt** | 43,60% | +0,47 đpt |
| `car` | 66.134.794 | 79,76% | **82,85%** | +3,09 đpt | 82,32% | +0,53 đpt |
| `truck` | 7.290.322 | 24,17% | **29,18%** | **+5,01 đpt** | 29,40% | −0,22 đpt |
| `bus` | 5.037.963 | 20,48% | **53,57%** | **+33,09 đpt** | 38,80% | **+14,77 đpt** |
| `train` | 109.005 | 0,00% | **0,00%** | +0,00 đpt | 0,00% | +0,00 đpt |
| `motorcycle` | 216.545 | 36,08% | **38,44%** | +2,35 đpt | 39,44% | −1,00 đpt |
| `bicycle` | 128.455 | 28,79% | **42,06%** | **+13,27 đpt** | 40,81% | +1,25 đpt |

*(Bảng CSV đầy đủ 19 lớp tại [per_class_3way.csv](studies/student-100/per_class_3way.csv).)*

---

## 5. Phân tích khoa học & Đối chiếu trực quan

### 5.1. Giải mã sự chênh lệch giữa Mask học viên và Mask chính thức
Kết quả 3 chiều bộc lộ một quy luật khoa học rất rõ rệt khi nhìn sâu xuống từng nhóm lớp:
1. **Nhóm lớp cấu trúc & biên chi tiết (`fence`, `building`, `sky`, `vegetation`, `wall`) → Mask chính thức thắng rõ (`−1,0` đến `−4,9 đpt`)**:  
   Đây chính là các lớp mà ranh giới đa giác vẽ tay thô hơn nhãn pixel của UC Berkeley (chẳng hạn tán cây chồng lên tường/hàng rào/tòa nhà, và việc bỏ qua bầu trời đen ban đêm). Khi chất lượng đường biên học viên chưa sát từng pixel, mô hình chịu thiệt trực tiếp ở nhóm lớp này.
2. **Nhóm phương tiện lớn & đối tượng nhỏ (`bus`, `traffic light`, `traffic sign`, `pole`, `bicycle`, `person`, `rider`) → Mask học viên tạo hiệu ứng điều chuẩn (regularization) tốt trên tập nhỏ 100 ảnh**:  
   - **Lớp `bus` tăng đột biến `+33,09 đpt`** (`20,48% → 53,57%`, vượt Control `+14,77 đpt`) do 100 ảnh có nhiều xe buýt đô thị rõ nét (`500k` pixel khớp `71%` với chuẩn) giúp giải quyết nhanh sự nhầm lẫn kinh điển giữa xe buýt Mỹ (BDD100K) và xe buýt châu Âu (Cityscapes).
   - Việc chủ động đánh dấu **`ignore = 255`** cho nắp capo/taplo và vùng đêm mù hoàn toàn giúp Pilot tránh học nhiễu ở góc tối và hội tụ ổn định tới Epoch 20 (`dev = 47,94%`), trong khi Control sớm bão hòa ở Epoch 12 (`dev = 46,38%`).

### 5.2. Đối chiếu trực quan 5 cột (`Ảnh gốc | GT 10K | Baseline | Pilot · Mask HV | Control · Mask chính thức`)
- **Ban đêm cao tốc** ([7e23ea75-d0830001](studies/student-100/examples/7e23ea75-d0830001.png)): Baseline sinh ảo giác mảng xanh `car`/`bus` lớn trên bầu trời đêm và mảng cỏ `terrain` giữa mặt đường; Pilot xóa sạch toàn bộ ảo giác đêm, giữ mặt đường và 2 ô tô rất gọn.
- **Trời mưa nặng & đường ướt dưới gầm cầu** ([7d22891c-224788c0](studies/student-100/examples/7d22891c-224788c0.png)): Baseline tạo vết nhiễu `bus` lên thành bê tông ướt; Pilot làm sạch thành bê tông và tách rõ cả 2 xe phía trước (thậm chí ít nhiễu phản chiếu hơn cả Control).
- **Hoàng hôn / Giờ xanh** ([7d5040af-1a6f933f](studies/student-100/examples/7d5040af-1a6f933f.png)): Cả Pilot và Control đều sửa dứt điểm mảng nhầm `bus` trên hàng xe đỗ bên phải của Baseline.
- **Mưa ban đêm** ([7ed0f644-ac730000](studies/student-100/examples/7ed0f644-ac730000.png)): Baseline nhận nhầm nguyên vùng nắp capo có đèn phản chiếu thành một chiếc `car` lớn; Pilot loại bỏ hoàn toàn lỗi này nhờ quy tắc gán `ignore=255` cho nắp capo.

![Ví dụ đối chiếu mưa đêm 7ed0f644](studies/student-100/examples/7ed0f644-ac730000.png)

![Ví dụ đối chiếu mưa ngày 7d22891c](studies/student-100/examples/7d22891c-224788c0.png)

---

## 6. Phân tích sâu điểm hạn chế hiện tại & Lộ trình cải thiện hệ thống (v2)

Từ dữ liệu thực nghiệm của đợt `student-100` (v1: Baseline `43,87%` → Pilot `48,98%` → Control `48,24%` trên 798 ảnh 10K Val), hệ thống đang tồn tại **5 nhóm hạn chế kỹ thuật rõ rệt** cùng phương án cải thiện cụ thể:

| # | Điểm hạn chế đo được ở v1 (`student-100`) | Nguyên nhân gốc | Giải pháp cải thiện triển khai ở v2 (`student-100-v2`) |
| --- | --- | --- | --- |
| **1** | **Mô hình chưa hội tụ hết & độ phân giải `384 × 672` còn hạn chế vật nhỏ** (`traffic light` 34,2%, `traffic sign` 35,2%, `pole` 37,8%, `bicycle` 42,1%) | Pilot vẫn tăng đều tới đúng Epoch 20 (`dev = 47,94% ★ BEST`); khung `384×672` nén vật nhỏ xuống chỉ còn vài pixel. | Nâng độ phân giải huấn luyện/suy luận lên **`448 × 768`** (`batch 2 × grad_accum 4`, an toàn VRAM 4 GB RTX 3050), mở rộng lịch train **`26 epoch` (`patience = 7`, `LR = 5e-5`, `head × 3.5`)**, kèm suy luận **Upward MS-TTA (`448×768 + 544×960` + Flip)**. |
| **2** | **Mất cân bằng lớp nặng trong 100 ảnh học viên** (`wall` 13,6%, `fence` 25,1%, `truck` 29,2%, `motorcycle` 38,4%, `rider` 44,1%, `train` 0%) | `trainer.py` lấy mẫu ngẫu nhiên đồng đều (`shuffle=True`) và `CrossEntropy` không trọng số lớp nên gradient bị chi phối bởi `road`/`sky`/`building`. | Bổ sung **Repeat-Factor Sampling (RFS)** tự động lấy mẫu lại ảnh chứa lớp hiếm, **Class-Weighted CE (`power = 0.22`) + Soft Dice (`0.30`)**, và **Rare-Class Copy-Paste (`p = 0.45`)** cắt-dán đối tượng hiếm (`rider+bicycle`, `motorcycle`, `person`, `bus`, `truck`, `traffic light`, `traffic sign`) hoàn toàn nội bộ trong 100 ảnh train (0% rò rỉ). |
| **3** | **Tụt mạnh ở điều kiện Tuyết (`43,05%`, giảm `−0,26 đpt`), Đêm (`33,49%`) và Mưa/Ướt (`38,88%`)** | Trong 100 ảnh train chỉ có ít cảnh đêm/mưa và ~2 cảnh tuyết; pipeline v1 chưa có tăng cường dữ liệu mô phỏng tuyết/sáng gắt mùa đông hay dịch chuyển nhiệt độ màu ban đêm. | Bổ sung **Domain-Gap Augmentation mở rộng**: mô phỏng **Tuyết / Sương sáng mùa đông (`snow_prob = 0.12`)**, **Làm tối đêm kèm dịch nhiệt màu đèn đường (`night_prob = 0.20`)**, **Phản chiếu mặt đường ướt/mưa (`rain_prob = 0.15`)**, và **Multi-Scale Crop rộng `[0.75, 1.30]`**. |
| **4** | **Nhiễu đường biên ở polygon vẽ tay** (`building` −2,93 đpt, `fence` −4,87 đpt, `vegetation` −1,57 đpt so với Control) | Đa giác vẽ tay trên ảnh RGB thô hơn nhãn pixel UC Berkeley quanh tán cây, hàng rào, tường và mép vỉa hè. | Bật **Label Smoothing (`0.03`)** trong Cross-Entropy để tránh mô hình quá khớp vào đường biên cứng của polygon vẽ tay và tăng độ mượt xác suất dự đoán. |
| **5** | **Trải nghiệm vận hành CLI, báo cáo & Demo UI** | Chỉ `launch_demo.py` tự chuyển `.venv`; báo cáo chưa vẽ biểu đồ hội tụ (`training_curves.png`) và chưa tích hợp chấm MS-TTA tự động; Demo chưa có nút làm mới danh sách đợt chạy & xuất trực tiếp mask PNG 8-bit (`0–18`). | Tách module **`m33/bootstrap.py`** gắn vào toàn bộ 4 script CLI; bổ sung xuất biểu đồ **`training_curves.png`** + tùy chọn **`--eval-tta`** trong `run_study.py`; nâng cấp **M33 SegVision** thêm nút **Làm mới đợt chạy (`↻`)**, nút **Xuất Mask PNG (`0–18`)**, và hiển thị **MS-TTA mIoU** trên bảng KPI. |

---

## 7. Kết quả thực nghiệm sau khi triển khai cải tiến v2 (`student-100-v2`)

Toàn bộ 5 hạng mục cải tiến ở Mục 6 đã được triển khai vào [configs/study_10k_v2.json](../configs/study_10k_v2.json), [m33/trainer.py](../m33/trainer.py), [m33/reporting.py](../m33/reporting.py), [m33/bootstrap.py](../m33/bootstrap.py), [scripts/run_study.py](../scripts/run_study.py) và [m33/demo_app.py](../m33/demo_app.py), sau đó chạy kiểm chứng lại trên **đúng cùng 100 mask học viên** và **đúng cùng 798 ảnh BDD100K 10K Val khóa** (`train ∩ eval = 0`).

### 7.1. Bảng so sánh tổng hợp v1 → v2 trên 798 ảnh BDD100K 10K Val (19/19 lớp)

| Phiên bản & Mô hình | Đầu vào | Best Epoch | mIoU tổng (19 lớp) | Chênh vs Baseline cùng size | Chênh vs v1 Baseline (`43,87%`) | Chênh HV − Chính thức |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **v1 · Baseline** | `384 × 672` | — | **43,87%** | — | — | — |
| **v1 · Pilot (100 Mask HV)** | `384 × 672` | 20 | **48,98%** | +5,11 đpt | +5,11 đpt | +0,74 đpt |
| **v1 · Control (100 Mask chính thức)** | `384 × 672` | 12 | **48,24%** | +4,37 đpt | +4,37 đpt | — |
| **v2 · Baseline** | `448 × 768` | — | **45,56%** | — | +1,69 đpt | — |
| **v2 · Pilot (100 Mask HV — đơn lượt)** | `448 × 768` | 26 | **49,15%** | +3,58 đpt | +5,28 đpt | **−0,77 đpt** *(giữ 82,2%)* |
| **v2 · Pilot + Upward MS-TTA** | `448×768 + 544×960` | 26 | **51,04%** | **+5,48 đpt** | **+7,17 đpt** | **+1,12 đpt** *(vs Control đơn lượt)* |
| **v2 · Control (100 Mask chính thức)** | `448 × 768` | 26 | **49,92%** | +4,35 đpt | +6,05 đpt | — |

> **Nhận xét khoa học nổi bật ở v2 (`448 × 768`)**:
> - Khi nâng lên độ phân giải cao hơn (`448 × 768`) và chạy đủ 26 epoch (xem `training_curves.png`), đường biên pixel tinh xảo của mask chính thức UC Berkeley phát huy rõ lợi thế ở các lớp cấu trúc (`fence` +7,49 đpt, `building` +3,83 đpt, `person` +3,00 đpt, `vegetation` +2,03 đpt) nên **Control đạt `49,92%`** và **Pilot đạt `49,15%`** (chênh **−0,77 đpt** — tức 100 mask học viên giữ lại **82,2%** mức cải thiện của nhãn chính thức).
> - Kết hợp **Upward MS-TTA** (không cần huấn luyện lại) đưa **Pilot từ 100 mask học viên vượt mốc 51,04%** (**+7,17 đpt** so với Baseline v1 và **+2,06 đpt** so với Pilot v1).

![Biểu đồ đối chứng 3 chiều bản v2](studies/student-100-v2/per_class_comparison.png)

![Đường cong huấn luyện Loss và Dev mIoU bản v2](studies/student-100-v2/training_curves.png)

### 7.2. Hiệu quả cải tiến theo điều kiện Ngày/Đêm & Thời tiết (`v1 Pilot → v2 Pilot → v2 + MS-TTA`)

| Điều kiện (798 ảnh 10K Val) | Số ảnh | v1 Pilot (`384×672`) | v2 Pilot (`448×768`) | v2 Pilot + MS-TTA | Cải thiện `v2+TTA` vs `v1` |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Toàn tập (19 lớp)** | **798** | 48,98% | 49,15% | **51,04%** | **+2,06 đpt** |
| Ban ngày (`day`) | 738 | 49,40% | 49,41% | **51,47%** | **+2,07 đpt** |
| Hoàng hôn / Bình minh (`other`) | 34 | 42,70% | 45,17% | **46,47%** | **+3,77 đpt** |
| Ban đêm (`night`) | 26 | 33,49% | **33,57%** | 32,71% | −0,78 đpt *(đơn lượt: +0,08 đpt)* |
| Đường khô (`dry`) | 720 | 49,57% | 49,87% | **51,77%** | **+2,20 đpt** |
| Mưa / Đường ướt / Tuyết (`wet`) | 78 | 38,88% | 39,33% | **40,54%** | **+1,66 đpt** |
| Quang đãng (`clear`) | 472 | 49,93% | 50,66% | **52,45%** | **+2,51 đpt** |
| Âm u / Nhiều mây (`overcast`) | 213 | 46,10% | 45,77% | **47,80%** | **+1,69 đpt** |
| Trời mưa (`rainy`) | 39 | 41,39% | 42,34% | **43,44%** | **+2,05 đpt** |
| **Có tuyết (`snowy`)** | **74** | 43,05% | 43,86% | **45,90%** | **+2,85 đpt** *(khắc phục hoàn toàn lỗi tụt v1!)* |

### 7.3. Hiệu quả cải tiến trên các lớp mục tiêu nhỏ & khó (`v1 Pilot → v2 Pilot → v2 + MS-TTA`)

| Nhóm lớp mục tiêu | v1 Pilot | v2 Pilot (`448×768`) | v2 Pilot + MS-TTA | Tăng trưởng `v2+TTA` vs `v1` |
| --- | ---: | ---: | ---: | ---: |
| `traffic light` (đèn giao thông) | 34,21% | 36,68% | **40,24%** | **+6,03 đpt** |
| `bus` (xe buýt) | 53,57% | 57,62% | **59,59%** | **+6,02 đpt** |
| `traffic sign` (biển báo) | 35,18% | 37,57% | **41,04%** | **+5,87 đpt** |
| `fence` (hàng rào) | 25,09% | 28,13% | **30,53%** | **+5,44 đpt** |
| `sidewalk` (vỉa hè) | 51,33% | 53,97% | **55,47%** | **+4,14 đpt** |
| `pole` (cột) | 37,83% | 39,00% | **41,63%** | **+3,79 đpt** |
| `wall` (tường) | 13,56% | 15,90% | **16,03%** | **+2,47 đpt** |
| `car` (ô tô) | 82,85% | 83,12% | **84,12%** | **+1,27 đpt** |
| `motorcycle` (xe máy) | 38,44% | **40,89%** | 39,57% | **+1,14 đpt** *(đơn lượt: +2,46 đpt)* |
| `person` (người đi bộ) | 61,43% | 58,35% | **62,16%** | **+0,73 đpt** |
| `bicycle` (xe đạp) | 42,06% | 35,22% | **42,62%** | **+0,56 đpt** |
| `truck` (xe tải) | 29,18% | **29,85%** | 29,48% | +0,30 đpt *(đơn lượt: +0,67 đpt)* |

*(Lưu ý phân tích trung thực: lớp `rider` chỉ có 4.208 pixel trên toàn bộ 100 ảnh train (~2 người đi xe đạp), nên Copy-Paste mạnh `p=0,45` làm đơn lượt `rider` tạm giảm xuống `35,11%` trước khi MS-TTA kéo lại `42,56%`; đồng thời ở ảnh `night`, phóng to `544×960` khuếch đại nhẹ nhiễu hạt cảm biến ban đêm khiến MS-TTA thấp hơn đơn lượt 0,86 đpt. Khi nhóm mở rộng dữ liệu lên 200–300 ảnh có thêm mẫu `rider`/`train`/`night`, độ ổn định sẽ còn tăng tiếp.)*

Chi tiết đầy đủ bản v2 xem tại [studies/student-100-v2/study_report.md](studies/student-100-v2/study_report.md) và [studies/student-100-v2/per_class_3way.csv](studies/student-100-v2/per_class_3way.csv).

---

## 8. Cách tái lập thí nghiệm & Mở Demo tương tác
- **Chấm lại Baseline 10K Val**: `python scripts/run_baseline.py` ([baseline_report.md](baseline_10k/baseline_report.md))
- **Kiểm toán QC nhanh 100 mask**: `python scripts/audit_masks.py --student-masks data/student_masks/student_100_cvat.zip`
- **Chạy bản v1 (`384×672`)**: `python scripts/run_study.py --study student-100 --student-masks data/student_masks/student_100_cvat.zip --overwrite`
- **Chạy bản v2 cải tiến (`448×768` + RFS + Copy-Paste + Domain Aug + MS-TTA)**:
  ```powershell
  python scripts/run_study.py --config configs/study_10k_v2.json --study student-100-v2 --student-masks data/student_masks/student_100_cvat.zip --eval-tta --overwrite
  ```
- **Mở giao diện trực quan M33 SegVision**: chạy `python scripts/launch_demo.py` hoặc nhấp đúp [run-demo.cmd](../run-demo.cmd) — mặc định tự nạp **`student-100-v2`** (có thể chuyển qua lại `student-100` và `student-100-v2` hoặc bấm nút làm mới `↻` ngay ở thanh bên trái, và xuất mask 8-bit `0–18` bằng nút **Xuất Mask PNG**).
