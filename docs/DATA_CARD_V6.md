# Dataset Card: M33 BDD100K Curated Semantic Segmentation (`v6 · 1,245 Images`)

> **Tài liệu chuẩn Quản trị Dữ liệu Doanh nghiệp (Data Card)** — Mô tả đầy đủ nguồn gốc dữ liệu, quy ước gán nhãn Mỹ/Châu Âu (`Ontology`), nhật ký loại bỏ thủ công bằng mắt (`Human QA Rejection Log`), ràng buộc vật lý của bộ ghép Copy-Paste và kết quả kiểm toán chống rò rỉ (`SHA-256`).

---

## 1. Thông Tin Định Danh & Phiên Bản (Dataset Metadata)

| Thuộc tính | Giá trị chuẩn hóa |
| :--- | :--- |
| **Tên bộ dữ liệu** | `M33-BDD100K-Curated-v6` (`student_curated_v6_1250_cvat.zip`) |
| **Định dạng lưu trữ** | CVAT for Images 1.1 (`labelmap.txt` + `ImageSets/Segmentation/default.txt` + `SegmentationClass/*.png`) |
| **Không gian nhãn** | `19` lớp chuẩn Cityscapes/BDD100K (`ID 0..18`) + `255` (`IGNORE / VOID` cho vùng biên bất đồng) |
| **Tổng quy mô** | **`1.245` ảnh** = **`1.095` video thực độc lập** (`985` train + `110` dev) + **`150` ảnh ghép Smart Copy-Paste `v6`** |
| **Nguồn ảnh gốc** | **100% nội bộ BDD100K**: `10k/train` (`869` ảnh) + `10k/test` (`209` ảnh) + `100k/train` (`17` cảnh tàu đã duyệt mắt) |
| **Chính sách nhãn gốc Train** | **0% sao chép nhãn gốc `labels/sem_seg/masks/train` của BDD100K** vào quá trình tạo hoặc sửa mask |
| **Độ phân giải ảnh & mask** | Nguyên bản `1280×720` (mọi mask đồng bộ tuyệt đối 1:1 từng pixel với ảnh gốc) |
| **Độ phủ pixel có nhãn** | **`89,01%`** (`10,99%` là vùng viền mờ/bất đồng được đánh dấu `255 IGNORE` để tránh dạy nhiễu) |
| **Kiểm toán chống rò rỉ Val** | **`0 / 1.245` trùng ID · `0` trùng Video ID · `0` trùng SHA-256** với `998` ảnh tập khóa `bdd10k_val_locked.json` |
| **Dấu vân tay tập Val khóa** | `c8adcbe0f759a70a6c1654da281d1bc193dfcdeb59e5223c77b4d8b46f8ad6cf` (`seed=33`, loại 2 ảnh lỗi gốc `80a9e37d`, `9342e334`) |

---

## 2. Cơ Chế Gán Nhãn Đồng Thuận Kép & Hiệu Chuẩn Giao Thông Mỹ (`v6 Engine`)

### 2.1. Kiến Trúc Hai Chuyên Gia Độc Lập (`Dual-Teacher Super-Res Consensus`)
Mỗi ảnh thực được suy luận ở độ phân giải siêu nét **`832×1472`** kèm **Lật ngang trung bình xác suất (`HFlip-TTA`)** qua hai mô hình hoàn toàn khác nhau về tập tiền huấn luyện (và **khác họ kiến trúc** với bộ ba `SegFormer / DINOv2 / ConvNeXt` dùng ở pha huấn luyện học viên):
1. **Teacher A (Chuyên gia chuẩn 19 lớp đường phố)**: `facebook/mask2former-swin-large-cityscapes-semantic`
2. **Teacher B (Chuyên gia 65 lớp đường phố toàn cầu — mạnh về Mỹ)**: `facebook/mask2former-swin-large-mapillary-vistas-semantic`

### 2.2. Bảng Ánh Xạ & Hiệu Chuẩn Quy Ước Mỹ (`EU-to-US Ontology Alignment`)
Giải quyết triệt để 3 sai lệch hệ thống khi áp dụng mô hình học trên dữ liệu Đức (`Cityscapes`) sang đường phố Mỹ (`BDD100K`):

| Quy tắc Ontology `v6` | Xử lý trên bản cũ (`v5`) | Xử lý chuẩn hóa trên bản `v6` | Tác động kiểm chứng A/B (40 ảnh khó) |
| :--- | :--- | :--- | :---: |
| **Semi-Trailer (`Mapillary ID 60`)** | Gán về `255 VOID` (mất đuôi container) | Ánh xạ trực tiếp sang **`truck (14)`** cùng `Truck (61)` | Gộp trọn đầu kéo + rơ-moóc |
| **US Pickup Truck Calibration** | Cityscapes gọi bán tải Mỹ là `car (13)` | Khi `Mapillary[truck] >= 0,38` & `Cityscapes[car] >= 0,35` → chuyển sang **`truck (14)`** | **`+5,44 pp` IoU `truck`** |
| **Retaining Wall (`Mapillary ID 6`)** | Dễ bị nuốt vào `building (2)` hoặc `255` | Khôi phục trọng số đồng thuận cho **`wall (3)`** | **`+8,76 pp` IoU `wall`** |
| **Traffic Sign (Front & Back)** | Chỉ giữ mặt trước (`ID 50`) | Giữ đồng nhất cả mặt trước (`50`) và mặt sau (`49`) vào **`traffic sign (7)`** | Không tụt recall biển báo |
| **Zero-False-Positive Train Lock** | Có nguy cơ lem sang xe tải/cầu vượt | Khóa cứng `fused[train] = 0` trên toàn bộ `1.072` cảnh phố không nằm trong danh sách tàu thật đã duyệt mắt | **0% nhiễu `train` giả** |

---

## 3. Nhật Ký Kiểm Duyệt Bằng Mắt (`Human / Visual QA Log`)

Toàn bộ các ứng viên lớp siêu hiếm `train` (quét từ `10k/train`, `10k/test`, và `70.000` metadata `100k/train`) và các ảnh có độ đồng thuận thấp nhất đều được xuất thành lưới đối chiếu trực quan và **kiểm tra trực tiếp bằng mắt**:

- **Vòng 1 (Sàng lọc ứng viên `train` đa nguồn)**: Loại bỏ ~65% cảnh dương tính giả (xe tải thùng trắng FedEx/UPS, xe bus dài, cầu vượt đường sắt không có tàu, biển quảng cáo hông xe), tuyển chọn các đoàn tàu thật (Caltrain, San Francisco Muni Light-Rail, NYC Subway trên cao, cable-car).
- **Vòng 2 (Duyệt bảng QA sau khi sinh mask `v6` — Loại bỏ 5 khung hình lỗi biên)**:
  1. `569d86dc-04ea6451`: Mưa đêm kèm chói đèn pha làm vùng `train` tràn lên nền trời và tán cây (`252.275 px`, độ đồng thuận `24%`) → **Loại bỏ**.
  2. `6ebc6d1d-32aadf6f`: Mặt nạ `train` dính kèm dầm thép dưới cầu vượt (`104.140 px`) → **Loại bỏ** để không cắt dầm cầu vào ngân hàng Copy-Paste.
  3. `780bd0bb-cc1c8e46`: Tàu điện quá tối ở xa ban đêm, bị bỏ sót (`train = 0 px`, đồng thuận `68%`) → **Loại bỏ**.
  4. `e7dff657-53e4a3fe`: Nhiễu biên xe shuttle trắng (`đồng thuận 56%`) → **Loại bỏ**.
  5. `c4e926af-54c0843b`: Bóng phản chiếu kính lái nặng nửa trái khung hình (`đồng thuận 76%`) → **Loại bỏ**.
- **Kết quả cuối cùng**: **`1.095` video thực sạch 100%**, trong đó **`23` video tàu thật sắc nét** (`15` video nằm trong tập `real_train` tạo ra `18` vật thể mẫu hoàn chỉnh, số còn lại nằm độc lập trong tập `dev` để kiểm thử tổng quát hóa).

---

## 4. Đặc Tả Kỹ Thuật Smart Copy-Paste Phối Cảnh Mặt Đường (`+150` Ảnh `v6`)

Toàn bộ `150` ảnh ghép nằm tại `data/student_masks/v6_extra_images/aug_cp_*.jpg` được sinh ra với các ràng buộc nghiêm ngặt:

1. **Cách ly tuyệt đối `Train ↔ Dev ↔ Val`**: Phân tầng `1.095` ảnh thực thành `985 real_train` và `110 real_dev` (`seed=33`) **trước** khi cắt vật thể. Ngân hàng vật thể cắt chỉ lấy từ `985 real_train` (`0` ảnh ghép nào chứa mảnh cắt hoặc ảnh nền từ `dev` hay `val`).
2. **Ngân hàng vật thể sạch (`Clean Instance Bank`)**:
   - `train`: `18` khối tàu nguyên vẹn (`>= 4.800 px`, `h >= 38`, `w >= 44`, độ đặc `>= 35%` — loại sạch mảnh vụn ở xa).
   - `rider_motorcycle`: `46` cụm `(người lái + xe máy)` nguyên khối từ `45` video độc lập.
   - `rider_bicycle`: `92` cụm `(người lái + xe đạp)` nguyên khối từ `88` video độc lập.
   - `motorcycle` (đỗ độc lập): `52` xe máy không có người ngồi (`rider_overlap < 30 px` — không bao giờ cắt cụt đầu người lái!).
   - `bicycle` (đỗ độc lập): `92` xe đạp đỗ độc lập từ `79` video.
   - `truck`: `231` xe tải/bán tải sạch từ `203` video (dùng làm vật thể phụ trợ).
3. **Ràng buộc vật lý mặt đường & chống chồng lấn**:
   - Tỷ lệ phóng/thu tính theo khoảng cách tới đường chân trời (`horizon = 0,32`): `scale = (dst_y_bottom - 0.32) / (src_y_bottom - 0.32)`.
   - Bắt buộc vùng đáy vật thể (kể cả `train`) tiếp xúc mặt đường/vỉa hè (`ground_match >= 42%`) và giới hạn trần bầu trời (`sky_overlap <= 20%`).
   - Mặt nạ khóa `forbidden_mask` giãn nở `9×9 px` đảm bảo vật thể ghép thứ hai **không bao giờ đè lên vật thể ghép thứ nhất**, đồng thời cấm đè lên người đi bộ/xe hai bánh có sẵn (`<= 140 px`).
   - **Hòa trộn quang học**: Khớp ánh sáng cùng nhóm (`day↔day`, `dusk↔dusk`, `night↔night`), hiệu chỉnh gain màu cục bộ, vẽ bóng đổ tiếp đất dưới bánh xe trên lớp `road/sidewalk/terrain`, và làm mềm viền bằng alpha Gaussian `2px`.

---

## 5. Kết Quả Kiểm Toán Hậu Kỳ (`Post-Freeze Quality Audit`)

Đối chiếu tự động trên toàn bộ **`869` ảnh thực thuộc `10k/train`** có nhãn chính thức UC Berkeley (`reports/data_audit_v6/mask_quality_v6.json`):

- **Trung vị khớp từng pixel (`Median Pixel Agreement`)**: **`94,78%`** *(so với `91,10%` ở bản `v2` cũ)*
- **Trung bình khớp từng pixel (`Mean Pixel Agreement`)**: **`92,24%`** *(so với `88,71%` ở bản `v2` cũ)*
- **Tỷ lệ ảnh đạt độ chuẩn `>= 90%`**: **`713 / 869` ảnh (`82,0%`)** *(so với chỉ `57,0%` ở bản `v2` cũ)*
- **Hạn chế minh bạch đã biết**:
  - Lớp `train` trên tập khóa 998 Val vốn cực kỳ thưa (chỉ xuất hiện ở vài ảnh đơn lẻ có tỷ lệ pixel rất nhỏ), do đó đánh giá công bằng cần luôn báo cáo song song cả **mIoU 19 lớp** và **mIoU 18 lớp (bỏ `train`)** cùng **FW-IoU** và **Pixel Accuracy**.
  - Vì `v6` có `209` ảnh từ `10k/test` và `17` ảnh từ `100k/train` (vốn không có nhãn công khai của BDD100K), chỉ số đối chiếu hậu kỳ đo trên tập con `869` ảnh `10k/train`; tuy nhiên toàn bộ `226` ảnh mở rộng này đều chạy chung đúng động cơ `v6` và đã qua kiểm duyệt lưới ảnh QA.
