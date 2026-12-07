<div align="center">

# M33 · Data-Centric Semantic Segmentation Engine (BDD100K · 19 Classes)

**Hệ thống Tái cấu trúc Dữ liệu, Kiểm định Nhãn Kép (Dual-AI + Human QA) & Huấn luyện Đa Kiến Trúc Cho Bài Toán Phân Đoạn Ngữ Nghĩa Đường Phố Tự Hành**

[![Dataset v5 SOTA](https://img.shields.io/badge/v5_Trained_998_Val-65.97%25_mIoU_(19_cls)_|_69.64%25_(18_cls)-10B981?style=for-the-badge)](reports/studies/student-v5-sota-ensemble-full998/study_report.md)
[![Dataset v6 Ready](https://img.shields.io/badge/v6_Staged_for_RTX_3060-1%2C245_Images_|_94.78%25_GT_Agree-2563EB?style=for-the-badge)](docs/DATA_CARD_V6.md)
[![Zero Leakage](https://img.shields.io/badge/Val_Leakage_Audit-0.00%25_(SHA--256_Locked)-8B5CF6?style=for-the-badge)](data/splits/bdd10k_val_locked.json)
[![Data Included](https://img.shields.io/badge/CVAT_Datasets_Included-v2_+_v5_+_v6_In_Repo_%26_Release-F59E0B?style=for-the-badge)](data/student_masks)

</div>

<p align="center">
  <img src="docs/assets/01_executive_data_scorecard.png" alt="M33 Executive Data-Centric Scorecard" width="100%">
</p>

---

## 1. Tóm Tắt Điều Hành (Executive Summary — Nhìn Lướt Qua Trong 15 Giây)

> **Bối cảnh đề bài M33**: *Fine-tune Semantic Segmentation Model (19 lớp BDD100K) từ mask học viên tự tạo — được phép sử dụng AI hỗ trợ gán nhãn nhưng **bắt buộc kiểm định chất lượng (QC)**, tuyệt đối **không sao chép nhãn gốc `train` của BDD100K** và **không rò rỉ dữ liệu tập chấm điểm**.*

Thay vì chỉ chỉnh tham số mô hình trên bộ `100` ảnh cũ bị lệch lớp nghiêm trọng, dự án áp dụng triết lý **Data-Centric AI** theo chuẩn doanh nghiệp dữ liệu xe tự hành (kiểm toán gốc rễ → tái thiết kế phễu lọc đa nguồn → đồng thuận nhãn kép → duyệt mắt từng tấm hiếm → ghép phối cảnh mặt đường → kiểm toán hậu kỳ độc lập):

| Chỉ Số Quản Trị Dữ Liệu (Data Engineering KPIs) | Bản Cũ `v2` *(Mốc ban đầu)* | Bản `v5` *(Đã Train SOTA)* | Bản `v6` *(Mới Nhất · Chờ Train RTX 3060)* | Chuyển Biến (`v2 → v6`) |
| :--- | :---: | :---: | :---: | :---: |
| **Tổng quy mô bộ dữ liệu** | `100` ảnh | `1.020` ảnh | **`1.245` ảnh** | **`×12,5` lần** |
| **Cấu trúc Thực / Tăng cường Copy-Paste** | `100` thực / `0` CP | `900` thực / `+120` CP | **`1.095` thực / `+150` CP** | Đa nguồn `10k+100k` |
| **Độ phủ pixel có nhãn (`Labeled Coverage`)** | `81,43%` *(hở 18,6%)* | `88,66%` | **`89,01%`** *(viền mờ giữ `255`)* | **`+7,58 pp`** |
| **Số lớp đạt ngưỡng an toàn (`>= 50` ảnh/lớp)** | `8 / 19` lớp *(lệch nặng)* | `19 / 19` lớp (`>= 73`) | **`19 / 19` lớp (`>= 78`)** | **100% Đạt chuẩn** |
| **Lớp siêu hiếm `train` (tàu hỏa / tàu điện)** | **`0` ảnh** *(mù hoàn toàn)* | `73` ảnh (`14` thật + `59` CP) | **`78` ảnh (`23` thật duyệt mắt + `55` CP)** | **Từ `0 → 78` ảnh** |
| **Tỷ lệ mất cân bằng `Max : Min` (19 lớp)** | `∞` *(100 : 1 ở lớp có)* | `14,0 : 1` | **`16,0 : 1` *(18/19 lớp `>= 338`)*** | Cân bằng sâu 19 lớp |
| **Trung vị khớp pixel vs Nhãn gốc UC Berkeley** | `91,10%` | `94,75%` | **`94,78%`** *(trên 869 ảnh `10k/train`)* | **`+3,68 pp`** |
| **Tỷ lệ ảnh đạt độ khớp chuẩn `>= 90%`** | `57,0%` *(43% ảnh nhiễu)* | `82,0%` | **`82,0%`** *(10 ảnh lệch nhất do GT sai!)* | **`+25,0 pp`** |
| **Hiệu chuẩn Quy ước Mỹ (`US Pickup / Wall`)** | Không *(lệch EU)* | Cơ bản | **Super-Res `832×1472` + US-Ontology** | **`wall +8,8pp · truck +5,4pp`** |
| **Rò rỉ tập chấm điểm 998 Val (`SHA-256`)** | `0,00%` | `0,00%` | **`0,00%` (Khóa cứng ID + Video + Hash)** | **Tuyệt đối sạch** |
| **Kết quả kiểm chứng 998-Val (`mIoU 19 / 18 lớp`)** | `49,15%` / `51,88%` | **`65,97%` / `69,64%`** | **Đang chờ train HD trên RTX 3060 12GB** | **`+16,82 pp` (chạm trần SOTA)** |

> **Trạng thái hiện tại cho đồng đội tiếp nhận**:
> - **Giai đoạn 1 (Đã hoàn tất 100%)**: Dataset **`v5` (`1.020` ảnh)** đã huấn luyện trọn vẹn tổ hợp **3 kiến trúc (`545M` tham số)** trên RTX 2060 6GB, đưa điểm số từ **`49,15%` → `65,97%` mIoU 19 lớp (`69,64%` mIoU 18 lớp, `94,11%` Pixel Accuracy)** — ngang vùng trần SOTA công bố quốc tế (`65,0% – 66,8%`) dù dùng **0% nhãn gốc `train` của BDD100K**.
> - **Giai đoạn 2 (Dữ liệu đã hoàn thiện 100%, chờ GPU 12GB chạy)**: Dataset **`v6` (`1.245` ảnh)** đã được tinh chỉnh triệt để mọi hạt sạn còn lại của `v5`, kiểm định bằng mắt + kiểm toán hậu kỳ và **đóng gói sẵn toàn bộ trong repo này (`data/student_masks/`) lẫn bản nén 1-Click trên GitHub Releases (`v6.0.0`)** để đồng đội có **RTX 3060 12GB** chỉ cần chạy 1 lệnh đẩy tiếp lên **`~68%+` mIoU ở độ phân giải gốc HD**.

---

## 2. Kiến Trúc Pipeline Kỹ Thuật Dữ Liệu 5 Tầng (Enterprise Data Engine)

Toàn bộ dữ liệu được sản xuất theo quy trình khép kín **5 tầng kiểm soát chất lượng**, đảm bảo tuân thủ nghiêm ngặt quy tắc *"AI hỗ trợ gán nhãn + Kiểm duyệt đa tầng + 0% dùng nhãn gốc train"*:

```mermaid
flowchart LR
    A["Kho BDD100K Đa Nguồn\n10k/train (7.000)\n10k/test (2.000)\n100k/train Extra (62)"] --> B["Tầng 1: Hygiene & Dedupe\n- Loại ảnh xoay dọc lỗi\n- 1 Video = tối đa 1 ảnh\n- Loại nắp capo >22%\n- Khóa SHA-256 998 Val"]
    B --> C["Tầng 2: Dual-AI Super-Res\nMask2Former Swin-L (832x1472)\nCityscapes 19 x Mapillary 65\n+ HFlip-TTA + US-Ontology\n+ Vùng bất đồng -> 255 IGNORE"]
    C --> D["Tầng 3: Visual QA & Rejection\n- Duyệt mắt 100% ứng viên Train\n- Loại 65% cầu vượt/xe tải giả\n- Loại 5 frame lóa mưa/dầm cầu\n-> 1.095 video sạch (23 tàu thật)"]
    D --> E["Tầng 4: Road-Plane Copy-Paste\n- Cắt 100% từ real_train (0% leak)\n- Phối cảnh đường chân trời\n- Tách xe đỗ vs (rider+xe)\n- Chống đè + bóng đổ + alpha 2px\n-> +150 ảnh = 1.245 ảnh v6"]
    E --> F["Tầng 5: Post-Freeze Audit\n- Kiểm toán chéo UC Berkeley GT\n  (chỉ đọc sau khi đóng băng)\n- Khớp trung vị: 94.78%\n- Đóng gói CVAT 1.1 + Data Card"]
```

---

## 3. Phân Tích Gốc Rễ & Cách Khắc Phục 5 Lỗ Hổng Dữ Liệu (Forensic Root-Cause Log)

Đây là bảng chẩn đoán chi tiết **những gì chúng ta đã phát hiện và sửa chữa** từ bản cũ (`v2`) qua bản huấn luyện (`v5`) đến bản hoàn thiện nhất (`v6`):

| # | Lỗ hổng dữ liệu phát hiện | Bằng chứng định lượng trước khi sửa | Giải pháp kỹ thuật đã triển khai | Hiệu quả định lượng sau khi sửa |
| :-: | :--- | :--- | :--- | :--- |
| **1** | **Khủng hoảng mất cân bằng lớp đuôi dài (`Long-Tail Starvation`)** | Trong `100` ảnh cũ (`v2`): `train = 0`, `motorcycle = 1`, `rider = 2`, `bicycle = 4`, `bus = 11`, `truck = 21` ảnh → mô hình mù hoàn toàn lớp hiếm (`train 0%`, `wall 15,9%`). | Tuyển chọn phân tầng đa nguồn BDD100K (`10k/train + 10k/test + 100k/train`) kết hợp **Smart Copy-Paste `v6` (`+150` ảnh)** strictly từ tập `real_train`. | **19/19 lớp `>= 78` ảnh** (`motorcycle ×338`, `rider ×206`, `bicycle ×123`, `bus ×36`, `truck ×29`). IoU `motorcycle` vọt **`+33,4 pp`**, `bicycle +29,4 pp`, `bus +28,9 pp`. |
| **2** | **Độ phân giải gán nhãn thấp làm đứt gãy vật thể mảnh** | Lưới nội bộ `176×320` trên `v5` làm mòn `traffic light` (tỷ lệ diện tích dự đoán/GT chỉ đạt `0,74×`), cột `pole` và chấn song `fence`. | Nâng cấp động cơ gán nhãn `v6` lên **Super-Resolution `832×1472` (`208×368` grid) + HFlip-TTA**; tăng độ phủ pixel sạch lên `89,01%`. | Kiểm thử đối chứng A/B trực tiếp trên tập khó 40 ảnh: `traffic light +0,82 pp`, `pole +0,64 pp`, `fence +1,27 pp`, `car +1,14 pp`. |
| **3** | **Lệch chuẩn Quy ước Châu Âu vs Giao thông Mỹ (`EU-to-US Ontology Gap`)** | Chuyên gia `Cityscapes` (Đức) tô nhầm xe bán tải Mỹ (`pickup truck`) thành `car`, còn `Mapillary` bỏ `Trailer (ID 60)` về `255 VOID` → `truck` trên Val bị thiếu hụt `0,66×`. | Hiệu chuẩn **US-Ontology `v6`**: ánh xạ `Trailer (60)` & `Truck (61)` vào `truck (14)`, bắt xe bán tải Mỹ khi `Mapillary[truck] >= 0,38` & `Cityscapes[car] >= 0,35`, khôi phục `wall (3)`. | Thực nghiệm đối chứng A/B: **`wall` tăng `+8,76 pp` IoU**, **`truck` tăng `+5,44 pp` IoU** mà không làm sụt bất kỳ lớp nền nào khác. |
| **4** | **Nhiễu dương tính giả ở lớp siêu hiếm `train` & khung hình hỏng** | AI đơn lẻ thường tô nhầm xe tải thùng trắng, xe bus dài hoặc dầm thép cầu vượt thành `train`; mưa đêm lóa kính làm tràn viền `train` ra nền trời (`252K px`). | **Duyệt mắt 100%** toàn bộ bảng ảnh ứng viên `train` & bảng QA `v6`: gạch bỏ ~65% cảnh nhầm + loại bỏ 5 khung hình nhiễu (`569d86dc`, `6ebc6d1d`, `780bd0bb`, `e7dff657`, `c4e926af`); khóa cứng `prob[train]=0` ở ảnh không có tàu. | Giữ đúng **`23` video tàu điện/light-rail/subway thật sắc nét 100%** (tăng gấp `1,64×` so với `v5`) với **0% nhiễu tàu giả** trên toàn bộ `1.072` ảnh phố còn lại. |
| **5** | **Lỗi vật lý trong cắt-ghép dữ liệu thô (lơ lửng, cắt cụt người, đè vật thể)** | Ghép ngẫu nhiên dễ làm tàu điện bay trên nền trời, cắt `motorcycle` làm đứt nửa `rider` đang ngồi trên yên, hoặc vật thể ghép thứ hai đè kín vật thể ghép đầu. | Xây dựng **Road-Plane Perspective-Aware Copy-Paste `v6`**: phóng/thu theo đường chân trời (`horizon=0,32`), ép tiếp đất (`ground >= 42%`, `sky <= 20%`), tách riêng xe đỗ với cụm `(rider+xe)` nguyên khối, khóa `forbidden_mask` chống đè, làm mềm viền `2px` + bóng đổ. | `150/150` ảnh ghép đạt độ tự nhiên cao ở cả ban ngày & ban đêm; **0% rò rỉ sang `dev` hay `val`** (xem minh họa mục 4 bên dưới). |

---

## 4. Thống Kê Toàn Diện 19 Lớp & Bằng Chứng Kiểm Định Chất Lượng (Data Analytics)

### 4.1. Biểu Đồ Đối Chiếu Phân Bố 19 Lớp (`v2` → `v5` → `v6`)

<p align="center">
  <img src="docs/assets/02_before_vs_after_19class_balance.png" alt="19-Class Distribution Comparison v2 vs v5 vs v6" width="100%">
</p>

### 4.2. Bảng Thống Kê Chi Tiết 19 Lớp (Quy Mô Dữ Liệu · Tỷ Trọng Pixel · Tác Động Thực Tế Lên IoU)

| ID | Lớp BDD100K | `v2` Cũ (`100` ảnh) | `v5` Đã Train (`1.020` ảnh) | `v6` Mới (`1.245` ảnh) | Hệ số tăng (`v6 / v2`) | Tỷ trọng Pixel `v6` | IoU `v2` Cũ (`49,15%`) | IoU `v5` SOTA (`65,97%`) | Bước nhảy (`Δ IoU`) |
| :-: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `0` | `road` | 100 | 1.020 | **1.245** | `×12,5` | `25,48%` | `91,6%` | **`95,9%`** | **`+4,3 pp`** |
| `1` | `sidewalk` | 72 | 986 | **1.210** | `×16,8` | `3,02%` | `54,0%` | **`69,3%`** | **`+15,4 pp`** |
| `2` | `building` | 90 | 1.010 | **1.234** | `×13,7` | `22,69%` | `76,6%` | **`88,1%`** | **`+11,4 pp`** |
| `3` | `wall` *(hiếm/khó)* | 37 | 399 | **556** | `×15,0` | `0,58%` | `15,9%` | **`34,4%`** | **`+18,5 pp`** |
| `4` | `fence` *(mảnh/khó)* | 41 | 616 | **834** | `×20,3` | `1,36%` | `28,1%` | **`46,2%`** | **`+18,1 pp`** |
| `5` | `pole` *(mảnh)* | 97 | 1.015 | **1.237** | `×12,8` | `1,36%` | `39,0%` | **`57,6%`** | **`+18,6 pp`** |
| `6` | `traffic light` *(nhỏ)* | 43 | 668 | **843** | `×19,6` | `0,21%` | `36,7%` | **`61,7%`** | **`+25,0 pp`** |
| `7` | `traffic sign` *(nhỏ)* | 75 | 936 | **1.158** | `×15,4` | `0,46%` | `37,6%` | **`60,0%`** | **`+22,5 pp`** |
| `8` | `vegetation` | 83 | 982 | **1.213** | `×14,6` | `15,14%` | `80,3%` | **`87,4%`** | **`+7,1 pp`** |
| `9` | `terrain` | 25 | 418 | **545** | `×21,8` | `0,69%` | `42,8%` | **`52,0%`** | **`+9,1 pp`** |
| `10` | `sky` | 85 | 988 | **1.214** | `×14,3` | `14,88%` | `90,9%` | **`95,4%`** | **`+4,5 pp`** |
| `11` | `person` *(nhỏ)* | 29 | 779 | **919** | `×31,7` | `0,58%` | `58,4%` | **`77,6%`** | **`+19,3 pp`** |
| `12` | `rider` *(rất hiếm)* | **2** | 357 | **412** | **`×206,0`** | `0,14%` | `35,1%` | **`58,7%`** | **`+23,6 pp`** |
| `13` | `car` | 98 | 1.011 | **1.235** | `×12,6` | `10,36%` | `83,1%` | **`90,7%`** | **`+7,6 pp`** |
| `14` | `truck` *(lệch US/EU)* | 21 | 433 | **613** | `×29,2` | `1,39%` | `29,8%` | **`53,1%`** | **`+23,2 pp`** |
| `15` | `bus` *(hiếm)* | 11 | 367 | **392** | `×35,6` | `1,08%` | `57,6%` | **`86,6%`** | **`+28,9 pp`** |
| `16` | `train` *(siêu hiếm)* | **0** | 73 | **78** *(23 thật)* | **`0 → 78`** | `0,22%` | `0,0%` | `0,0%` *(chờ v6)* | **Trọng tâm `v6`** |
| `17` | `motorcycle` *(rất hiếm)* | **1** | 288 | **338** | **`×338,0`** | `0,18%` | `40,9%` | **`74,2%`** | **`+33,4 pp`** |
| `18` | `bicycle` *(rất hiếm)* | **4** | 447 | **493** | **`×123,3`** | `0,18%` | `35,2%` | **`64,6%`** | **`+29,4 pp`** |

> *Ghi chú thống kê*: Toàn bộ số đếm lớp được trích xuất tự động trực tiếp từ tệp CVAT `.zip` (`>= 40 pixels/ảnh`). Bộ `v6` có **đa dạng điều kiện ánh sáng thực tế**: **Ban ngày `78,1%` (`855` ảnh)** · **Chạng vạng / Râm mưa `15,7%` (`172` ảnh)** · **Ban đêm `6,2%` (`68` ảnh)**. Xem chi tiết biểu đồ chất lượng & ánh sáng tại [`reports/data_audit_v6/charts/`](reports/data_audit_v6/charts).

### 4.3. Minh Họa Trực Quan 4 Bước Smart Copy-Paste Phối Cảnh Mặt Đường (`v6`)

<p align="center">
  <img src="docs/assets/04_smart_copypaste_v6_showcase.jpg" alt="Smart Copy-Paste v6 4-Step Visual Showcase" width="100%">
</p>

*(Xem đầy đủ cả 15 thẻ minh họa Copy-Paste `v6` tại [`reports/data_audit_v6/showcase_cards/`](reports/data_audit_v6/showcase_cards)).*

### 4.4. Kiểm Toán Chéo Độc Lập Với Nhãn Gốc UC Berkeley (Phát Hiện Lỗi Crowdsourcing Của GT Gốc!)

Sau khi đóng băng bộ nhãn, chúng tôi đối chiếu độc lập với nhãn gốc BDD100K (`read-only`): trung vị khớp từng pixel đạt **`94,78%`** (`82,0%` ảnh khớp `>= 90%`). Đặc biệt, khi soi trực tiếp **10 ảnh có độ khớp thấp nhất**, **100% đều do người gán nhãn thuê ngoài của UC Berkeley tô sai** (tô cả mặt đường nhựa thành `car` hoặc `vegetation`), trong khi mask Dual-AI + QC của ta phân đoạn chuẩn xác từng làn xe và người đi bộ:

<p align="center">
  <img src="docs/assets/05_uc_berkeley_gt_audit_proof.jpg" alt="UC Berkeley GT Crowdsourcing Audit Proof" width="100%">
</p>

> **Bằng chứng thực nghiệm đối chứng (Control Experiment)**: Trên cùng một tập `274` ảnh sạch (`v3b`), mô hình huấn luyện từ **nhãn do quy trình của ta tạo ra đạt `52,52%` mIoU**, **vượt qua chính mô hình đối chứng huấn luyện từ nhãn gốc UC Berkeley (`52,13%` mIoU)** trên tập khóa 998 Val!

---

## 5. Kết Quả Thực Nghiệm Đã Đạt Được Trên Tập Khóa 998 Ảnh Val (`v2 → v5`)

<p align="center">
  <img src="docs/assets/03_per_class_iou_breakthrough_998val.png" alt="Per-Class IoU Breakthrough on Locked 998 Val" width="100%">
</p>

### 5.1. Bảng Xếp Hạng Các Thế Hệ Dữ Liệu & Kiến Trúc (Trên Đủ 998 Ảnh BDD100K 10K Val)

| Giai đoạn / Study ID | Bộ Dữ Liệu (`0%` nhãn gốc train) | Kiến Trúc & Tham Số | mIoU 19 Lớp (Đơn lượt) | mIoU 19 Lớp (+ MS-TTA) | mIoU 18 Lớp *(bỏ train)* | FW-IoU | Pixel Acc |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline gốc M33** | Chưa fine-tune BDD100K | `SegFormer-B0` (`3,7M`) | `45,14%` | — | `47,65%` | `81,22%` | `88,48%` |
| **Bản cũ `student-100-v2`** | `100` ảnh (`v2` · lệch lớp) | `SegFormer-B0` (`3,7M`) | `49,15%` *(798 val)* | `51,04%` | `51,88%` | — | — |
| **Đối chứng `v3b` (Control GT)** | `274` ảnh *(nhãn gốc UC Berkeley)* | `SegFormer-B0` (`3,7M`) | `52,13%` | — | — | — | — |
| **Tinh tuyển `v3b` (Nhãn ta)** | `274` ảnh thực cân bằng | `SegFormer-B0` (`3,7M`) | **`52,52%`** *(thắng GT!)* | `55,22%` | `58,28%` | `85,14%` | `91,49%` |
| **Copy-Paste `v4` (`B2`)** | `274` thực + `96` CP (`370` ảnh) | `SegFormer-B2` (`27,4M`) | `59,88%` | `60,95%` | `64,33%` | `87,57%` | `92,98%` |
| **Mở khóa `v5` · Họ CNN** | `900` thực + `120` CP (`1.020` ảnh) | `ConvNeXt-Base UPerNet` (`122M`) | `60,30%` | `61,21%` | `64,61%` | `88,15%` | `93,37%` |
| **Mở khóa `v5` · Họ MiT-ViT** | `900` thực + `120` CP (`1.020` ảnh) | `SegFormer-B5` (`85M`) | `62,51%` | `63,74%` | `67,29%` | `88,47%` | `93,57%` |
| **Mở khóa `v5` · Foundation ViT** | `900` thực + `120` CP (`1.020` ảnh) | `DINOv2-Large UPerNet` (`339M`) | `62,85%` | `64,22%` | `67,79%` | `88,72%` | `93,72%` |
| **SOTA `v5` · Tri-Arch Ensemble** | **`900` thực + `120` CP (`1.020` ảnh)** | **`SegF-B5 + DINOv2-L + ConvNeXt-B` (`545M`)** | **`65,07%`** *(+19,93 pp)* | **`65,97%`** *(+20,83 pp)* | **`69,64%`** *(~70%!)* | **`89,34%`** | **`94,11%`** |

### 5.2. Kiểm Định Sức Chống Chịu Ngoài Đời Thực (Adverse Conditions Stress-Test trên 998 Val Nguyên Bản)

| Điều kiện môi trường thực tế (`val10k_tags.csv`) | Số ảnh Val | Baseline gốc (`B0`) | `v5` Tri-Arch Ensemble (`545M`) | Mức tăng thực tế |
| :--- | :---: | :---: | :---: | :---: |
| **Ban ngày (`day`)** | `923` | `46,0%` | **`66,10%`** | **`+20,10 pp`** |
| **Ban đêm (`night`)** | `33` | `30,6%` | **`53,19%`** | **`+22,59 pp`** |
| **Đường ướt / Mưa / Tuyết (`wet`)** | `103` | `39,1%` | **`61,06%`** | **`+21,96 pp`** |
| **Trời mưa (`rainy`)** | `57` | `36,0%` | **`56,98%`** | **`+20,98 pp`** |
| **Đường tuyết (`snowy`)** | `28` | `43,8%` | **`61,75%`** | **`+17,95 pp`** |

---

## 6. Hướng Tiếp Theo Cho Đồng Đội: Dataset `v6` (`1.245` Ảnh) Đã Sẵn Sàng Huấn Luyện Native-HD!

Phần huấn luyện trên máy RTX 2060 6GB VRAM đã chạm giới hạn phần cứng ở độ phân giải nén (`448×768` / `512×896` với `batch_size=1`). Để phá vỡ trần `65,97%` hướng tới **`68%+` mIoU**, toàn bộ **Dataset `v6` (`1.245` ảnh)** cùng bộ cấu hình **`bfloat16` Native-HD cho RTX 3060 (12 GB VRAM)** đã được chuẩn bị xong 100% và chờ đồng đội bấm chạy:

### Tại sao Dataset `v6` + RTX 3060 12GB sẽ tạo bước nhảy tiếp theo?
1. **Giữ trọn độ phân giải HD gốc (`704×1280` / `700×1260` / `640×1152`)** thay vì nén nhỏ `448×768` → cứu hàng loạt pixel nhỏ ở `traffic light`, `traffic sign`, `pole`, `rider`, `bicycle`.
2. **Mở khóa dữ liệu `v6` sạch & chuẩn Mỹ nhất**: `23` video tàu thật duyệt mắt + `55` ảnh ghép tàu chạm đất chuẩn phối cảnh, `truck` chuẩn xe bán tải Mỹ (`+5,44 pp`), `wall` sắc nét (`+8,76 pp`), tổng `1.245` ảnh (`1.135 train / 110 dev`).
3. **Nâng cấp xương sống lên tổ hợp `658M` tham số (`bfloat16` Ampere)**:
   - `SegFormer-B5 Native-HD (85M)` @ `704×1280` → [`configs/rtx3060_12gb_segformer_b5_704x1280.json`](configs/rtx3060_12gb_segformer_b5_704x1280.json)
   - `DINOv2-Large UPerNet Native-HD (339M)` @ `700×1260` *(mở khóa 12 tầng cuối ViT)* → [`configs/rtx3060_12gb_dinov2_large_700x1260.json`](configs/rtx3060_12gb_dinov2_large_700x1260.json)
   - `ConvNeXt-Large UPerNet HD (234M)` @ `640×1152` *(nâng cấp từ Base 122M → Large 234M!)* → [`configs/rtx3060_12gb_convnext_large_640x1152.json`](configs/rtx3060_12gb_convnext_large_640x1152.json)
   - Tự động tối ưu trọng số trên `dev` và hợp nhất thành **`658M` Native-HD Tri-Architecture Ensemble** bằng [`scripts/build_ensemble_v6.py`](scripts/build_ensemble_v6.py).

### Cách Đồng Đội Tiếp Nhận & Chạy Ngay (2 Lựa Chọn Nhanh Gọn)

- **Cách 1 (Khuyên dùng — 1-Click Không Cần Tải Kho 7K Train/Test)**:
  1. Vào mục **[Releases → `v6.0.0`](https://github.com/IsMeNotee/m33-bdd100k-data-centric-segmentation/releases/tag/v6.0.0)** của repo này và tải gói nén trọn bộ **`M33_RTX3060_12GB_KIT.zip` (`159,8 MB`)** *(đã đóng gói sẵn toàn bộ `1.245` ảnh gốc + ảnh ghép `v6`, nhãn CVAT, mã nguồn và cấu hình HD)*.
  2. Giải nén, đặt thư mục chấm điểm `bdd100k` *(chỉ cần `images/10k/val` và `labels/sem_seg/masks/val`)* vào `data/bdd100k/`.
  3. Nhấp đúp **`CHAY_FULL_RTX3060_12GB.bat`** để tự tạo `.venv`, train đủ 3 kiến trúc `658M`, chấm 998 Val và mở giao diện!
- **Cách 2 (Clone trực tiếp repo GitHub này)**:
  1. `git clone` repo này, đặt toàn bộ `bdd100k` (`10k/train`, `10k/test`, `10k/val`) vào `data/bdd100k/` *(toàn bộ nhãn `v6` tại `data/student_masks/student_curated_v6_1250_cvat.zip` và `167` ảnh ghép/bổ sung `100k` tại `data/student_masks/v6_extra_images/` đã nằm sẵn trong repo!)*.
  2. Nhấp đúp **`CHAY_FULL_RTX3060_12GB.bat`** — hoặc xem chi tiết từng lệnh trong **[`docs/HANDOVER_RTX3060_GUIDE.md`](docs/HANDOVER_RTX3060_GUIDE.md)**.

---

## 7. Cấu Trúc Kho Dữ Liệu, Tài Liệu & Giao Diện Demo

```text
├── README.md                              # Trang tổng quan Data-Centric AI (bạn đang đọc)
├── FINAL_DEFENSE_REPORT.md                # Cẩm nang bảo vệ đồ án & kịch bản trả lời câu hỏi xoáy
├── CHAY_GIAO_DIEN_M33.bat                 # Mở nhanh giao diện M33 SegVision Dashboard 5 trang
├── CHAY_FULL_RTX3060_12GB.bat             # Pipeline 1-Click train 658M Native-HD Ensemble trên Dataset v6
├── data/
│   ├── student_masks/
│   │   ├── student_100_cvat.zip                   # [Đã upload] Bộ cũ v2 (100 ảnh · đối chiếu)
│   │   ├── student_curated_900_plus_cp120_cvat.zip # [Đã upload] Bộ v5 đã train SOTA 65,97% (1.020 ảnh)
│   │   ├── student_curated_v6_1250_cvat.zip       # [Đã upload] Bộ v6 hoàn hảo nhất (1.245 ảnh · chờ train)
│   │   └── v6_extra_images/                       # [Đã upload] 150 ảnh ghép Copy-Paste v6 + 17 cảnh tàu 100K
│   ├── splits/bdd10k_val_locked.json      # Tập khóa 998 ảnh Val (SHA-256 cố định, 0% rò rỉ)
│   └── metadata/val10k_tags.csv           # Thẻ thời tiết / thời gian ngày-đêm cho 998 ảnh Val
├── docs/
│   ├── DATA_CARD_V6.md                    # Thẻ Dữ Liệu chuẩn doanh nghiệp (Lineage, Ontology, Audit Log)
│   ├── HANDOVER_RTX3060_GUIDE.md          # Sổ tay kỹ thuật bàn giao train tiếp cho đồng đội (RTX 3060 12GB)
│   └── assets/                            # 5 biểu đồ & bằng chứng kiểm toán trực quan
├── reports/
│   ├── data_audit_v6/                     # Báo cáo, JSON kiểm định, 3 biểu đồ & 15 thẻ Copy-Paste v6
│   ├── data_audit_v5/                     # Báo cáo & biểu đồ bộ dữ liệu v5
│   ├── mask_audit_v3/previews/            # 10 ảnh bằng chứng lỗi crowdsourcing của nhãn gốc UC Berkeley
│   └── studies/                           # Kết quả JSON/CSV/Report đầy đủ của toàn bộ các lần huấn luyện
├── configs/                               # Cấu hình chuẩn bf16 Native-HD cho RTX 3060 12GB & RTX 2060 6GB
├── m33/                                   # Engine lõi (Multi-Arch SegFormer/UPerNet/DINOv2/Ensemble + UI 5 trang)
└── scripts/                               # run_study.py, build_ensemble_v6.py, launch_demo.py
```

### Khởi Động Giao Diện Trực Quan `M33 SegVision Dashboard`
Giao diện desktop 5 trang ([`m33/demo_app.py`](m33/demo_app.py)) tích hợp sẵn: **Phân đoạn ảnh 998 Val (so sánh thanh trượt / Diff / Error / Spotlight 19 lớp / lọc Mưa-Đêm-Tuyết)** · **Video & Webcam thời gian thực** · **Báo cáo & Biểu đồ IoU** · **Tab Kiểm Định Dữ Liệu (`v6` + 15 mẫu Copy-Paste + 10 bằng chứng lỗi GT UC Berkeley)** · **Cấu hình TTA & Chuyển đổi Checkpoint**.
```powershell
# Khởi chạy nhanh sau khi có checkpoint
.\CHAY_GIAO_DIEN_M33.bat
```
