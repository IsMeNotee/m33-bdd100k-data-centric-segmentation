# Kiến Trúc Hệ Thống · M33 BDD100K Semantic Segmentation

Tài liệu mô tả kiến trúc tổng thể, luồng dữ liệu, pipeline huấn luyện/đánh giá đối chứng 3 chiều, hợp đồng dữ liệu (data contracts) và thiết kế giao diện **M33 SegVision** của dự án `D:\VisualCode\m33-bdd100k-segmentation`.

---

## 1. Tổng Quan Kiến Trúc 5 Tầng

```mermaid
flowchart TD
    subgraph L1["1. Dữ liệu & Metadata (data/)"]
        D_BDD["BDD100K 10K Images & Official Masks<br/>7.000 train · 1.000 val · 2.000 test"]
        D_TAG["val10k_tags.csv<br/>998 nhãn Ngày/Đêm · Khô/Ướt · Thời tiết"]
        D_SPL["bdd10k_val_locked.json<br/>200 dev + 798 eval khóa · SHA-256"]
        D_STU["student_masks/<br/>CVAT ZIP / Folder / PNG 100 mask học viên"]
    end

    subgraph L2["2. Lõi Xử Lý (m33/)"]
        M_CFG["config.py · labels.py · bootstrap.py"]
        M_DAT["dataset.py · tags.py · importer.py"]
        M_MOD["model.py · metrics.py"]
        M_TRN["trainer.py (v1 & v2)"]
        M_REP["reporting.py · visualize.py"]
        M_INF["inference.py · video.py · study_adapter.py"]
    end

    subgraph L3["3. Cổng CLI (scripts/)"]
        S1["run_baseline.py"]
        S2["audit_masks.py"]
        S3["run_study.py"]
        S4["launch_demo.py / run-demo.cmd"]
    end

    subgraph L4["4. Đầu Ra Lưu Trữ (checkpoints/ & reports/)"]
        O_CKP["checkpoints/studies/<study>/<br/>pilot_student/best & control_official/best"]
        O_REP["reports/studies/<study>/<br/>JSON · CSV 19 lớp · PNG · study_report.md"]
        O_AUD["reports/mask_audit_*/<br/>mask_quality.json & ảnh QC 3 cột"]
    end

    subgraph L5["5. Ứng Dụng Desktop (m33/demo_app.py)"]
        UI["M33 SegVision Dashboard (CustomTkinter)<br/>Inspect · Video/Webcam · Analytics · Settings"]
    end

    D_BDD --> M_DAT
    D_TAG --> M_DAT
    D_SPL --> M_DAT
    D_STU --> M_DAT

    M_CFG --> M_DAT
    M_DAT --> M_TRN
    M_MOD --> M_TRN
    M_TRN --> M_REP

    S1 --> M_TRN
    S2 --> M_DAT
    S3 --> M_TRN
    S3 --> M_REP

    M_TRN --> O_CKP
    M_REP --> O_REP
    S2 --> O_AUD

    O_CKP --> M_INF
    O_REP --> M_INF
    D_SPL --> M_INF
    S4 --> UI
    M_INF --> UI
```

---

## 2. Pipeline Thí Nghiệm Đối Chứng 3 Chiều (`scripts/run_study.py`)

Mục tiêu cốt lõi của đề tài **M33** là chứng minh một cách định lượng, không rò rỉ dữ liệu (`train ∩ eval = 0`):
1. **Baseline**: `SegFormer-B0` pretrained Cityscapes (`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`, revision cố định `21b3847fae21ddee674abd31129307b6a1235bd9`) — **chưa từng train trên BDD100K**.
2. **Pilot (`pilot_student`)**: Khởi tạo từ đúng Baseline, fine-tune bằng **mask do học viên tự vẽ** (hoàn toàn mù mask chính thức).
3. **Control (`control_official`)**: Khởi tạo từ đúng Baseline, fine-tune bằng **mask chính thức BDD100K của đúng cùng tập ảnh train** với cùng seed, hyperparameter và lịch huấn luyện → đo chính xác ảnh hưởng của chất lượng nhãn học viên (`Δ = Pilot − Control`).

```mermaid
flowchart LR
    IN["Mask học viên<br/>(CVAT ZIP / PNG)"] --> IMP["importer.py<br/>Chuyển trainId 0..18, 255"]
    IMP --> AUD["Blind Audit vs Official GT<br/>mIoU mask · độ phủ · top nhầm lẫn"]
    IMP --> GATE["Zero-Leakage Gate<br/>verify_zero_leakage()"]
    LOCK["bdd10k_val_locked.json<br/>200 dev + 798 eval khóa"] --> GATE

    GATE -->|"Khớp ID + SHA-256 = 0 trùng"| TRAIN_P["Train Pilot<br/>(100 mask học viên)"]
    GATE -->|"Cùng 100 ảnh gốc"| TRAIN_C["Train Control<br/>(100 mask chính thức)"]

    BASE["Baseline Cache / Eval<br/>baseline_{H}x{W}.json"] --> EVAL["Đánh giá trên 798 Eval khóa<br/>19 lớp + Ngày/Đêm + Khô/Ướt + Thời tiết"]
    TRAIN_P -->|"Best dev mIoU"| EVAL
    TRAIN_P -->|"Tùy chọn --eval-tta"| TTA["Upward MS-TTA<br/>1.0x & 1.25x + Flip"]
    TTA --> EVAL
    TRAIN_C -->|"Best dev mIoU"| EVAL

    EVAL --> EXP["reporting.py<br/>study_report.md · per_class_3way.csv<br/>training_curves.png · examples/*.png"]
```

---

## 3. Kiến Trúc Pipeline Huấn Luyện (`m33/trainer.py`)

### 3.1. Mô hình nền & chiến lược tối ưu
- **Backbone + Head**: `SegformerForSemanticSegmentation` (`nvidia/segformer-b0-finetuned-cityscapes-1024-1024`), ~3,7M tham số, đầu ra 19 lớp ở stride 4 rồi nội suy bilinear lên độ phân giải mục tiêu.
- **Differential Learning Rate (`_build_optimizer`)**:
  - Encoder (MiT-B0): `lr` cơ sở (`4e-5` ở v1, `5e-5` ở v2) — giữ vững đặc trưng hình học Cityscapes.
  - Decode Head (MLP): `lr × decode_head_lr_mult` (`3.0×` ở v1, `3.5×` ở v2) — thích nghi nhanh với miền ảnh BDD100K.
  - Nhóm không weight decay cho bias / LayerNorm (`weight_decay = 0.0` vs `0.01`).
- **Lịch LR & Ổn định**: Linear Warmup (`10%` bước đầu) → Cosine Annealing, Gradient Clipping (`max_grad_norm = 1.0`), AMP `fp16` với kiểm tra `scaler.get_scale() >= prev_scale` trước khi gọi `scheduler.step()`, và **Model EMA** (`ModelEMA`) chấm song song Raw vs EMA trên 200 ảnh `dev` để chọn checkpoint tốt nhất.

### 3.2. So sánh cấu hình v1 vs v2

| Thành phần | v1 ([configs/study_10k.json](../configs/study_10k.json)) | v2 ([configs/study_10k_v2.json](../configs/study_10k_v2.json)) |
|---|---|---|
| Độ phân giải đầu vào (`H × W`) | `384 × 672` | `448 × 768` |
| Epochs / Patience | `20` / `6` | `26` / `7` |
| Batch × Grad Accum (Effective = 8) | `4 × 2` | `2 × 4` (tối ưu VRAM 4 GB) |
| Learning rate / Head mult | `4e-5` / `3.0×` | `5e-5` / `3.5×` |
| Loss | `CE + 0.25 × SoftDice` | `Class-Weighted CE (p=0.22, [0.65, 2.20], LS=0.03) + 0.30 × SoftDice` |
| Repeat Factor Sampling (RFS) | Tắt | Bật (`threshold=0.18`, `max=2.5`) cho lớp hiếm |
| Rare-Class Copy-Paste | Tắt | Bật (`p=0.45`, có feather blend biên) cho `traffic light, traffic sign, person, rider, motorcycle, bicycle, bus, truck, pole, fence` |
| Domain Augmentation | Scale `[0.85, 1.15]`, Night `0.15`, Rain `0.10` | Scale `[0.75, 1.30]`, Night `0.20`, Rain `0.15`, **Snow/Haze `0.12`** |
| EMA Decay | `0.97` | `0.975` |
| Inference TTA (`--eval-tta`) | Không | **Upward MS-TTA**: trung bình xác suất 4 lượt (`448×768` + `544×960` × gốc/lật ngang) |

---

## 4. Kiến Trúc Suy Luận & Ứng Dụng Demo (`M33 SegVision`)

```mermaid
flowchart LR
    APP["m33/demo_app.py<br/>M33SegVisionDashboard"] --> ADP["m33/study_adapter.py<br/>Đọc checkpoints/studies/* & reports/studies/*"]
    APP --> INF["m33/inference.py<br/>Predictor (Dual Model Cache: Base + Pilot)<br/>Overlays · Diff · Error · Spotlight · Hood Filter"]
    APP --> VID["m33/video.py<br/>VideoReader (OpenCV) · Live Composition · MP4 Export"]
    INF --> MOD["m33/model.py<br/>_forward_logits() · upward_tta_size()"]
    ADP --> TAG["m33/dataset.py & m33/tags.py<br/>798 Eval Rows + Verified Day/Night/Weather Tags"]
```

- **Tách luồng UI/GPU**: `M33SegVisionDashboard` dùng `ThreadPoolExecutor` cho suy luận ảnh và luồng nền riêng cho phát/xuất video để giao diện Tkinter không bị đứng.
- **4 Trang chính (`app.switch_page`)**:
  1. `inspect`: So sánh ảnh (Lưới 2×2, Kéo So Sánh Split Curtain, Bản Đồ Diff, Vùng Lỗi Error Heatmap, Spotlight từng lớp, Thanh cắt nắp capo, 6 thẻ KPI, bộ lọc điều kiện).
  2. `video`: Phát video MP4/AVI hoặc Webcam trực tiếp ở 3 chế độ (`pilot`, `split`, `side_by_side`) và xuất MP4 kèm FPS/HUD.
  3. `analytics`: Đọc lịch sử `history.json` (biểu đồ Loss & Dev mIoU Matplotlib) và `per_class_3way.csv` (biểu đồ thanh + bảng 19 lớp sắp xếp được).
  4. `settings`: Chọn thiết bị (`auto/cuda/cpu`), độ phân giải suy luận (`6 preset`), chế độ TTA (`none/flip/ms`), giao diện Sáng/Tối.
- **Quy ước hiển thị KPI trên trang `inspect`** (`demo_app.py` dòng 2034–2067):
  - Khi mở ảnh thuộc tập Eval (có Ground Truth): **Số lớn** trên thẻ `Pilot mIoU` / `Baseline mIoU` là **mIoU riêng của bức ảnh đang xem**; **dòng nhỏ bên dưới (`Eval: 49.1%`)** là **mIoU toàn tập 798 ảnh Eval**.
  - Khi mở ảnh ngoài (không có GT): Thẻ hiển thị điểm Eval tổng của Run đó.

---

## 5. Hợp Đồng Dữ Liệu & Schema (Data Contracts)

> **Quan trọng**: Mọi chỉnh sửa trong phiên sau phải giữ nguyên các hợp đồng dưới đây để không làm hỏng khả năng đọc checkpoint, báo cáo hoặc tập Eval khóa.

### 5.1. Hệ 19 lớp (`m33/labels.py`)
- Train ID hợp lệ: `0..18` theo đúng thứ tự chuẩn Cityscapes/BDD100K (`road=0`, `sidewalk=1`, `building=2`, `wall=3`, `fence=4`, `pole=5`, `traffic light=6`, `traffic sign=7`, `vegetation=8`, `terrain=9`, `sky=10`, `person=11`, `rider=12`, `car=13`, `truck=14`, `bus=15`, `train=16`, `motorcycle=17`, `bicycle=18`).
- Pixel bỏ qua (unlabeled / ignore): **`255`** (`IGNORE = 255`). Mọi phép tính loss và confusion matrix đều lọc bỏ pixel có GT = `255`.

### 5.2. Quy tắc chuẩn hóa ID ảnh (`m33/dataset.py: normalize_image_id`)
- Ảnh BDD100K 10K có tên `<id>.jpg` (vd: `7d06fefd-f7be05a6.jpg`), trong khi mask chính thức trong `data/bdd100k/labels/sem_seg/masks/{train,val}/` có hậu tố `_train_id.png` (vd: `7d06fefd-f7be05a6_train_id.png`).
- Hàm `normalize_image_id(stem)` luôn cắt các hậu tố `_train_id`, `_labelTrainIds`, `_mask` để đảm bảo khớp ID 1-1 giữa ảnh, mask chính thức, mask CVAT học viên và CSV tag.

### 5.3. Tập Val Khóa (`data/splits/bdd10k_val_locked.json`)
- Tạo từ 1.000 ảnh BDD100K 10K Val, loại **2 ID bị xoay/lệch chuẩn** (`80a9e37d-e4548ac1`, `9342e334-33d167eb`) → còn **998 ảnh hợp lệ**:
  - `dev_rows`: **200 ảnh** (chọn epoch tốt nhất trong lúc train, seed `33`, phân tầng theo `timeofday`).
  - `eval_rows`: **798 ảnh khóa** (19/19 lớp, **SHA-256 fingerprint**: `b6715d8f11b9a1d80ca70a18b4f535ae9c49ef91979eebca30c30d22872ecb3a`).
- **Bất biến**: Không bao giờ sửa `seed=33` hoặc `bdd10k_val_locked.json` nếu muốn so sánh công bằng với `student-100` và `student-100-v2`.

### 5.4. Metadata Điều Kiện (`data/metadata/val10k_tags.csv`)
- Đã kiểm tra trực quan 100% toàn bộ 998 ảnh (712 video gốc):
  - Cột bắt buộc: `id,timeofday,surface,weather`
  - Giá trị:
    - `timeofday`: `day` (923), `other` (42 — hoàng hôn/bình minh), `night` (33)
    - `surface`: `dry` (895), `wet` (103)
    - `weather`: `clear` (580), `overcast` (271), `snowy` (90), `rainy` (57)

### 5.5. Định dạng Mask Học Viên (`m33/importer.py`)
`import_student_masks()` tự động hỗ trợ 3 định dạng đầu vào:
1. **CVAT Segmentation Mask 1.1 `.zip`** (chứa `SegmentationClass/*.png` + `labelmap.txt`).
2. **Thư mục CVAT đã giải nén** (chứa `SegmentationClass/`).
3. **Thư mục PNG trực tiếp** (ảnh 1 kênh chứa trainId `0..18`/`255`, hoặc ảnh RGB theo bảng màu chuẩn Cityscapes).

### 5.6. Cấu trúc Checkpoint & Adapter (`m33/study_adapter.py`)
Mỗi đợt thí nghiệm `<study>` được lưu theo cấu trúc:
```text
checkpoints/studies/<study>/
├── pilot_student/
│   ├── best/                # config.json + model.safetensors (định dạng HuggingFace)
│   ├── training.json        # metadata model, training config, best_epoch, best_dev_miou, splits
│   └── history.json         # danh sách [{epoch, train_loss, dev_miou, lr, elapsed_sec}, ...]
└── control_official/
    ├── best/
    ├── training.json
    └── history.json
```
- `study_adapter.py` ánh xạ mỗi nhánh thành mã `run_id` cho UI:
  - `<study>__pilot` → `checkpoints/studies/<study>/pilot_student/best`
  - `<study>__control` → `checkpoints/studies/<study>/control_official/best`

### 5.7. Cấu trúc Báo Cáo (`reports/studies/<study>/`)
- `baseline.json`, `pilot_student.json`, `control_official.json`, *(tùy chọn)* `pilot_student_tta.json`: chứa `conditions.{all, timeofday, surface, weather}` với đầy đủ `miou`, `image_count`, `classes_in_mean`, `classes.<name>.{iou, gt_pixels, pred_pixels, intersection, union}`.
- `per_class_3way.csv`: bảng 19 lớp gồm `class, class_vi, gt_pixels_val, baseline_iou, student_pilot_iou, official_control_iou, delta_student_vs_base_pp, delta_official_vs_base_pp, gap_student_minus_official_pp` (+ cột TTA nếu có).
- `training_curves.png`, `per_class_comparison.png`, `study_report.md`, `examples/*.png` (ghép 5 cột).
- Cache Baseline dùng chung nằm tại `reports/baseline_10k/baseline_{H}x{W}.json` (khớp đúng độ phân giải và `eval_fingerprint` mới tái sử dụng).
