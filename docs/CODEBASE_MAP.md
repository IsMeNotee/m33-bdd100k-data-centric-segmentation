# Bản Đồ Mã Nguồn & Cẩm Nang Chỉnh Sửa Nhanh · Codebase Map

Tài liệu liệt kê chi tiết toàn bộ cấu trúc thư mục, từng module trong `m33/` và `scripts/`, biểu đồ phụ thuộc giữa các file, cùng **bảng tra cứu "Muốn sửa X → mở thẳng file Y"** để bất kỳ phiên làm việc nào sau này cũng có thể chỉnh sửa trực tiếp ngay lập tức.

---

## 1. Cây Thư Mục Toàn Dự Án

```text
D:\VisualCode\m33-bdd100k-segmentation\
├── AGENTS.md                        # Hướng dẫn bàn giao nhanh cho AI Agent / phiên mới
├── README.md                        # Giới thiệu dự án & lệnh chạy nhanh
├── requirements.txt                 # Danh sách thư viện Python (đã đồng bộ thực tế)
├── run-demo.cmd                     # 1-click mở giao diện M33 SegVision
├── setup-env.cmd                    # Tạo .venv độc lập nếu không dùng .venv chia sẻ
├── .gitignore
├── .vscode/
│   ├── settings.json                # Trỏ interpreter mặc định tới .venv chuẩn
│   └── tasks.json                   # 5 VS Code Task (Baseline, QC, Study v1, Study v2, Demo)
├── configs/
│   ├── study_10k.json               # Cấu hình v1 (384×672, 20 ep, CE+Dice)
│   └── study_10k_v2.json            # Cấu hình v2 (448×768, 26 ep, RFS + Copy-Paste + Domain Aug)
├── docs/
│   ├── ARCHITECTURE.md              # Kiến trúc hệ thống, pipeline & data contracts
│   ├── CODEBASE_MAP.md              # (File này) Bản đồ module & cẩm nang sửa code
│   └── DEPENDENCIES_AND_ENV.md      # Phiên bản thư viện, GPU/VRAM, cache offline & xử lý lỗi
├── m33/                             # Gói mã nguồn chính (16 file Python)
│   ├── __init__.py
│   ├── bootstrap.py                 # Tự chuyển sang .venv đúng nếu gọi nhầm Python
│   ├── config.py                    # Đường dẫn gốc, JSON I/O, load_config()
│   ├── labels.py                    # 19 lớp Cityscapes/BDD100K, tên tiếng Việt, bảng màu RGB
│   ├── metrics.py                   # Ma trận nhầm lẫn 19×19, IoU từng lớp, mIoU
│   ├── tags.py                      # Nạp val10k_tags.csv & chấm theo Ngày/Đêm/Mưa/Khô
│   ├── dataset.py                   # Index BDD100K 10K, khóa Val split, verify_zero_leakage()
│   ├── importer.py                  # Nhập mask CVAT ZIP/Folder/PNG & kiểm toán mù vs GT
│   ├── model.py                     # Nạp/lưu SegFormer-B0, predict_mask(), Upward MS-TTA
│   ├── trainer.py                   # Vòng huấn luyện v1 & v2 (RFS, Copy-Paste, Dice, EMA, AMP)
│   ├── reporting.py                 # Xuất Markdown, CSV 19 lớp, biểu đồ PNG, ảnh 5 cột
│   ├── study_adapter.py             # Cầu nối checkpoints/studies/ -> giao diện M33 SegVision
│   ├── inference.py                 # Engine suy luận 2 model, Diff/Error/Spotlight/Hood filter
│   ├── video.py                     # Đọc Video/Webcam OpenCV, ghép khung hình, xuất MP4
│   ├── visualize.py                 # Helper ghép ảnh panel xuất PNG từ Demo UI
│   └── demo_app.py                  # Giao diện M33 SegVision Dashboard (CustomTkinter, 3.266 dòng)
├── scripts/                         # 4 CLI entrypoint
│   ├── run_baseline.py              # Bước 1: Khóa Val split & chấm Baseline
│   ├── audit_masks.py               # Bước 2: Kiểm toán QC nhanh mask học viên (~5 giây)
│   ├── run_study.py                 # Bước 3: Chạy trọn luồng đối chứng 3 chiều (Pilot + Control)
│   └── launch_demo.py               # Bước 4: Khởi động M33 SegVision GUI
├── data/
│   ├── bdd100k/                     # Ảnh 10K (train=7000, val=1000, test=2000) & masks (train/val)
│   ├── metadata/val10k_tags.csv     # 998 nhãn điều kiện đã kiểm duyệt trực quan
│   ├── splits/bdd100k_val_locked.json # Tập Val khóa (200 dev + 798 eval, SHA-256 cố định)
│   └── student_masks/               # student_100_cvat.zip, student_100_polygons.json (+ batch01)
├── checkpoints/
│   ├── .cache/                      # Cache offline HuggingFace SegFormer-B0 Cityscapes
│   └── studies/                     # student-100/ và student-100-v2/ (pilot_student & control_official)
└── reports/
    ├── REPORT.md                    # Báo cáo tổng hợp điều hành (v1, hạn chế, v2, hướng v3)
    ├── baseline_10k/                # baseline.json (384×672), baseline_448x768.json, biểu đồ
    ├── mask_audit_100/              # mask_quality.json (55.46% mIoU), previews/, imported_masks/
    └── studies/                     # student-100/ và student-100-v2/ (báo cáo, CSV, biểu đồ, ảnh)
```

---

## 2. Biểu Đồ Phụ Thuộc Giữa Các Module (`m33/`)

```mermaid
flowchart BT
    CFG["config.py"] --> DAT["dataset.py"]
    CFG --> MOD["model.py"]
    CFG --> ADP["study_adapter.py"]

    LBL["labels.py"] --> MET["metrics.py"]
    LBL --> IMP["importer.py"]
    LBL --> TRN["trainer.py"]
    LBL --> REP["reporting.py"]
    LBL --> INF["inference.py"]
    LBL --> APP["demo_app.py"]

    MET --> TAG["tags.py"]
    MET --> IMP
    MET --> TRN
    MET --> INF

    DAT --> IMP
    DAT --> TRN
    DAT --> ADP
    DAT --> INF

    TAG --> TRN
    TAG --> REP
    TAG --> ADP

    MOD --> TRN
    MOD --> INF

    ADP --> VID["video.py"]
    ADP --> APP
    INF --> VID
    INF --> APP
    VID --> APP
    VIS["visualize.py"] --> APP
```

---

## 3. Chi Tiết Từng Module & Hàm Chính

### 3.1. Nhóm Nền Tảng & Dữ Liệu
| File | Dòng | Vai trò | Hàm / Lớp quan trọng |
|---|---:|---|---|
| [m33/bootstrap.py](../m33/bootstrap.py) | 24 | Tự chuyển sang `.venv` có đủ thư viện nếu chạy nhầm môi trường Python | `ensure_project_venv(script_file, required=...)` |
| [m33/config.py](../m33/config.py) | 48 | Quản lý `PROJECT_ROOT`, `CACHE_DIR`, đọc/ghi JSON & cấu hình mặc định | `resolve_path()`, `read_json()`, `write_json()`, `load_config()`, `safe_run_dir()` |
| [m33/labels.py](../m33/labels.py) | 72 | Định nghĩa taxonomy 19 lớp & bảng màu RGB chuẩn Cityscapes/BDD100K | `IGNORE=255`, `CLASSES`, `CLASSES_VI`, `COLORS`, `CLASS_TO_ID`, `COLOR_TO_ID` |
| [m33/metrics.py](../m33/metrics.py) | 55 | Tích lũy ma trận nhầm lẫn `19×19` (`self.confusion`) & tính IoU/mIoU | `SegmentationMetrics.update()`, `.summary()` |
| [m33/tags.py](../m33/tags.py) | 91 | Nạp `val10k_tags.csv` & theo dõi mIoU phân tầng theo ánh sáng/mặt đường/thời tiết | `load_condition_tags()`, `ConditionMetricTracker.update()`, `.summary()` |
| [m33/dataset.py](../m33/dataset.py) | 211 | Index ảnh/mask BDD100K 10K, khóa Val split, chống rò rỉ ID + SHA-256 | `normalize_image_id()`, `file_hash()`, `split_fingerprint()`, `open_image()`, `read_mask()`, `index_10k_images()`, `index_10k_official_masks()`, `build_or_load_locked_val_split()`, `verify_zero_leakage()` |
| [m33/importer.py](../m33/importer.py) | 319 | Nhập mask CVAT ZIP/Folder/PNG & kiểm toán chất lượng mask học viên vs GT chính thức | `import_student_masks()`, `match_student_rows()`, `audit_student_vs_official_masks()` |

### 3.2. Nhóm Mô Hình, Huấn Luyện & Báo Cáo
| File | Dòng | Vai trò | Hàm / Lớp quan trọng |
|---|---:|---|---|
| [m33/model.py](../m33/model.py) | 108 | Chọn GPU/CPU, nạp/lưu SegFormer-B0 offline, suy luận chuẩn / Flip-TTA / Upward MS-TTA | `select_device()`, `image_to_tensor()`, `load_model()`, `save_model()`, `_forward_logits()`, `upward_tta_size()`, `predict_mask()` |
| [m33/trainer.py](../m33/trainer.py) | 579 | Pipeline fine-tune hoàn chỉnh v1 & v2 (RFS, Copy-Paste, Class-Weight CE, Label Smoothing, Soft Dice, Night/Rain/Snow Aug, EMA, AMP) | `seed_everything()`, `build_train_class_index()`, `compute_class_weights()`, `compute_rfs_weights()`, `ModelEMA`, `SoftDiceLoss`, `SegmentationTrainDataset`, `_build_optimizer()`, `_evaluate_dev_miou()`, `evaluate_model_with_conditions()`, `train_segformer()` |
| [m33/reporting.py](../m33/reporting.py) | 562 | Xuất báo cáo Baseline & đối chứng 3 chiều (Markdown, CSV 19 lớp, biểu đồ 2 tầng, đường cong huấn luyện, ảnh 5 cột) | `select_diverse_examples()`, `save_baseline_chart()`, `export_baseline_report()`, `save_3way_chart()`, `save_training_curves()`, `export_visual_examples()`, `export_study_report()` |

### 3.3. Nhóm Demo GUI & Video
| File | Dòng | Vai trò | Hàm / Lớp quan trọng |
|---|---:|---|---|
| [m33/study_adapter.py](../m33/study_adapter.py) | 184 | Cầu nối giữa `checkpoints/studies/` + `reports/studies/` với giao diện M33 SegVision | `parse_run_id()`, `completed_runs()`, `read_run()`, `load_eval_rows()`, `read_study_scores()`, `read_study_per_class()`, `read_study_history()`, `study_report_folder()` |
| [m33/inference.py](../m33/inference.py) | 320 | Cache cặp model `(Baseline, Pilot)`, chạy ảnh/frame, tạo lớp phủ màu, bản đồ Diff/Error, lọc nắp capo, Spotlight từng lớp | `Inspection`, `Predictor`, `image_miou()`, `compute_diff_counts()`, `per_class_image_stats()`, `mask_class_coverage()`, `overlay_rgb_array()`, `filtered_overlay()`, `error_overlay()`, `diff_overlay()` |
| [m33/video.py](../m33/video.py) | 228 | Đọc Video/Webcam thread-safe qua OpenCV, ghép khung hình 3 chế độ, xuất MP4 có thanh tiến độ & hủy an toàn | `VideoReader`, `compose_video_frame()`, `export_video()` |
| [m33/visualize.py](../m33/visualize.py) | 20 | Lưu ảnh ghép nhiều khung từ Demo UI | `write_panel()` |
| [m33/demo_app.py](../m33/demo_app.py) | 3.266 | Ứng dụng Desktop **M33 SegVision** (4 trang: `inspect`, `video`, `analytics`, `settings`) | `RESOLUTION_PRESETS`, `TTA_MODE_MAP`, `ExportVideoDialog`, `M33SegVisionDashboard`, `show_demo()`, `main()` |

### 3.4. Nhóm CLI Scripts (`scripts/`)
| Script | Dòng | Vai trò & Tham số chính |
|---|---:|---|
| [scripts/run_baseline.py](../scripts/run_baseline.py) | 108 | Khóa Val split & chấm Baseline (`--config`, `--val-mode split|full10k`, `--device`, `--rebuild-split`) |
| [scripts/audit_masks.py](../scripts/audit_masks.py) | 82 | QC nhanh mask học viên (`--student-masks`, `--student-images`, `--out-dir`, `--previews`, `--config`) |
| [scripts/run_study.py](../scripts/run_study.py) | 328 | Chạy trọn luồng 3 chiều (`--study`, `--student-masks`, `--config`, `--val-mode`, `--epochs`, `--batch`, `--device`, `--skip-official-control`, `--eval-tta`, `--examples`, `--overwrite`) |
| [scripts/launch_demo.py](../scripts/launch_demo.py) | 19 | Khởi chạy GUI M33 SegVision (tự gọi `ensure_project_venv` để kiểm tra đủ `customtkinter, torch, transformers, cv2, matplotlib`) |

---

## 4. Cẩm Nang Sửa Nhanh (Modification Cookbook)

Khi chuyển sang phiên mới và muốn thay đổi một tính năng cụ thể, hãy mở thẳng các file/hàm sau:

| Muốn thay đổi / bổ sung | Mở file | Hàm / vị trí cần sửa | Ghi chú quan trọng |
|---|---|---|---|
| **Đổi tên hoặc ẩn `__control` trong dropdown Demo UI** | [m33/study_adapter.py](../m33/study_adapter.py), [m33/demo_app.py](../m33/demo_app.py) | `completed_runs()`, `parse_run_id()` (L10–39); dropdown & `_pick_default_run()` trong `demo_app.py` | Giữ ánh xạ ngược về `pilot_student` / `control_official` để `read_run()` và `read_study_scores()` vẫn đọc đúng file |
| **Đổi số hiển thị trên thẻ KPI Demo (Eval tổng vs Ảnh hiện tại)** | [m33/demo_app.py](../m33/demo_app.py) | `_update_kpis_from_inspection()` (L2034–2067) | Hiện số lớn là `pilot_s` (ảnh đang mở), dòng phụ là `self.run_scores['pilot']` (798 eval) |
| **Thêm độ phân giải suy luận mới trên Demo** | [m33/demo_app.py](../m33/demo_app.py) | `RESOLUTION_PRESETS` (L109–116) | Chiều cao và chiều rộng nên là **bội số của 32** (yêu cầu kiến trúc SegFormer) |
| **Tinh chỉnh tỷ lệ Upward MS-TTA** | [m33/model.py](../m33/model.py) | `upward_tta_size()` (L74–79), `predict_mask()` (L82–108) | Cả `trainer.py` (eval) và `inference.py` (demo) đều dùng chung `upward_tta_size()` |
| **Thay đổi siêu tham số train (LR, epochs, batch, loss, aug)** | [configs/study_10k_v2.json](../configs/study_10k_v2.json) | Tạo bản sao mới (vd `configs/study_10k_v3.json`) rồi truyền `--config` | Không ghi đè cấu hình cũ nếu muốn giữ khả năng tái lập `student-100` và `student-100-v2` |
| **Sửa công thức Loss / Class Weight / Soft Dice** | [m33/trainer.py](../m33/trainer.py) | `compute_class_weights()`, `SoftDiceLoss`, vòng train trong `train_segformer()` | Luôn giữ `ignore_index=IGNORE` (`255`) |
| **Sửa Rare-Class Copy-Paste hoặc Domain Augmentation** | [m33/trainer.py](../m33/trainer.py) | `SegmentationTrainDataset` (`_apply_copy_paste`, `_apply_domain_aug`, `__getitem__`) | Copy-Paste cần đồng bộ cập nhật cả ảnh RGB lẫn mask `uint8` |
| **Nâng cấp mô hình nền (vd SegFormer-B1 / B2)** | `configs/study_10k_v3.json`, [m33/model.py](../m33/model.py) | Khóa `model.source` & `model.revision` | Phải tải trước trọng số vào `checkpoints/.cache/` khi có mạng (mặc định chạy offline `HF_HUB_OFFLINE=1`) |
| **Huấn luyện với bộ mask học viên mới (vd 150 / 200 ảnh)** | `data/student_masks/`, [scripts/audit_masks.py](../scripts/audit_masks.py), [scripts/run_study.py](../scripts/run_study.py) | Chạy `audit_masks.py` trước → rồi `run_study.py --study student-200 ...` | Tuyệt đối không lấy ảnh từ `10k/val` để gán làm train (sẽ bị `verify_zero_leakage` loại/báo lỗi) |
| **Thêm chỉ số hoặc đổi biểu đồ trong báo cáo** | [m33/reporting.py](../m33/reporting.py) | `save_3way_chart()`, `save_training_curves()`, `export_study_report()` | Đảm bảo giữ nguyên tên cột CSV trong `per_class_3way.csv` vì `study_adapter.py` đang đọc CSV này cho trang Analytics |
| **Sửa giao diện / chế độ Video & Xuất MP4** | [m33/video.py](../m33/video.py), [m33/demo_app.py](../m33/demo_app.py) | `compose_video_frame()`, `export_video()`, `_build_page_video()` | `cv2` dùng `opencv-python-headless` nên tuyệt đối không gọi `cv2.imshow()` |
| **Thêm nhóm điều kiện đánh giá mới (vd đường hầm / cao tốc)** | [data/metadata/val10k_tags.csv](../data/metadata/val10k_tags.csv), [m33/tags.py](../m33/tags.py) | Thêm cột mới vào CSV + thêm bucket trong `ConditionMetricTracker` | Giữ nguyên 3 cột gốc `timeofday, surface, weather` |
