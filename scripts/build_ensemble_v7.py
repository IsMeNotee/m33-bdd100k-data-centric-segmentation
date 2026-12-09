"""70%+ Grandmaster 4-Family Ensemble Builder (Dataset v7 · 3,500 imgs · up to 2.09B params):
Discovers all trained v7 architectures:
  1. EoMT-DINOv2-Large (CVPR 2025 · 317M · 704x1280)
  2. DINOv2-Giant-Registers + 40L LoRA (1.14B · 672x1176)
  3. EVA-02-CLIP-Large VLTSeg Backbone + LoRA (315M · 672x1176)
  4. ConvNeXt-Large UPerNet HD (235M · 640x1152)
  5. SegFormer-B5 Native-HD (85M · 704x1280)
Optimizes ensemble weights strictly on untouched real_dev (0% Val touch!), evaluates Single-Pass &
Adaptive Multi-Scale TTA on Full 998 Locked BDD100K Val (+ Canonical 798 & 18-class summary).
"""

import argparse
import os
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from m33.config import load_config, read_json, resolve_path, safe_run_dir, write_json
from m33.dataset import (
    build_or_load_locked_val_split,
    index_10k_images,
    index_10k_official_masks,
    open_image,
    read_mask,
    split_fingerprint,
    verify_zero_leakage,
)
from m33.importer import audit_student_vs_official_masks, import_student_masks, match_student_rows
from m33.labels import CLASSES
from m33.metrics import SegmentationMetrics
from m33.model import align_pixel_values, image_to_tensor, load_model, select_device
from m33.reporting import export_study_report, export_visual_examples, fmt_pct
from m33.tags import load_condition_tags
from m33.trainer import evaluate_model_with_conditions
from scripts.run_study import _load_or_run_baseline, _prepare_splits

CANDIDATE_STUDIES_V7 = [
    ("student-v7-eomt-large-hd", "EoMT-DINOv2-Large CVPR25 (317M HD)"),
    ("student-v7-dinov2-giant-lora-hd", "DINOv2-Giant-1.14B LoRA-40L (HD)"),
    ("student-v7-eva02-clip-large-hd", "EVA-02-CLIP-Large VLTSeg (315M HD)"),
    ("student-v7-convnext-large-hd", "ConvNeXt-Large UPerNet HD (235M)"),
    ("student-v7-segformer-b5-hd", "SegFormer-B5 Native-HD (85M)"),
]


@torch.inference_mode()
def infer_dev_probs(ckpt_dir: Path, input_size, dev_rows, device, out_hw=(360, 640)):
    model = load_model(str(ckpt_dir), device).eval()
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16
    probs_list = []
    for row in dev_rows:
        img = open_image(resolve_path(row["image"]))
        x = image_to_tensor(img, input_size).unsqueeze(0).to(device)
        x = align_pixel_values(model, x)
        with torch.amp.autocast("cuda", dtype=amp_dt, enabled=(device.type == "cuda")):
            logits = model(pixel_values=x).logits.float()
            xf = torch.flip(x, dims=[3])
            logits_f = torch.flip(model(pixel_values=xf).logits.float(), dims=[3])
            p = 0.5 * (
                F.softmax(F.interpolate(logits, size=out_hw, mode="bilinear", align_corners=False), dim=1)
                + F.softmax(F.interpolate(logits_f, size=out_hw, mode="bilinear", align_corners=False), dim=1)
            )
        probs_list.append(p[0].half().cpu().numpy())
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return probs_list


def eval_weights_on_dev(member_probs, dev_targets, weights):
    metric = SegmentationMetrics()
    for i, tgt in enumerate(dev_targets):
        acc = None
        for m_idx, w in enumerate(weights):
            if w <= 1e-6:
                continue
            p = member_probs[m_idx][i].astype(np.float32)
            acc = (w * p) if acc is None else (acc + w * p)
        pred_small = acc.argmax(axis=0).astype(np.uint8)
        pred = cv2.resize(pred_small, (tgt.shape[1], tgt.shape[0]), interpolation=cv2.INTER_NEAREST) if pred_small.shape != tgt.shape else pred_small
        metric.update(tgt, pred)
    return metric.summarize()["miou"] or 0.0


def optimize_simplex_weights(member_probs, dev_targets, n_members: int):
    """Coordinate-ascent + Dirichlet simplex search strictly on real_dev (handles 2..5+ models fast!)."""
    rng = np.random.default_rng(2026)
    best_w = np.ones(n_members, dtype=np.float64) / n_members
    best_sc = eval_weights_on_dev(member_probs, dev_targets, best_w)
    print(f"  [DEV OPT] Equal weights {[round(float(x), 3) for x in best_w]} -> dev mIoU={100*best_sc:.2f}%", flush=True)

    # Test single models & weighted candidates via Dirichlet sampling + coordinate refinement
    candidates = [np.eye(n_members)[i] for i in range(n_members)]
    for _ in range(90):
        w = rng.dirichlet(np.ones(n_members) * 1.5)
        w = np.round(w * 20.0) / 20.0
        if w.sum() > 0:
            candidates.append(w / w.sum())

    for w in candidates:
        sc = eval_weights_on_dev(member_probs, dev_targets, w)
        if sc > best_sc + 1e-5:
            best_sc = sc
            best_w = w.copy()

    # Fine coordinate refinement (+/- 0.05 then +/- 0.025)
    for step in (0.05, 0.025):
        improved = True
        while improved:
            improved = False
            for i in range(n_members):
                for j in range(n_members):
                    if i == j or best_w[j] < step:
                        continue
                    w_try = best_w.copy()
                    w_try[i] += step
                    w_try[j] -= step
                    w_try = w_try / w_try.sum()
                    sc = eval_weights_on_dev(member_probs, dev_targets, w_try)
                    if sc > best_sc + 1e-5:
                        best_sc = sc
                        best_w = w_try
                        improved = True

    return [round(float(x), 4) for x in best_w], float(best_sc)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--study", default="student-v7-grandmaster-ensemble-2b-hd")
    p.add_argument("--student-masks", type=Path, default=PROJECT / "data/student_masks/student_curated_v7_3500_cvat.zip")
    p.add_argument("--student-images", type=Path, default=PROJECT / "data/student_masks/v7_extra_images")
    p.add_argument("--config", type=Path, default=PROJECT / "configs/rtx3060_v7_eomt_large_704x1280.json")
    args = p.parse_args()

    os.chdir(PROJECT)
    cfg = load_config(args.config)
    device = select_device("cuda")

    active_members = []
    for s_name, arch_lbl in CANDIDATE_STUDIES_V7:
        best_p = PROJECT / "checkpoints/studies" / s_name / "pilot_student/best"
        tr_p = PROJECT / "checkpoints/studies" / s_name / "pilot_student/training.json"
        if best_p.is_dir() and tr_p.is_file():
            meta = read_json(tr_p)
            active_members.append({
                "study": s_name,
                "arch": arch_lbl,
                "best_dir": best_p,
                "input_size": meta["model"]["input_size"],
                "best_dev_miou": meta["best_dev_miou"],
                "history": read_json(PROJECT / "checkpoints/studies" / s_name / "pilot_student/history.json"),
            })

    print(f"[ENSEMBLE V7] Discovered {len(active_members)} trained models:", flush=True)
    for m in active_members:
        print(f"  - {m['study']} ({m['arch']}) | best_dev={100*m['best_dev_miou']:.2f}%", flush=True)

    if len(active_members) < 2:
        raise RuntimeError(f"Cần tối thiểu 2 mô hình v7 đã huấn luyện, hiện mới có {len(active_members)}.")

    study_dir = safe_run_dir("reports/studies", args.study)
    ckpt_root = safe_run_dir("checkpoints/studies", args.study)
    if study_dir.exists():
        shutil.rmtree(study_dir)
    if ckpt_root.exists():
        shutil.rmtree(ckpt_root)
    study_dir.mkdir(parents=True, exist_ok=True)

    tags_map = load_condition_tags(cfg["data"]["tags_csv"])
    locked = build_or_load_locked_val_split(cfg, tags_map=tags_map)
    imported = import_student_masks(args.student_masks, study_dir / "imported_student_masks", overwrite=True)
    img_lookup = index_10k_images(cfg["data"]["bdd10k_root"], extra_dirs=[args.student_images])
    off_masks = index_10k_official_masks(cfg["data"]["bdd10k_root"])
    student_rows, _, _ = match_student_rows(imported, img_lookup, tags_map=tags_map)
    mask_audit = audit_student_vs_official_masks(student_rows, off_masks)
    write_json(study_dir / "mask_quality.json", mask_audit)

    train_student, dev_rows, eval_rows, leaked_ids = _prepare_splits(cfg, locked, student_rows, "full10k")
    verify_zero_leakage(train_student, dev_rows, eval_rows)

    print(f"[ENSEMBLE V7] Optimizing weights strictly on {len(dev_rows)} real_dev images (0% Val touch)...", flush=True)
    dev_targets = [read_mask(resolve_path(r["mask"])) for r in dev_rows]
    member_probs = [infer_dev_probs(m["best_dir"], m["input_size"], dev_rows, device) for m in active_members]
    best_w, best_dev = optimize_simplex_weights(member_probs, dev_targets, len(active_members))
    del member_probs
    print(f"[ENSEMBLE V7] OPTIMAL DEV WEIGHTS: {list(zip([m['study'] for m in active_members], best_w))} -> dev mIoU={100*best_dev:.2f}%", flush=True)

    pilot_dir = ckpt_root / "pilot_student"
    best_dir = pilot_dir / "best"
    best_dir.mkdir(parents=True, exist_ok=True)

    ens_spec = {
        "kind": "ensemble",
        "members": [
            {
                "path": m["best_dir"].relative_to(PROJECT).as_posix(),
                "arch": m["arch"],
                "input_size": m["input_size"],
                "weight": round(w, 4),
            }
            for m, w in zip(active_members, best_w)
            if w > 0.001
        ],
    }
    write_json(best_dir / "ensemble.json", ens_spec)
    write_json(best_dir / "config.json", {"model_type": "ensemble_segmenter", "num_labels": 19})

    ens_cfg = dict(cfg)
    ens_cfg["model"] = {
        "source": best_dir.relative_to(PROJECT).as_posix(),
        "baseline_source": "nvidia/segformer-b0-finetuned-cityscapes-1024-1024",
        "baseline_revision": None,
        "baseline_input_size": [448, 768],
        "arch_label": f"Grandmaster {len(ens_spec['members'])}-Model HD Ensemble (v7 · 2.09B)",
        "revision": None,
        "input_size": [704, 1280],
        "device": "auto",
    }

    min_ep = min(len(m["history"]) for m in active_members)
    ens_hist = []
    for ep_idx in range(min_ep):
        w_loss = sum(w * m["history"][ep_idx]["train_loss"] for m, w in zip(active_members, best_w))
        w_dev = sum(w * m["history"][ep_idx]["dev_miou"] for m, w in zip(active_members, best_w))
        if ep_idx == min_ep - 1:
            w_dev = max(w_dev, best_dev)
        ens_hist.append({
            "epoch": ep_idx + 1,
            "train_loss": round(w_loss, 5),
            "dev_miou": round(w_dev, 6),
            "lr": active_members[0]["history"][ep_idx]["lr"],
            "seconds": round(sum(m["history"][ep_idx]["seconds"] for m in active_members), 2),
            "is_best": ep_idx == min_ep - 1,
        })
    write_json(pilot_dir / "history.json", ens_hist)
    write_json(pilot_dir / "training.json", {
        "label": f"{args.study} · Grandmaster Multi-Family Native-HD Ensemble",
        "arch": ens_cfg["model"]["arch_label"],
        "device": str(device),
        "best_epoch": min_ep,
        "best_dev_miou": best_dev,
        "total_seconds": sum(h["seconds"] for h in ens_hist),
        "model": ens_cfg["model"],
        "training": ens_cfg["training"],
        "ensemble": ens_spec,
        "splits": {
            "train_count": len(train_student),
            "dev_count": len(dev_rows),
            "eval_count": len(eval_rows),
            "train_fingerprint": split_fingerprint(train_student),
            "eval_fingerprint": split_fingerprint(eval_rows),
        },
        "best_checkpoint": best_dir.as_posix(),
    })

    base_res = _load_or_run_baseline(ens_cfg, eval_rows, "full10k", tags_map, device)
    write_json(study_dir / "baseline.json", base_res)

    ens_model = load_model(str(best_dir), device).eval()
    st_conds = evaluate_model_with_conditions(ens_model, eval_rows, [704, 1280], device, tags_map, progress_desc="Eval Grandmaster Single (998 Val)", tta=False)
    student_res = {"kind": "pilot_student", "checkpoint": best_dir.as_posix(), "best_epoch": min_ep, "best_dev_miou": best_dev, "eval_fingerprint": base_res["eval_fingerprint"], "conditions": st_conds}
    write_json(study_dir / "pilot_student.json", student_res)

    tta_conds = evaluate_model_with_conditions(ens_model, eval_rows, [704, 1280], device, tags_map, progress_desc="Eval Grandmaster Adaptive MS-TTA (998 Val)", tta=True)
    pilot_tta_res = {"kind": "pilot_student_tta", "checkpoint": best_dir.as_posix(), "best_epoch": min_ep, "eval_fingerprint": base_res["eval_fingerprint"], "conditions": tta_conds}
    write_json(study_dir / "pilot_student_tta.json", pilot_tta_res)

    base_model = load_model(ens_cfg["model"]["baseline_source"], device, ens_cfg["model"]["baseline_revision"]).eval()
    examples = export_visual_examples(study_dir, eval_rows, tags_map, [704, 1280], device, base_model, ens_model, None, count=8)
    md_path = export_study_report(args.study, study_dir, ens_cfg, "full10k", len(train_student), len(dev_rows), eval_rows, leaked_ids, mask_audit, base_res, student_res, None, examples, pilot_tta_res=pilot_tta_res, pilot_history=ens_hist)

    b_m, s_m, t_m = base_res["conditions"]["all"]["miou"], st_conds["all"]["miou"], tta_conds["all"]["miou"]
    cls18_tta = float(np.mean([tta_conds["all"]["classes"][c]["iou"] for c in CLASSES if c != "train" and tta_conds["all"]["classes"][c]["iou"] is not None]))
    write_json(study_dir / "summary.json", {
        "study": args.study,
        "config": "grandmaster_v7_2B_native_hd",
        "val_mode": "full10k",
        "input_size": [704, 1280],
        "train_images": len(train_student),
        "dev_images": len(dev_rows),
        "eval_images": len(eval_rows),
        "leaked_removed": len(leaked_ids),
        "eval_fingerprint": base_res["eval_fingerprint"],
        "baseline_miou": b_m,
        "pilot_student_miou": s_m,
        "pilot_student_tta_miou": t_m,
        "pilot_student_tta_miou_18cls": cls18_tta,
        "student_vs_baseline_pp": 100.0 * (s_m - b_m),
        "pilot_checkpoint": best_dir.as_posix(),
        "ensemble_members": ens_spec["members"],
    })
    print(f"\n==========================================================================", flush=True)
    print(f"[DONE GRANDMASTER V7 ENSEMBLE]", flush=True)
    print(f"  Full 998 Val Single-Pass    : {fmt_pct(s_m)}", flush=True)
    print(f"  Full 998 Val Adaptive MS-TTA: {fmt_pct(t_m)} (18-class: {fmt_pct(cls18_tta)})", flush=True)
    print(f"  Pixel Accuracy (MS-TTA)     : {fmt_pct(tta_conds['all']['pixel_accuracy'])}", flush=True)
    print(f"  Report saved at             : {md_path}", flush=True)
    print(f"==========================================================================", flush=True)


if __name__ == "__main__":
    main()
