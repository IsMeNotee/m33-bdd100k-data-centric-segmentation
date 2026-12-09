"""Multi-architecture Semantic Segmentation Engine:
- SegFormer (MiT-B0..B5)
- UPerNet (ConvNeXt-Base/Large, DINOv2-Large)
- EoMT-DINOv2-Large (CVPR 2025 Highlight · Encoder-only Mask Transformer, dynamic rectangular HD!)
- DINOv2-Giant-Registers (1.14B params) + Rein/LoRA (all 40 layers) + Multi-Scale FPN-PPM Head
- EVA-02-CLIP-Large (VLTSeg backbone · 2B CLIP pretrain) + LoRA (all 24 RoPE layers) + Multi-Scale FPN-PPM Head
- Drop-in Multi-Architecture EnsembleSegmenter & Adaptive Multi-Scale TTA
"""

import functools
import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

logging.getLogger("kernels").setLevel(logging.ERROR)

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from safetensors.torch import load_file as load_safetensors
from safetensors.torch import save_file as save_safetensors
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from transformers import (
    AutoConfig,
    AutoModelForSemanticSegmentation,
    Dinov2Backbone,
    Dinov2Config,
    Dinov2WithRegistersModel,
    EomtForUniversalSegmentation,
    UperNetConfig,
    UperNetForSemanticSegmentation,
)

from .config import CACHE_DIR, resolve_path
from .labels import CLASSES

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
ID2LABEL = {idx: name for idx, name in enumerate(CLASSES)}
LABEL2ID = {name: idx for idx, name in enumerate(CLASSES)}


def select_device(requested="auto"):
    if requested == "cpu":
        return torch.device("cpu")
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("Đã chọn CUDA nhưng không tìm thấy GPU khả dụng.")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def image_to_tensor(image, input_size):
    height, width = input_size
    resized = image.resize((width, height), Image.Resampling.BILINEAR)
    arr = np.asarray(resized, dtype=np.float32) / 255.0
    arr = (arr - MEAN) / STD
    return torch.from_numpy(arr.transpose(2, 0, 1))


def _model_stride_divisor(model) -> int:
    """Return spatial divisor required by model backbone (16 for EoMT, 14 for ViT-14, 32 otherwise)."""
    if hasattr(model, "stride_divisor"):
        return int(model.stride_divisor)
    cfg = getattr(model, "config", None)
    if cfg is None:
        return 32
    bb = getattr(cfg, "backbone_config", None)
    mtype = str(getattr(bb, "model_type", "") or getattr(cfg, "model_type", "")).lower()
    if "eomt" in mtype:
        return int(getattr(cfg, "patch_size", 16) or 16)
    if "dinov2" in mtype or "eva02" in mtype:
        return int(getattr(bb, "patch_size", 14) or 14)
    return 32


def align_pixel_values(model, pixel_values: torch.Tensor) -> torch.Tensor:
    """Ensure spatial H, W satisfy backbone patch/stage divisor (16 for EoMT, 14 for ViT-14, 32 for CNN/MiT)."""
    if isinstance(model, EnsembleSegmenter):
        return pixel_values
    div = _model_stride_divisor(model)
    h, w = pixel_values.shape[-2:]
    nh = max(div * 4, int(round(h / div)) * div)
    nw = max(div * 4, int(round(w / div)) * div)
    if nh == h and nw == w:
        return pixel_values
    return F.interpolate(pixel_values, size=(nh, nw), mode="bilinear", align_corners=False)


# ============================================================================
# 1. LoRA / Rein Token-Refinement Adapter & GroupNorm Multi-Scale FPN-PPM Head
# ============================================================================

class LoRALinear(nn.Module):
    """Low-Rank Adaptation wrapper preserving exact pretrained weights at step 0."""

    def __init__(self, base_linear: nn.Linear, rank: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = int(rank)
        self.scaling = float(alpha) / max(1, self.rank)
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.lora_A = nn.Parameter(torch.empty(self.rank, base_linear.in_features))
        self.lora_B = nn.Parameter(torch.zeros(base_linear.out_features, self.rank))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base(x.to(self.base.weight.dtype))
        lora_in = self.drop(x).to(self.lora_A.dtype)
        delta = F.linear(F.linear(lora_in, self.lora_A), self.lora_B) * self.scaling
        return base_out + delta.to(base_out.dtype)


def inject_lora(module: nn.Module, target_names: tuple[str, ...], rank: int = 16, alpha: float = 32.0, dropout: float = 0.05) -> int:
    """Replace matching nn.Linear layers inside module with LoRALinear."""
    replaced = 0
    for full_name, child in list(module.named_modules()):
        leaf = full_name.split(".")[-1]
        if isinstance(child, nn.Linear) and leaf in target_names:
            parent_name = ".".join(full_name.split(".")[:-1])
            parent = module.get_submodule(parent_name) if parent_name else module
            setattr(parent, leaf, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
            replaced += 1
    return replaced


class _GNConv(nn.Sequential):
    """Batch-size-1-invariant Conv-GroupNorm-GELU block (identical statistics at bs=1 vs bs=16!)."""

    def __init__(self, c_in: int, c_out: int, k: int = 3, p: int = 1, groups: int = 32):
        g = min(groups, c_out)
        while c_out % g != 0 and g > 1:
            g -= 1
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel_size=k, padding=p, bias=False),
            nn.GroupNorm(g, c_out),
            nn.GELU(),
        )


class MultiScaleFPNPPMHead(nn.Module):
    """Multi-Scale Feature Pyramid + Pyramid Pooling Decoder with GroupNorm (zero BatchNorm bs=1 drift!)."""

    def __init__(self, in_dim: int, hidden_dim: int = 512, num_classes: int = len(CLASSES), dropout: float = 0.1):
        super().__init__()
        # Multi-scale spatial adapters matching ViT-Adapter / UPerNet multi-level geometry
        g0 = min(32, hidden_dim)
        while hidden_dim % g0 != 0 and g0 > 1:
            g0 -= 1
        self.proj0 = nn.Sequential(
            nn.ConvTranspose2d(in_dim, hidden_dim, kernel_size=2, stride=2, bias=False),
            nn.GroupNorm(g0, hidden_dim),
            nn.GELU(),
            _GNConv(hidden_dim, hidden_dim, k=3, p=1),
        )
        self.proj1 = _GNConv(in_dim, hidden_dim, k=1, p=0)
        self.proj2 = _GNConv(in_dim, hidden_dim, k=1, p=0)
        self.proj3 = _GNConv(in_dim, hidden_dim, k=1, p=0)

        # Pyramid Pooling Module (1x1, 2x2, 3x3, 6x6) with GroupNorm (1x1 uses g=1 = LayerNorm)
        ppm_c = max(16, hidden_dim // 4)
        self.ppm_scales = (1, 2, 3, 6)
        self.ppm_branches = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(s),
                _GNConv(hidden_dim, ppm_c, k=1, p=0, groups=(1 if s == 1 else min(16, max(1, ppm_c // 4)))),
            )
            for s in self.ppm_scales
        ])
        self.ppm_fuse = _GNConv(hidden_dim + len(self.ppm_scales) * ppm_c, hidden_dim, k=3, p=1)

        # Multi-scale FPN aggregation + high-res 2x refinement head
        self.fpn_fuse = nn.Sequential(
            _GNConv(hidden_dim * 4, hidden_dim, k=3, p=1),
            nn.Dropout2d(dropout),
            _GNConv(hidden_dim, hidden_dim // 2, k=3, p=1),
        )
        self.classifier = nn.Conv2d(hidden_dim // 2, num_classes, kernel_size=1)

    def forward(self, feats: list[torch.Tensor]) -> torch.Tensor:
        f0, f1, f2, f3 = feats
        p0 = self.proj0(f0)  # [B, H_dim, 2*gh, 2*gw]
        hi_hw = p0.shape[-2:]

        p1 = F.interpolate(self.proj1(f1), size=hi_hw, mode="bilinear", align_corners=False)
        p2 = F.interpolate(self.proj2(f2), size=hi_hw, mode="bilinear", align_corners=False)

        b3 = self.proj3(f3)
        ppm_outs = [b3] + [
            F.interpolate(br(b3), size=b3.shape[-2:], mode="bilinear", align_corners=False)
            for br in self.ppm_branches
        ]
        p3 = F.interpolate(self.ppm_fuse(torch.cat(ppm_outs, dim=1)), size=hi_hw, mode="bilinear", align_corners=False)

        fused = self.fpn_fuse(torch.cat([p0, p1, p2, p3], dim=1))
        return self.classifier(fused)


# ============================================================================
# 2. CVPR 2025 Highlight: EoMT-DINOv2-Large (Dynamic Rectangular Native-HD!)
# ============================================================================

class _EomtDynamicEmbeddings(nn.Module):
    """Drop-in replacement for EomtEmbeddings with differentiable 2D bicubic pos_emb interpolation."""

    def __init__(self, orig_emb: nn.Module):
        super().__init__()
        self.config = orig_emb.config
        self.patch_size = orig_emb.patch_size
        self.cls_token = orig_emb.cls_token
        self.register_tokens = orig_emb.register_tokens
        self.patch_embeddings = orig_emb.patch_embeddings
        self.dropout = orig_emb.dropout
        self.num_prefix_tokens = orig_emb.num_prefix_tokens

        pos_w = orig_emb.position_embeddings.weight.detach()  # [4096, 1024]
        base_g = int(round(math.sqrt(pos_w.shape[0])))
        pos_2d = pos_w.transpose(0, 1).reshape(1, -1, base_g, base_g).contiguous()
        self.pos_emb_2d = nn.Parameter(pos_2d)

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        bs, _, h, w = pixel_values.shape
        ps = self.patch_size if isinstance(self.patch_size, int) else self.patch_size[0]
        gh, gw = h // ps, w // ps
        embeddings = self.patch_embeddings(pixel_values)
        pos = F.interpolate(self.pos_emb_2d.float(), size=(gh, gw), mode="bicubic", align_corners=False)
        pos = pos.to(embeddings.dtype).flatten(2).transpose(1, 2)  # [1, gh*gw, C]
        embeddings = embeddings + pos
        cls_tokens = self.cls_token.expand(bs, -1, -1).to(embeddings.dtype)
        reg_tokens = self.register_tokens.expand(bs, -1, -1).to(embeddings.dtype)
        embeddings = torch.cat([cls_tokens, reg_tokens, embeddings], dim=1)
        return self.dropout(embeddings)


class EomtSemanticSegmenter(nn.Module):
    """EoMT-DINOv2-Large-1024 wrapped for arbitrary 16:9 HD semantic segmentation & direct OHEM/Dice/Lovasz fine-tuning."""

    stride_divisor = 16

    def __init__(self, base_model_id: str = "tue-mps/cityscapes_semantic_eomt_large_1024", cache_dir: str | None = None):
        super().__init__()
        self.base_model_id = base_model_id
        cache_s = cache_dir or str(CACHE_DIR)
        try:
            self.eomt = EomtForUniversalSegmentation.from_pretrained(base_model_id, cache_dir=cache_s, local_files_only=True)
        except OSError:
            self.eomt = EomtForUniversalSegmentation.from_pretrained(base_model_id, cache_dir=cache_s)
        self.eomt.embeddings = _EomtDynamicEmbeddings(self.eomt.embeddings)
        self.config = SimpleNamespace(
            model_type="eomt_semantic_wrapper",
            patch_size=16,
            num_labels=len(CLASSES),
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            base_model=base_model_id,
        )

    def enable_gradient_checkpointing(self):
        ckpt_fn = functools.partial(torch_checkpoint, use_reentrant=False)
        for layer in self.eomt.layers:
            layer.gradient_checkpointing = True
            layer._gradient_checkpointing_func = ckpt_fn

    def forward(self, pixel_values: torch.Tensor):
        h, w = pixel_values.shape[-2:]
        self.eomt.grid_size = (h // 16, w // 16)
        emb_dtype = self.eomt.embeddings.patch_embeddings.projection.weight.dtype
        out = self.eomt(pixel_values=pixel_values.to(dtype=emb_dtype))
        cls_p = F.softmax(out.class_queries_logits.float(), dim=-1)[..., :-1]  # [B, Q, 19]
        msk_p = out.masks_queries_logits.float().sigmoid()                     # [B, Q, H/4, W/4]
        sem = torch.einsum("bqc,bqhw->bchw", cls_p, msk_p)
        logits = torch.log(sem.clamp(min=1e-6))
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, directory: str):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        meta = {"wrapper": "eomt_semantic", "base_model": self.base_model_id}
        (out / "wrapper_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (out / "config.json").write_text(json.dumps({"model_type": "eomt_semantic_wrapper", "num_labels": len(CLASSES)}, indent=2), encoding="utf-8")
        sd = {k: v.detach().cpu().contiguous() for k, v in self.state_dict().items()}
        save_safetensors(sd, str(out / "model.safetensors"))


# ============================================================================
# 3. Meta DINOv2-Giant-Registers (1.14B) + Rein/LoRA (40 Layers) + FPN-PPM
# ============================================================================

class Dinov2GiantLoRASegmenter(nn.Module):
    """1.14B DINOv2-Giant-Registers with frozen bf16 weights + trainable LoRA across ALL 40 layers + FPN-PPM Head."""

    stride_divisor = 14

    def __init__(
        self,
        base_model_id: str = "facebook/dinov2-with-registers-giant",
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        hidden_dim: int = 512,
        cache_dir: str | None = None,
    ):
        super().__init__()
        self.base_model_id = base_model_id
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.hidden_dim = int(hidden_dim)
        cache_s = cache_dir or str(CACHE_DIR)
        try:
            self.backbone = Dinov2WithRegistersModel.from_pretrained(base_model_id, cache_dir=cache_s, local_files_only=True)
        except OSError:
            self.backbone = Dinov2WithRegistersModel.from_pretrained(base_model_id, cache_dir=cache_s)

        for p in self.backbone.parameters():
            p.requires_grad_(False)
        n_lora = inject_lora(
            self.backbone.encoder,
            target_names=("q_proj", "k_proj", "v_proj", "o_proj"),
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            dropout=lora_dropout,
        )
        self.num_prefix = 1 + int(getattr(self.backbone.config, "num_register_tokens", 4))
        n_layers = int(self.backbone.config.num_hidden_layers)
        self.out_indices = (n_layers // 4, n_layers // 2, (3 * n_layers) // 4, n_layers)
        in_dim = int(self.backbone.config.hidden_size)
        self.decode_head = MultiScaleFPNPPMHead(in_dim=in_dim, hidden_dim=self.hidden_dim, num_classes=len(CLASSES))
        self._use_grad_ckpt = False
        self.config = SimpleNamespace(
            model_type="dinov2_giant_lora_wrapper",
            patch_size=14,
            num_labels=len(CLASSES),
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            base_model=base_model_id,
            lora_layers=n_lora,
        )

    def enable_gradient_checkpointing(self):
        self._use_grad_ckpt = True

    def cast_frozen_backbone_bf16(self):
        """Cast frozen Giant backbone weights to bf16 (2.28 GB!) while keeping LoRA & decode_head fp32."""
        for name, mod in self.backbone.named_modules():
            if isinstance(mod, LoRALinear):
                mod.base.to(dtype=torch.bfloat16)
                mod.lora_A.data = mod.lora_A.data.float()
                mod.lora_B.data = mod.lora_B.data.float()
            elif not any(isinstance(c, LoRALinear) for c in mod.modules()):
                for p in mod.parameters(recurse=False):
                    if not p.requires_grad:
                        p.data = p.data.to(dtype=torch.bfloat16)

    def forward(self, pixel_values: torch.Tensor):
        bs, _, h, w = pixel_values.shape
        gh, gw = h // 14, w // 14
        # Run embeddings + 40 encoder layers with optional per-block gradient checkpointing!
        emb_dtype = self.backbone.embeddings.patch_embeddings.projection.weight.dtype
        hidden = self.backbone.embeddings(pixel_values.to(emb_dtype))
        if self._use_grad_ckpt and self.training and not hidden.requires_grad:
            hidden = hidden.detach().requires_grad_(True)
        selected = []
        for idx, layer in enumerate(self.backbone.encoder.layer, start=1):
            if self._use_grad_ckpt and self.training:
                hidden = torch_checkpoint(lambda hs, _l=layer: _l(hs), hidden, use_reentrant=False)
            else:
                hidden = layer(hidden)
            if isinstance(hidden, tuple):
                hidden = hidden[0]
            if idx in self.out_indices:
                t = self.backbone.layernorm(hidden) if idx == self.out_indices[-1] else hidden
                hdtype = next(self.decode_head.parameters()).dtype
                sp = t[:, self.num_prefix:, :].to(dtype=hdtype).transpose(1, 2).reshape(bs, -1, gh, gw).contiguous()
                selected.append(sp)
        logits = self.decode_head(selected).float()
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, directory: str):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "wrapper": "dinov2_giant_lora",
            "base_model": self.base_model_id,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "hidden_dim": self.hidden_dim,
        }
        (out / "wrapper_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (out / "config.json").write_text(json.dumps({"model_type": "dinov2_giant_lora_wrapper", "num_labels": len(CLASSES)}, indent=2), encoding="utf-8")
        # Save ONLY trainable LoRA + decode_head weights (~140 MB instead of 4.6 GB!)
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        sd = {
            k: v.detach().cpu().float().contiguous()
            for k, v in self.state_dict().items()
            if k in trainable_names or ".lora_" in k or k.startswith("decode_head.")
        }
        save_safetensors(sd, str(out / "trainable_adapter.safetensors"))


# ============================================================================
# 4. EVA-02-CLIP-Large (VLTSeg 72.5% Backbone) + LoRA + Multi-Scale FPN-PPM
# ============================================================================

class Eva02ClipLoRASegmenter(nn.Module):
    """EVA-02-CLIP-Large (2B CLIP + MIM-38M pretrain, 2D RoPE + SwiGLU) + LoRA across 24 blocks + FPN-PPM Head."""

    stride_divisor = 14

    def __init__(
        self,
        timm_name: str = "eva02_large_patch14_448.mim_m38m_ft_in22k_in1k",
        lora_rank: int = 16,
        lora_alpha: float = 32.0,
        lora_dropout: float = 0.05,
        unfreeze_top_blocks: int = 6,
        hidden_dim: int = 512,
    ):
        super().__init__()
        import timm

        self.timm_name = timm_name
        self.lora_rank = int(lora_rank)
        self.lora_alpha = float(lora_alpha)
        self.unfreeze_top_blocks = int(unfreeze_top_blocks)
        self.hidden_dim = int(hidden_dim)

        self.backbone = timm.create_model(timm_name, pretrained=True, dynamic_img_size=True, num_classes=0)
        for p in self.backbone.parameters():
            p.requires_grad_(False)
        n_lora = inject_lora(
            self.backbone.blocks,
            target_names=("q_proj", "k_proj", "v_proj", "proj"),
            rank=self.lora_rank,
            alpha=self.lora_alpha,
            dropout=lora_dropout,
        )
        # Optionally unfreeze top N transformer blocks (beyond LoRA) for deep domain adaptation
        depth = len(self.backbone.blocks)
        if self.unfreeze_top_blocks > 0:
            for blk in self.backbone.blocks[max(0, depth - self.unfreeze_top_blocks):]:
                for name, p in blk.named_parameters():
                    if ".base." not in name:
                        p.requires_grad_(True)

        self.out_indices = (depth // 4 - 1, depth // 2 - 1, (3 * depth) // 4 - 1, depth - 1)
        in_dim = int(self.backbone.num_features)
        self.decode_head = MultiScaleFPNPPMHead(in_dim=in_dim, hidden_dim=self.hidden_dim, num_classes=len(CLASSES))
        self.config = SimpleNamespace(
            model_type="eva02_clip_lora_wrapper",
            patch_size=14,
            num_labels=len(CLASSES),
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            timm_name=timm_name,
            lora_layers=n_lora,
        )

    def enable_gradient_checkpointing(self):
        if hasattr(self.backbone, "set_grad_checkpointing"):
            self.backbone.set_grad_checkpointing(True)

    def forward(self, pixel_values: torch.Tensor):
        bb_dtype = next(self.backbone.parameters()).dtype
        hdtype = next(self.decode_head.parameters()).dtype
        pv = pixel_values.to(dtype=bb_dtype)
        if self.training and not pv.requires_grad:
            pv = pv.detach().requires_grad_(True)
        feats = self.backbone.forward_intermediates(pv, indices=list(self.out_indices), intermediates_only=True)
        feats_t = [f.to(dtype=hdtype) for f in feats]
        logits = self.decode_head(feats_t).float()
        return SimpleNamespace(logits=logits)

    def save_pretrained(self, directory: str):
        out = Path(directory)
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "wrapper": "eva02_clip_lora",
            "timm_name": self.timm_name,
            "lora_rank": self.lora_rank,
            "lora_alpha": self.lora_alpha,
            "unfreeze_top_blocks": self.unfreeze_top_blocks,
            "hidden_dim": self.hidden_dim,
        }
        (out / "wrapper_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        (out / "config.json").write_text(json.dumps({"model_type": "eva02_clip_lora_wrapper", "num_labels": len(CLASSES)}, indent=2), encoding="utf-8")
        trainable_names = {n for n, p in self.named_parameters() if p.requires_grad}
        sd = {
            k: v.detach().cpu().float().contiguous()
            for k, v in self.state_dict().items()
            if k in trainable_names or ".lora_" in k or k.startswith("decode_head.")
        }
        save_safetensors(sd, str(out / "trainable_adapter.safetensors"))


# ============================================================================
# 5. Memory-Efficient Multi-Architecture Ensemble & Unified Loader
# ============================================================================

class EnsembleSegmenter(nn.Module):
    """Memory-efficient Multi-Architecture Probability Ensemble (auto CPU-offload when >=4 giant models!)."""

    def __init__(self, members_spec: list[dict], device: torch.device):
        super().__init__()
        self.models = nn.ModuleList()
        self.weights: list[float] = []
        self.member_names: list[str] = []
        self.member_sizes: list[tuple[int, int] | None] = []
        self._exec_device = device
        self._offload_to_cpu = (device.type == "cuda") and (len(members_spec) >= 4)
        use_low_prec = device.type == "cuda"
        low_dtype = torch.bfloat16 if (use_low_prec and torch.cuda.is_bf16_supported()) else torch.float16
        load_dev = torch.device("cpu") if self._offload_to_cpu else device

        w_raw = [float(m.get("weight", 1.0)) for m in members_spec]
        w_sum = max(1e-8, sum(w_raw))
        for m, wr in zip(members_spec, w_raw):
            m_path = resolve_path(m["path"])
            sub = load_model(str(m_path), load_dev).eval()
            for p in sub.parameters():
                p.requires_grad_(False)
            if use_low_prec:
                sub = sub.to(dtype=low_dtype)
            self.models.append(sub)
            self.weights.append(wr / w_sum)
            self.member_names.append(m.get("arch", m_path.parent.parent.name))
            sz = m.get("input_size")
            self.member_sizes.append(tuple(sz) if sz else None)

        self.config = SimpleNamespace(
            model_type="ensemble_segmenter",
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
            num_labels=len(CLASSES),
            members=self.member_names,
        )

    def forward(self, pixel_values: torch.Tensor):
        h, w = pixel_values.shape[-2:]
        grid_hw = (max(32, h // 4), max(32, w // 4))
        prob_acc = None
        for sub, weight in zip(self.models, self.weights):
            if self._offload_to_cpu:
                sub.to(self._exec_device)
            pv = align_pixel_values(sub, pixel_values)
            sub_dtype = next(sub.parameters()).dtype
            if sub_dtype in (torch.float16, torch.bfloat16):
                pv = pv.to(dtype=sub_dtype)
            logits = sub(pixel_values=pv).logits.float()
            if self._offload_to_cpu:
                sub.to("cpu")
            if logits.shape[-2:] != grid_hw:
                logits = F.interpolate(logits, size=grid_hw, mode="bilinear", align_corners=False)
            probs = F.softmax(logits, dim=1)
            prob_acc = (weight * probs) if prob_acc is None else (prob_acc + weight * probs)

        fused_logits = torch.log(prob_acc.clamp(min=1e-7))
        return SimpleNamespace(logits=fused_logits)


def _build_dinov2_upernet(backbone_id: str):
    """Construct UPerNet + pretrained Meta DINOv2-Large backbone with 19-class segmentation head."""
    cache_s = str(CACHE_DIR)
    try:
        bb_cfg = Dinov2Config.from_pretrained(backbone_id, out_indices=[6, 12, 18, 24], reshape_hidden_states=True, cache_dir=cache_s, local_files_only=True)
        pretrained_bb = Dinov2Backbone.from_pretrained(backbone_id, config=bb_cfg, cache_dir=cache_s, local_files_only=True)
    except OSError:
        bb_cfg = Dinov2Config.from_pretrained(backbone_id, out_indices=[6, 12, 18, 24], reshape_hidden_states=True, cache_dir=cache_s)
        pretrained_bb = Dinov2Backbone.from_pretrained(backbone_id, config=bb_cfg, cache_dir=cache_s)

    up_cfg = UperNetConfig(
        backbone_config=bb_cfg,
        num_labels=len(CLASSES),
        hidden_size=512,
        use_auxiliary_head=False,
        id2label=dict(ID2LABEL),
        label2id=dict(LABEL2ID),
    )
    model = UperNetForSemanticSegmentation(up_cfg)
    model.backbone.load_state_dict(pretrained_bb.state_dict(), strict=True)
    return model


def _load_custom_wrapper(src_path: Path, device: torch.device):
    meta = json.loads((src_path / "wrapper_meta.json").read_text(encoding="utf-8"))
    kind = meta["wrapper"]
    if kind == "eomt_semantic":
        model = EomtSemanticSegmenter(base_model_id=meta["base_model"])
        sd = load_safetensors(str(src_path / "model.safetensors"))
        model.load_state_dict(sd, strict=True)
        return model.to(device)
    if kind == "dinov2_giant_lora":
        model = Dinov2GiantLoRASegmenter(
            base_model_id=meta["base_model"],
            lora_rank=meta.get("lora_rank", 16),
            lora_alpha=meta.get("lora_alpha", 32.0),
            hidden_dim=meta.get("hidden_dim", 512),
        )
        sd = load_safetensors(str(src_path / "trainable_adapter.safetensors"))
        model.load_state_dict(sd, strict=False)
        model = model.to(device)
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            model.cast_frozen_backbone_bf16()
        return model
    if kind == "eva02_clip_lora":
        model = Eva02ClipLoRASegmenter(
            timm_name=meta["timm_name"],
            lora_rank=meta.get("lora_rank", 16),
            lora_alpha=meta.get("lora_alpha", 32.0),
            unfreeze_top_blocks=meta.get("unfreeze_top_blocks", 6),
            hidden_dim=meta.get("hidden_dim", 512),
        )
        sd = load_safetensors(str(src_path / "trainable_adapter.safetensors"))
        model.load_state_dict(sd, strict=False)
        return model.to(device)
    raise ValueError(f"Không nhận diện được wrapper: {kind}")


def load_model(source, device, revision=None):
    """Load SegFormer, UPerNet, EoMT-Large, DINOv2-Giant-LoRA, EVA-02-CLIP-LoRA, or Ensemble seamlessly."""
    src_str = str(source)
    src_path = Path(src_str)
    if not src_path.is_dir():
        alt_path = resolve_path(src_str)
        if alt_path.is_dir():
            src_path = alt_path

    if src_path.is_dir():
        ens_file = src_path / "ensemble.json"
        if ens_file.is_file():
            spec = json.loads(ens_file.read_text(encoding="utf-8"))
            return EnsembleSegmenter(spec["members"], device).eval()
        if (src_path / "wrapper_meta.json").is_file():
            return _load_custom_wrapper(src_path, device)
        model = AutoModelForSemanticSegmentation.from_pretrained(str(src_path), local_files_only=True)
        model.config.id2label = dict(ID2LABEL)
        model.config.label2id = dict(LABEL2ID)
        return model.to(device)

    if src_str in ("eomt-large-cityscapes", "tue-mps/cityscapes_semantic_eomt_large_1024"):
        return EomtSemanticSegmenter("tue-mps/cityscapes_semantic_eomt_large_1024").to(device)

    if src_str in ("dinov2-giant-lora", "facebook/dinov2-with-registers-giant"):
        model = Dinov2GiantLoRASegmenter("facebook/dinov2-with-registers-giant").to(device)
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            model.cast_frozen_backbone_bf16()
        return model

    if src_str in ("eva02-clip-large-lora", "timm/eva02_large_patch14_448.mim_m38m_ft_in22k_in1k"):
        return Eva02ClipLoRASegmenter("eva02_large_patch14_448.mim_m38m_ft_in22k_in1k").to(device)

    if src_str in ("dinov2-upernet-large", "facebook/dinov2-large"):
        model = _build_dinov2_upernet("facebook/dinov2-large")
        return model.to(device)

    kwargs = {"cache_dir": str(CACHE_DIR)}
    if revision:
        kwargs["revision"] = revision

    try:
        hf_cfg = AutoConfig.from_pretrained(src_str, local_files_only=True, **kwargs)
    except OSError:
        hf_cfg = AutoConfig.from_pretrained(src_str, **kwargs)

    extra = {}
    if getattr(hf_cfg, "num_labels", len(CLASSES)) != len(CLASSES):
        extra = {
            "num_labels": len(CLASSES),
            "id2label": dict(ID2LABEL),
            "label2id": dict(LABEL2ID),
            "ignore_mismatched_sizes": True,
        }

    try:
        model = AutoModelForSemanticSegmentation.from_pretrained(src_str, local_files_only=True, **kwargs, **extra)
    except OSError:
        model = AutoModelForSemanticSegmentation.from_pretrained(src_str, **kwargs, **extra)

    model.config.id2label = dict(ID2LABEL)
    model.config.label2id = dict(LABEL2ID)
    return model.to(device)


def save_model(model, directory):
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(out))
    return out


def _forward_logits(model, image, size_hw, device):
    x = image_to_tensor(image, size_hw).unsqueeze(0).to(device)
    x = align_pixel_values(model, x)
    if device.type == "cuda":
        amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        with torch.amp.autocast("cuda", dtype=amp_dt):
            logits = model(pixel_values=x).logits
    else:
        logits = model(pixel_values=x).logits
    return logits.float()


def _round_hw(h: float, w: float, div: int = 32, max_h: int = 832, max_w: int = 1472):
    nh = min(max_h, max(div * 8, int(round(h / div)) * div))
    nw = min(max_w, max(div * 8, int(round(w / div)) * div))
    return (nh, nw)


def upward_tta_size(input_size):
    """Return ~1.18x upward resolution (multiples of 32, capped safely at 832x1472) for Adaptive MS-TTA."""
    h0, w0 = input_size
    return _round_hw(h0 * 1.18, w0 * 1.18, div=32, max_h=832, max_w=1472)


def adaptive_ms_tta_scales(image, input_size):
    """Adaptive Multi-Scale TTA: 3 scales (0.85x, 1.0x, 1.18x) on Day/Dusk; 1.0x Flip-only on dark Night (luma < 65)."""
    luma = float(np.asarray(image.resize((128, 72)), dtype=np.float32).mean())
    base = tuple(input_size)
    if luma < 65.0:
        return [base]
    h0, w0 = base
    down = _round_hw(h0 * 0.85, w0 * 0.85, div=32, max_h=h0, max_w=w0)
    up = upward_tta_size(base)
    scales = []
    for s in (down, base, up):
        if s not in scales:
            scales.append(s)
    return scales


@torch.inference_mode()
def predict_mask(model, image, input_size, device, tta=False, ms_tta=False):
    """Predict full-resolution 19-class mask (supports single-pass, Flip-TTA, and Adaptive Multi-Scale TTA)."""
    target_hw = (image.height, image.width)
    if not tta and not ms_tta:
        logits = _forward_logits(model, image, input_size, device)
        upsampled = F.interpolate(logits, size=target_hw, mode="bilinear", align_corners=False)
        return upsampled.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)

    scales = adaptive_ms_tta_scales(image, input_size) if ms_tta else [tuple(input_size)]
    flipped_img = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    acc_probs = None
    for sz in scales:
        l1 = _forward_logits(model, image, sz, device)
        p1 = F.softmax(F.interpolate(l1, size=target_hw, mode="bilinear", align_corners=False), dim=1)
        l2 = _forward_logits(model, flipped_img, sz, device)
        p2 = torch.flip(
            F.softmax(F.interpolate(l2, size=target_hw, mode="bilinear", align_corners=False), dim=1),
            dims=[3],
        )
        step_p = 0.5 * (p1 + p2)
        acc_probs = step_p if acc_probs is None else (acc_probs + step_p)

    return acc_probs.argmax(dim=1)[0].cpu().numpy().astype(np.uint8)
