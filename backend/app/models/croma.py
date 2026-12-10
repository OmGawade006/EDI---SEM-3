"""CROMA (Contrastive Radar-Optical Masked Autoencoders) model code and input preprocessing.

Vendored from the official repository https://github.com/antofuller/CROMA (``use_croma.py``),
MIT License, Copyright (c) 2023 Anthony Fuller. Full licence text: ``app/models/CROMA_LICENSE``.
Paper: Fuller, Millard, Green, "CROMA: Remote Sensing Representations with Contrastive
Radar-Optical Masked Autoencoders", NeurIPS 2023.

Modifications relative to the official file (architecture, parameter names and shapes are unchanged,
so the official ``CROMA_*.pt`` checkpoints load with identical keys):

* ``einops.rearrange`` replaced by the equivalent ``reshape``/``permute`` (no extra dependency);
  ``tests/test_models_croma.py`` checks equivalence against einops when it is installed.
* Weights are loaded with ``torch.load(..., weights_only=True)`` from ``load_croma`` instead of inside
  ``__init__`` (so random-weight models can be built for tests) and once per file instead of once per
  sub-module.
* ``modality='unimodal'`` (extension): both unimodal encoders + GAP FFNs, no joint cross encoder
  (not needed for retrieval embeddings, saves ~25% of the parameters).
* Typed API on top: ``load_croma``, ``CromaEmbedder.encode_s1 / encode_s2``, and the preprocessing
  functions ``preprocess_s1`` / ``preprocess_s2``.

Input contract (what the official code and README specify)
----------------------------------------------------------
* Image size 120x120 (``image_resolution`` must be a multiple of 8; patch size is 8).
  README line 25: "Sentinel-1 must be 2 channels and Sentinel-2 must be 12 channels (remove the
  cirrus band if necessary)". ``use_croma.py`` lines 48-49: ``s1_channels = 2``, ``s2_channels = 12``.
* Channel order. The README does not list band names; "remove the cirrus band" means the standard
  Sentinel-2 L1C/L2A order with B10 dropped: B01, B02, B03, B04, B05, B06, B07, B08, B8A, B09, B11,
  B12 (this is also the band list torchgeo publishes for its CROMA weights). Sentinel-1: VV, VH.
  This is the same order as ``app.data.paths.S2_BANDS_ALL``.
* Normalisation. README lines 37-59 (``normalize``, "taken from SatMAE and SeCo"): per channel, with
  ``min = mean - 2*std`` and ``max = mean + 2*std``: ``img = clip((x - min) / (max - min), 0, 1)``
  (8-bit variant: scaled to 0..255, clipped, cast to uint8, then ``/255`` before the model, README
  lines 46-48 and 65-67; the float path on lines 50-53 skips the quantisation).
  The README computes mean/std over the *batch* it is given. For retrieval that would make a query's
  embedding depend on which other patches share its batch, so we apply the SAME formula with fixed
  per-channel statistics computed once on the TRAIN split (``norm_stats.json``): this is a documented
  deviation (see DECISIONS.md), and the float (non-quantised) path is used.
* Outputs used here: ``SAR_GAP`` and ``optical_GAP`` (README lines 72-76), each (B, 768) for base
  (``encoder_dim = 768`` for 'base', ``use_croma.py`` lines 34-38).
"""

from __future__ import annotations

import itertools
import math
import warnings
from pathlib import Path
from typing import Mapping, Sequence

import numpy as np
import torch
from torch import einsum, nn

# --------------------------------------------------------------------------------------------
# Input specification
# --------------------------------------------------------------------------------------------
CROMA_S1_BANDS: tuple[str, ...] = ("VV", "VH")
CROMA_S2_BANDS: tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12",
)
EMBED_DIM = {"base": 768, "large": 1024}
IMAGE_SIZE = 120


# --------------------------------------------------------------------------------------------
# Official architecture (vendored; see module docstring for the modifications)
# --------------------------------------------------------------------------------------------
def _to_patches(imgs: torch.Tensor, patch: int) -> torch.Tensor:
    """einops 'b c (h i) (w j) -> b (h w) (c i j)' with i = j = patch."""
    b, c, hh, ww = imgs.shape
    h, w = hh // patch, ww // patch
    x = imgs.reshape(b, c, h, patch, w, patch).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(b, h * w, c * patch * patch)


def _split_heads(t: torch.Tensor, heads: int) -> torch.Tensor:
    """einops 'b n (h d) -> b h n d'."""
    b, n, hd = t.shape
    return t.reshape(b, n, heads, hd // heads).permute(0, 2, 1, 3)


def _merge_heads(t: torch.Tensor) -> torch.Tensor:
    """einops 'b h n d -> b n (h d)'."""
    b, h, n, d = t.shape
    return t.permute(0, 2, 1, 3).reshape(b, n, h * d)


def get_2dalibi(num_heads: int, num_patches: int) -> torch.Tensor:
    # inspired by: https://github.com/ofirpress/attention_with_linear_biases
    points = list(itertools.product(range(int(math.sqrt(num_patches))), range(int(math.sqrt(num_patches)))))

    def get_slopes(n):
        def get_slopes_power_of_2(n):
            start = 2 ** (-2 ** -(math.log2(n) - 3))
            ratio = start
            return [start * ratio ** i for i in range(n)]

        if math.log2(n).is_integer():
            return get_slopes_power_of_2(n)
        closest_power_of_2 = 2 ** math.floor(math.log2(n))
        return get_slopes_power_of_2(closest_power_of_2) + get_slopes(2 * closest_power_of_2)[0::2][
            : n - closest_power_of_2]

    slopes = torch.Tensor(get_slopes(num_heads)).unsqueeze(1)
    idxs = []
    for p1 in points:
        for p2 in points:
            dist = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
            idxs.append(dist * slopes * -1)
    all_bias = torch.cat(idxs, dim=1)
    return all_bias.view(1, num_heads, num_patches, num_patches)


class FFN(nn.Module):
    def __init__(self, dim, mult=4, dropout=0.0):
        super().__init__()
        inner_dim = int(dim * mult)
        self.net = nn.Sequential(
            nn.Linear(dim, inner_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(inner_dim, dim),
        )
        self.input_norm = nn.LayerNorm(dim)

    def forward(self, x):
        return self.net(self.input_norm(x))


class Attention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        assert dim % num_heads == 0, "dim must be evenly divisible by num_heads"
        dim_head = int(dim / num_heads)
        self.scale = dim_head ** -0.5
        self.to_qkv = nn.Linear(dim, dim * 3, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, relative_position_bias):
        x = self.input_norm(x)
        q, k, v = self.to_qkv(x).chunk(3, dim=-1)
        q, k, v = (_split_heads(t, self.num_heads) for t in (q, k, v))
        attention_scores = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
        attention_scores = attention_scores + relative_position_bias
        attn = self.dropout(attention_scores.softmax(dim=-1))
        out = _merge_heads(einsum("b h i j, b h j d -> b h i d", attn, v))
        return self.to_out(out)


class CrossAttention(nn.Module):
    def __init__(self, dim, num_heads=8, dropout=0.0):
        super().__init__()
        self.num_heads = num_heads
        assert dim % num_heads == 0, "dim must be evenly divisible by num_heads"
        dim_head = int(dim / num_heads)
        self.scale = dim_head ** -0.5
        self.to_q = nn.Linear(dim, dim, bias=False)
        self.to_k = nn.Linear(dim, dim, bias=False)
        self.to_v = nn.Linear(dim, dim, bias=False)
        self.to_out = nn.Linear(dim, dim)
        self.input_norm = nn.LayerNorm(dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, context, relative_position_bias):
        x = self.input_norm(x)
        context = self.input_norm(context)
        q, k, v = self.to_q(x), self.to_k(context), self.to_v(context)
        q, k, v = (_split_heads(t, self.num_heads) for t in (q, k, v))
        attention_scores = einsum("b h i d, b h j d -> b h i j", q, k) * self.scale
        attention_scores = attention_scores + relative_position_bias
        attn = self.dropout(attention_scores.softmax(dim=-1))
        out = _merge_heads(einsum("b h i j, b h j d -> b h i d", attn, v))
        return self.to_out(out)


class BaseTransformer(nn.Module):
    def __init__(self, dim, depth, num_heads=8, attn_dropout=0.0, ff_dropout=0.0, ff_mult=4, final_norm=True):
        super().__init__()
        self.final_norm = final_norm
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim=dim, num_heads=num_heads, dropout=attn_dropout),
                FFN(dim=dim, mult=ff_mult, dropout=ff_dropout),
            ]))
        if self.final_norm:
            self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, relative_position_bias=False):
        for self_attn, ffn in self.layers:
            x = self_attn(x, relative_position_bias) + x
            x = ffn(x) + x
        return self.norm_out(x) if self.final_norm else x


class BaseTransformerCrossAttn(nn.Module):
    def __init__(self, dim, depth, num_heads=8, attn_dropout=0.0, ff_dropout=0.0, ff_mult=4):
        super().__init__()
        self.layers = nn.ModuleList([])
        for _ in range(depth):
            self.layers.append(nn.ModuleList([
                Attention(dim=dim, num_heads=num_heads, dropout=attn_dropout),
                CrossAttention(dim=dim, num_heads=num_heads, dropout=attn_dropout),
                FFN(dim=dim, mult=ff_mult, dropout=ff_dropout),
            ]))
        self.norm_out = nn.LayerNorm(dim)

    def forward(self, x, context, relative_position_bias):
        for self_attn, cross_attn, ffn in self.layers:
            x = self_attn(x, relative_position_bias) + x
            x = cross_attn(x, context, relative_position_bias) + x
            x = ffn(x) + x
        return self.norm_out(x)


class ViT(nn.Module):
    def __init__(self, dim, depth, in_channels):
        super().__init__()
        self.depth = depth
        self.in_channels = in_channels
        self.dim = dim
        self.num_heads = 16  # always 16, for base and large models
        self.patch_size = 8  # always 8, for base and large models
        pixels_per_patch = int(self.patch_size * self.patch_size * in_channels)
        self.linear_input = nn.Linear(pixels_per_patch, self.dim)
        self.transformer = BaseTransformer(dim=self.dim, depth=self.depth, num_heads=self.num_heads)

    def forward(self, imgs, attn_bias):
        x = _to_patches(imgs, self.patch_size)  # (bsz, num_patches, channels * patch^2)
        x = self.linear_input(x)
        return self.transformer(x, relative_position_bias=attn_bias)


class PretrainedCROMA(nn.Module):
    """Official CROMA wrapper. Differs from upstream only in weight loading (see module docstring)."""

    def __init__(self, size="base", modality="both", image_resolution=IMAGE_SIZE):
        """``image_resolution`` is the height/width in pixels (CROMA was pretrained at 120).
        ``modality``: 'both' (official; includes the joint cross encoder), 'SAR', 'optical', or
        'unimodal' (extension: both unimodal encoders, no joint encoder)."""
        super().__init__()
        assert size in ("base", "large"), f"size must be either base or large, not {size}"
        assert image_resolution % 8 == 0, f"image_resolution must be a multiple of 8, not {image_resolution}"
        assert modality in ("both", "SAR", "optical", "unimodal"), f"bad modality {modality!r}"

        if size == "base":
            self.encoder_dim, self.encoder_depth = 768, 12
        else:
            self.encoder_dim, self.encoder_depth = 1024, 24
        self.num_heads = 16
        self.patch_size = 8
        self.size = size
        self.modality = modality
        self.num_patches = int((image_resolution / 8) ** 2)
        self.s1_channels = 2  # fixed at 2 SAR backscatter channels
        self.s2_channels = 12  # fixed at 12 multispectral optical channels
        self.register_buffer("attn_bias", get_2dalibi(num_heads=self.num_heads, num_patches=self.num_patches),
                             persistent=False)

        if modality in ("SAR", "both", "unimodal"):
            self.s1_encoder = ViT(dim=self.encoder_dim, depth=int(self.encoder_depth / 2), in_channels=self.s1_channels)
            self.GAP_FFN_s1 = self._gap_ffn()
        if modality in ("optical", "both", "unimodal"):
            self.s2_encoder = ViT(dim=self.encoder_dim, depth=self.encoder_depth, in_channels=self.s2_channels)
            self.GAP_FFN_s2 = self._gap_ffn()
        if modality == "both":
            self.cross_encoder = BaseTransformerCrossAttn(
                dim=self.encoder_dim, depth=int(self.encoder_depth / 2), num_heads=self.num_heads)

    def _gap_ffn(self) -> nn.Sequential:
        d = self.encoder_dim
        return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def load_official_state(self, ckpt: Mapping[str, Mapping[str, torch.Tensor]]) -> None:
        """Load the official checkpoint layout: keys s1_encoder, s1_GAP_FFN, s2_encoder, s2_GAP_FFN,
        joint_encoder (``use_croma.py`` lines 63-64, 77-78, 88)."""
        if hasattr(self, "s1_encoder"):
            self.s1_encoder.load_state_dict(ckpt["s1_encoder"])
            self.GAP_FFN_s1.load_state_dict(ckpt["s1_GAP_FFN"])
        if hasattr(self, "s2_encoder"):
            self.s2_encoder.load_state_dict(ckpt["s2_encoder"])
            self.GAP_FFN_s2.load_state_dict(ckpt["s2_GAP_FFN"])
        if hasattr(self, "cross_encoder"):
            self.cross_encoder.load_state_dict(ckpt["joint_encoder"])

    def official_state(self) -> dict[str, dict[str, torch.Tensor]]:
        """Inverse of ``load_official_state`` (used to save fine-tuned checkpoints in the official layout)."""
        out: dict[str, dict[str, torch.Tensor]] = {}
        if hasattr(self, "s1_encoder"):
            out["s1_encoder"], out["s1_GAP_FFN"] = self.s1_encoder.state_dict(), self.GAP_FFN_s1.state_dict()
        if hasattr(self, "s2_encoder"):
            out["s2_encoder"], out["s2_GAP_FFN"] = self.s2_encoder.state_dict(), self.GAP_FFN_s2.state_dict()
        if hasattr(self, "cross_encoder"):
            out["joint_encoder"] = self.cross_encoder.state_dict()
        return out

    def forward(self, SAR_images=None, optical_images=None):
        return_dict = {}
        if hasattr(self, "s1_encoder"):
            assert SAR_images is not None, f"Modality is set to {self.modality}, but SAR_images are None"
            enc = self.s1_encoder(imgs=SAR_images, attn_bias=self.attn_bias.to(SAR_images.device))
            return_dict["SAR_encodings"] = enc
            return_dict["SAR_GAP"] = self.GAP_FFN_s1(enc.mean(dim=1))
        if hasattr(self, "s2_encoder"):
            assert optical_images is not None, f"Modality is set to {self.modality}, but optical_images are None"
            enc = self.s2_encoder(imgs=optical_images, attn_bias=self.attn_bias.to(optical_images.device))
            return_dict["optical_encodings"] = enc
            return_dict["optical_GAP"] = self.GAP_FFN_s2(enc.mean(dim=1))
        if self.modality == "both":
            joint = self.cross_encoder(x=return_dict["SAR_encodings"], context=return_dict["optical_encodings"],
                                       relative_position_bias=self.attn_bias.to(optical_images.device))
            return_dict["joint_encodings"] = joint
            return_dict["joint_GAP"] = joint.mean(dim=1)
        return return_dict


# --------------------------------------------------------------------------------------------
# Typed API for this project
# --------------------------------------------------------------------------------------------
class CromaEmbedder(nn.Module):
    """Frozen/fine-tunable pooled-embedding interface over the unimodal CROMA encoders.

    ``encode_s1`` takes preprocessed S1 (B, 2, H, W) in [0, 1]; ``encode_s2`` preprocessed S2
    (B, 12, H, W) in [0, 1] (see ``preprocess_s1`` / ``preprocess_s2``). Both return (B, 768) for base.
    """

    def __init__(self, model: PretrainedCROMA):
        super().__init__()
        self.model = model
        self.dim = model.encoder_dim

    def encode_s1(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.model.s1_encoder(imgs=x, attn_bias=self.model.attn_bias.to(x.device))
        return self.model.GAP_FFN_s1(enc.mean(dim=1))

    def encode_s2(self, x: torch.Tensor) -> torch.Tensor:
        enc = self.model.s2_encoder(imgs=x, attn_bias=self.model.attn_bias.to(x.device))
        return self.model.GAP_FFN_s2(enc.mean(dim=1))


def _extract_official_layout(obj: Mapping) -> Mapping | None:
    """Return a mapping in the official layout from a loaded checkpoint, or None if not recognised."""
    if "s1_encoder" in obj and "s2_encoder" in obj:
        return obj
    for key in ("model", "state_dict", "croma"):
        inner = obj.get(key) if hasattr(obj, "get") else None
        if isinstance(inner, Mapping):
            found = _extract_official_layout(inner)
            if found is not None:
                return found
    return None


def load_croma(
    size: str = "base",
    weights_path: str | Path | None = None,
    device: str | torch.device = "cpu",
    modality: str = "unimodal",
) -> CromaEmbedder:
    """Build CROMA and (optionally) load weights; returns an eval-mode ``CromaEmbedder``.

    ``weights_path=None`` gives a randomly initialised model (tests only: it is NOT pretrained).
    The checkpoint may be the official ``CROMA_<size>.pt`` layout, or a fine-tuned checkpoint saved
    in the same layout (optionally nested under 'model' / 'state_dict'), or a flat full-module
    ``state_dict`` of ``PretrainedCROMA`` (keys such as ``s1_encoder.linear_input.weight``).
    Loading uses ``weights_only=True`` (the file is never unpickled as code).
    """
    model = PretrainedCROMA(size=size, modality=modality, image_resolution=IMAGE_SIZE)
    if weights_path is not None:
        path = Path(weights_path)
        if size == "base" and "large" in path.name.lower():
            warnings.warn(f"size=base but weights file name is {path.name!r}")
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        layout = _extract_official_layout(ckpt)
        if layout is not None:
            model.load_official_state(layout)
        else:
            flat = ckpt.get("state_dict", ckpt) if isinstance(ckpt, Mapping) else ckpt
            missing, unexpected = model.load_state_dict(flat, strict=False)
            real_missing = [k for k in missing if not k.startswith("cross_encoder")]
            if real_missing or unexpected:
                raise ValueError(f"checkpoint does not match CROMA-{size}: missing={real_missing[:5]} "
                                 f"unexpected={list(unexpected)[:5]}")
    embedder = CromaEmbedder(model).to(device)
    embedder.eval()
    for p in embedder.parameters():
        p.requires_grad_(False)
    return embedder


# --------------------------------------------------------------------------------------------
# Preprocessing (numpy in, float32 torch out)
# --------------------------------------------------------------------------------------------
def croma_norm_params(mean: Sequence[float], std: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """README ``normalize``: min = mean - 2 std, max = mean + 2 std. Returns (lo, hi) float32 arrays (C,)."""
    mean_a, std_a = np.asarray(mean, dtype=np.float64), np.asarray(std, dtype=np.float64)
    std_a = np.maximum(std_a, 1e-6)
    return (mean_a - 2 * std_a).astype(np.float32), (mean_a + 2 * std_a).astype(np.float32)


def _normalize(x: np.ndarray, mean: Sequence[float], std: Sequence[float], channels: int, name: str) -> torch.Tensor:
    arr = np.asarray(x, dtype=np.float32)
    if arr.ndim == 3:
        arr = arr[None]
    if arr.ndim != 4 or arr.shape[1] != channels:
        raise ValueError(f"{name}: expected (B, {channels}, H, W), got {tuple(np.asarray(x).shape)}")
    if len(mean) != channels or len(std) != channels:
        raise ValueError(f"{name}: need {channels} mean/std values")
    lo, hi = croma_norm_params(mean, std)
    lo, hi = lo.reshape(1, -1, 1, 1), hi.reshape(1, -1, 1, 1)
    out = np.clip((arr - lo) / (hi - lo), 0.0, 1.0)  # README lines 51-52 (float path)
    return torch.from_numpy(np.ascontiguousarray(out, dtype=np.float32))


def preprocess_s1(x: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """S1 (B, 2, H, W) or (2, H, W) in dB, channel order (VV, VH) -> float32 tensor in [0, 1]."""
    return _normalize(x, mean, std, 2, "s1")


def preprocess_s2(x: np.ndarray, mean: Sequence[float], std: Sequence[float]) -> torch.Tensor:
    """S2 (B, 12, H, W) or (12, H, W), raw uint16 reflectance*10000, channel order ``CROMA_S2_BANDS``
    (B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12) -> float32 tensor in [0, 1]."""
    return _normalize(x, mean, std, 12, "s2")
