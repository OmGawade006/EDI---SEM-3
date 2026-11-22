"""Quick-look PIL images for patches (percentile-stretched).

S2: rgb (B04,B03,B02), falsecolor (B08,B04,B03). S1: vv, vh (greyscale), composite (R=VV, G=VH, B=VV-VH).
All functions take a patch row (needs ``patch_id`` / ``patch_id_s1``) plus ``Settings`` and return a
square ``PIL.Image``. Raise ``MissingBandError`` when a needed band is absent (e.g. B03 of one patch).
"""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from PIL import Image

from app.core.config import Settings
from app.core.errors import AppError
from app.preprocessing.sentinel1 import read_s1_pol
from app.preprocessing.sentinel2 import read_s2_band

VALID_VARIANTS: dict[str, tuple[str, ...]] = {
    "s2": ("rgb", "falsecolor"),
    "s1": ("vv", "vh", "composite"),
}
VALID_SIZES = (128, 256, 512)


def percentile_stretch(a: np.ndarray, lo: float = 2.0, hi: float = 98.0) -> np.ndarray:
    """Linear 2-98 percentile stretch to float32 [0, 1]; a constant image maps to 0."""
    a = np.asarray(a, dtype=np.float32)
    p_lo, p_hi = np.percentile(a, [lo, hi])
    if p_hi - p_lo < 1e-9:
        return np.zeros_like(a)
    return np.clip((a - p_lo) / (p_hi - p_lo), 0.0, 1.0)


def _to_image(channels: list[np.ndarray], size: int) -> Image.Image:
    arr = (np.stack([percentile_stretch(c) for c in channels], axis=-1) * 255.0 + 0.5).astype(np.uint8)
    img = Image.fromarray(arr[..., 0], "L") if arr.shape[-1] == 1 else Image.fromarray(arr, "RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    return img


def s2_rgb(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    pid = row["patch_id"]
    return _to_image([read_s2_band(settings.dataset_root, pid, b) for b in ("B04", "B03", "B02")], size)


def s2_falsecolor(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    pid = row["patch_id"]
    return _to_image([read_s2_band(settings.dataset_root, pid, b) for b in ("B08", "B04", "B03")], size)


def s1_vv(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    return _to_image([read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VV")], size)


def s1_vh(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    return _to_image([read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VH")], size)


def s1_composite(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    vv = read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VV")
    vh = read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VH")
    return _to_image([vv, vh, vv - vh], size)  # VV-VH in dB == log ratio


_RENDERERS = {
    ("s2", "rgb"): s2_rgb,
    ("s2", "falsecolor"): s2_falsecolor,
    ("s1", "vv"): s1_vv,
    ("s1", "vh"): s1_vh,
    ("s1", "composite"): s1_composite,
}


def render_preview(
    row: Mapping[str, Any], settings: Settings, modality: str, variant: str, size: int = 256
) -> Image.Image:
    """Dispatch to the right renderer; unknown modality/variant/size raise AppError(422)."""
    fn = _RENDERERS.get((modality, variant))
    if fn is None:
        raise AppError("INVALID_PREVIEW", f"Variant {variant!r} is not valid for modality {modality!r}.",
                       status=422, detail={"valid": {k: list(v) for k, v in VALID_VARIANTS.items()}})
    if size not in VALID_SIZES:
        raise AppError("INVALID_PREVIEW", f"size must be one of {list(VALID_SIZES)}.", status=422)
    if settings.dataset_root is None:
        raise AppError("DATASET_UNAVAILABLE", "Dataset root is not configured.", status=503)
    return fn(row, settings, size)
