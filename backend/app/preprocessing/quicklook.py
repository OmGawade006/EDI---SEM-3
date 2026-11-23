"""Quick-look PIL images for patches (fixed display ranges shared by every patch).

S2: rgb (B04,B03,B02), falsecolor (B08,B04,B03). S1: vv, vh (greyscale), composite (R=VV, G=VH, B=VV-VH).
Each channel is mapped with one fixed range for all patches (``DISPLAY_RANGES``), not a per-image
percentile stretch: a per-image stretch blows the sensor noise of uniform scenes (open sea) up to full
contrast, independently per channel, which renders water as coloured static.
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


# Per-channel (low, high) display ranges. S2 values are L2A reflectance x 10,000; S1 values are dB.
_S2_VIS, _S2_NIR = (0.0, 2500.0), (0.0, 4000.0)
_S1_VV, _S1_VH, _S1_RATIO = (-25.0, 0.0), (-32.5, -5.0), (0.0, 15.0)
DISPLAY_RANGES: dict[tuple[str, str], tuple[tuple[float, float], ...]] = {
    ("s2", "rgb"): (_S2_VIS, _S2_VIS, _S2_VIS),
    ("s2", "falsecolor"): (_S2_NIR, _S2_VIS, _S2_VIS),
    ("s1", "vv"): (_S1_VV,),
    ("s1", "vh"): (_S1_VH,),
    ("s1", "composite"): (_S1_VV, _S1_VH, _S1_RATIO),
}
DISPLAY_GAMMA = {"s2": 1.0 / 1.6, "s1": 1.0}  # gamma lifts the dark end of optical reflectance


def fixed_stretch(a: np.ndarray, lo: float, hi: float, gamma: float = 1.0) -> np.ndarray:
    """Map [lo, hi] linearly to float32 [0, 1] (clipped), then apply ``gamma``. NaN maps to 0."""
    x = np.clip((np.asarray(a, dtype=np.float32) - lo) / (hi - lo), 0.0, 1.0)
    x = np.nan_to_num(x, nan=0.0)
    return x if gamma == 1.0 else np.power(x, gamma, dtype=np.float32)


def display_array(channels: list[np.ndarray], modality: str, variant: str) -> np.ndarray:
    """uint8 H x W x C display array for ``channels`` in the band order of (modality, variant)."""
    ranges, gamma = DISPLAY_RANGES[(modality, variant)], DISPLAY_GAMMA[modality]
    stretched = [fixed_stretch(c, lo, hi, gamma) for c, (lo, hi) in zip(channels, ranges, strict=True)]
    return (np.stack(stretched, axis=-1) * 255.0 + 0.5).astype(np.uint8)


def _to_image(channels: list[np.ndarray], size: int, modality: str, variant: str) -> Image.Image:
    arr = display_array(channels, modality, variant)
    img = Image.fromarray(arr[..., 0], "L") if arr.shape[-1] == 1 else Image.fromarray(arr, "RGB")
    if img.size != (size, size):
        img = img.resize((size, size), Image.Resampling.BICUBIC)
    return img


def s2_rgb(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    pid = row["patch_id"]
    return _to_image([read_s2_band(settings.dataset_root, pid, b) for b in ("B04", "B03", "B02")], size, "s2", "rgb")


def s2_falsecolor(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    pid = row["patch_id"]
    return _to_image([read_s2_band(settings.dataset_root, pid, b) for b in ("B08", "B04", "B03")], size, "s2", "falsecolor")


def s1_vv(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    return _to_image([read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VV")], size, "s1", "vv")


def s1_vh(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    return _to_image([read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VH")], size, "s1", "vh")


def s1_composite(row: Mapping[str, Any], settings: Settings, size: int = 256) -> Image.Image:
    vv = read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VV")
    vh = read_s1_pol(settings.dataset_root, row["patch_id_s1"], "VH")
    return _to_image([vv, vh, vv - vh], size, "s1", "composite")  # VV-VH in dB == log ratio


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
