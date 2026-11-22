"""Sentinel-2 loading: band GeoTIFFs -> uint16 (C, 120, 120) with 20 m / 60 m bands upsampled."""

from __future__ import annotations

import os
from typing import Sequence

import numpy as np
import tifffile

from app.core.errors import AppError, MissingBandError
from app.data.paths import PATCH_SIZE_PX, S2_BANDS_USED, S2_NATIVE_SIZE, s2_band_path


def bilinear_resize(a: np.ndarray, out_h: int, out_w: int) -> np.ndarray:
    """Bilinear resize of a 2-D array with half-pixel centres (align_corners=False). float32 out."""
    a = np.asarray(a, dtype=np.float32)
    h, w = a.shape
    if (h, w) == (out_h, out_w):
        return a

    def coords(n_in: int, n_out: int):
        src = np.clip((np.arange(n_out, dtype=np.float32) + 0.5) * n_in / n_out - 0.5, 0, n_in - 1)
        i0 = np.floor(src).astype(np.int64)
        i1 = np.minimum(i0 + 1, n_in - 1)
        return i0, i1, (src - i0).astype(np.float32)

    y0, y1, wy = coords(h, out_h)
    x0, x1, wx = coords(w, out_w)
    top = a[y0][:, x0] * (1 - wx) + a[y0][:, x1] * wx
    bot = a[y1][:, x0] * (1 - wx) + a[y1][:, x1] * wx
    return (top * (1 - wy)[:, None] + bot * wy[:, None]).astype(np.float32)


def read_s2_band(
    dataset_root: str | os.PathLike[str], patch_id: str, band: str, out_size: int = PATCH_SIZE_PX
) -> np.ndarray:
    """One band as uint16 (out_size, out_size); coarser bands are bilinearly upsampled."""
    path = s2_band_path(dataset_root, patch_id, band)
    if not path.is_file():
        raise MissingBandError(patch_id, band)
    arr = np.asarray(tifffile.imread(path))
    expected = S2_NATIVE_SIZE[band]
    if arr.shape != (expected, expected):
        raise AppError("BAD_RASTER_SHAPE", f"{path.name}: expected {(expected,)*2}, got {arr.shape}",
                       status=500, detail={"patch_id": patch_id, "band": band})
    if expected != out_size:
        up = bilinear_resize(arr, out_size, out_size)
        return np.clip(np.rint(up), 0, 65535).astype(np.uint16)
    return arr.astype(np.uint16, copy=False)


# CROMA input order: standard Sentinel-2 order with the cirrus band B10 removed (README: "remove the
# cirrus band"). Identical to S2_BANDS_ALL; kept as its own name so the contract is explicit.
S2_BANDS_CROMA: tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12",
)


def load_s2_croma(dataset_root: str | os.PathLike[str], patch_id: str) -> np.ndarray:
    """All 12 bands in CROMA order -> uint16 (12, 120, 120); 20 m and 60 m bands bilinearly upsampled.
    Raises MissingBandError if any band is absent (e.g. B03 of ``S2A_MSIL2A_20170613T101031_12_84``)."""
    return load_s2(dataset_root, patch_id, S2_BANDS_CROMA)


def load_s2(
    dataset_root: str | os.PathLike[str], patch_id: str, bands: Sequence[str] = S2_BANDS_USED
) -> np.ndarray:
    """Stack ``bands`` -> uint16 (len(bands), 120, 120). Raises MissingBandError if any band is absent
    (e.g. B03 of ``S2A_MSIL2A_20170613T101031_12_84``)."""
    return np.stack([read_s2_band(dataset_root, patch_id, b) for b in bands])
