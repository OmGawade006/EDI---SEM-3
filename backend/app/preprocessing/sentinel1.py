"""Sentinel-1 loading: VV/VH GeoTIFFs -> float32 (2, 120, 120), clipped dB."""

from __future__ import annotations

import os

import numpy as np
import tifffile

from app.core.errors import AppError, MissingBandError
from app.data.paths import PATCH_SIZE_PX, S1_POLARISATIONS, s1_pol_path

# Physical clipping ranges (dB-like backscatter), SPEC section 2.
CLIP_RANGE_DB: dict[str, tuple[float, float]] = {"VV": (-25.0, 0.0), "VH": (-32.5, 0.0)}


def read_s1_pol(dataset_root: str | os.PathLike[str], patch_id_s1: str, pol: str, clip: bool = True) -> np.ndarray:
    """One polarisation as float32 (120, 120). NaN/inf become the lower clip bound."""
    path = s1_pol_path(dataset_root, patch_id_s1, pol)
    if not path.is_file():
        raise MissingBandError(patch_id_s1, pol)
    arr = np.asarray(tifffile.imread(path), dtype=np.float32)
    if arr.shape != (PATCH_SIZE_PX, PATCH_SIZE_PX):
        raise AppError("BAD_RASTER_SHAPE", f"{path.name}: expected {(PATCH_SIZE_PX,)*2}, got {arr.shape}",
                       status=500, detail={"patch_id": patch_id_s1, "band": pol})
    lo, hi = CLIP_RANGE_DB[pol]
    arr = np.nan_to_num(arr, nan=lo, posinf=hi, neginf=lo)
    return np.clip(arr, lo, hi) if clip else arr


def load_s1(dataset_root: str | os.PathLike[str], patch_id_s1: str, clip: bool = True) -> np.ndarray:
    """Stack [VV, VH] -> float32 (2, 120, 120). VV clipped to [-25, 0], VH to [-32.5, 0] dB."""
    return np.stack([read_s1_pol(dataset_root, patch_id_s1, p, clip) for p in S1_POLARISATIONS]).astype(np.float32)
