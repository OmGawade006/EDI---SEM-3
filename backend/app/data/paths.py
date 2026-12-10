"""Resolve dataset file paths for a patch.

Rules (SPEC section 1):
* S1 files are read ONLY directly inside ``sentinel-1/<patch_id_s1>/``. Two S1 folders contain a
  nested duplicate sub-folder; it is never traversed.
* S2 bands live in ``sentinel-2/<patch_id>/<patch_id>_<BAND>.tif``.
* Patch ids are validated so a client-supplied id can never escape the dataset root.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

from app.core.errors import AppError

S2_BANDS_ALL: tuple[str, ...] = (
    "B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12",
)
# Bands fed to models (B01/B09 are atmospheric 60 m bands; no B10 in L2A).
S2_BANDS_USED: tuple[str, ...] = (
    "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B11", "B12",
)
S2_NATIVE_SIZE: dict[str, int] = {
    **{b: 120 for b in ("B02", "B03", "B04", "B08")},  # 10 m
    **{b: 60 for b in ("B05", "B06", "B07", "B8A", "B11", "B12")},  # 20 m
    **{b: 20 for b in ("B01", "B09")},  # 60 m
}
S1_POLARISATIONS: tuple[str, ...] = ("VV", "VH")
PATCH_SIZE_PX = 120

_SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]*$")


def validate_patch_id(patch_id: str) -> str:
    """Return ``patch_id`` unchanged if it is a plain identifier, else raise ``AppError``."""
    if not isinstance(patch_id, str) or ".." in patch_id or not _SAFE_ID.match(patch_id):
        raise AppError("INVALID_PATCH_ID", "Malformed patch id.", status=422)
    return patch_id


def _root(dataset_root: str | os.PathLike[str]) -> Path:
    return Path(dataset_root)


# ---- Sentinel-2 -------------------------------------------------------------
def s2_patch_dir(dataset_root: str | os.PathLike[str], patch_id: str) -> Path:
    return _root(dataset_root) / "sentinel-2" / validate_patch_id(patch_id)


def s2_band_path(dataset_root: str | os.PathLike[str], patch_id: str, band: str) -> Path:
    if band not in S2_BANDS_ALL:
        raise AppError("INVALID_BAND", f"Unknown Sentinel-2 band {band!r}.", status=422)
    return s2_patch_dir(dataset_root, patch_id) / f"{patch_id}_{band}.tif"


def s2_labels_path(dataset_root: str | os.PathLike[str], patch_id: str) -> Path:
    return s2_patch_dir(dataset_root, patch_id) / f"{patch_id}_labels_metadata.json"


# ---- Sentinel-1 -------------------------------------------------------------
def s1_patch_dir(dataset_root: str | os.PathLike[str], patch_id_s1: str) -> Path:
    return _root(dataset_root) / "sentinel-1" / validate_patch_id(patch_id_s1)


def s1_pol_path(dataset_root: str | os.PathLike[str], patch_id_s1: str, pol: str) -> Path:
    if pol not in S1_POLARISATIONS:
        raise AppError("INVALID_BAND", f"Unknown Sentinel-1 polarisation {pol!r}.", status=422)
    return s1_patch_dir(dataset_root, patch_id_s1) / f"{patch_id_s1}_{pol}.tif"


def s1_labels_path(dataset_root: str | os.PathLike[str], patch_id_s1: str) -> Path:
    return s1_patch_dir(dataset_root, patch_id_s1) / f"{patch_id_s1}_labels_metadata.json"


# ---- directory inspection (single listdir each; direct entries only) --------
def existing_s2_bands(dataset_root: str | os.PathLike[str], patch_id: str) -> list[str]:
    """Bands whose tif is present directly in the patch folder (canonical band order)."""
    d = s2_patch_dir(dataset_root, patch_id)
    try:
        names = set(os.listdir(d))
    except FileNotFoundError:
        return []
    return [b for b in S2_BANDS_ALL if f"{patch_id}_{b}.tif" in names]


def has_nested_s1_duplicate(dataset_root: str | os.PathLike[str], patch_id_s1: str) -> bool:
    """True when the S1 patch folder contains a sub-directory (duplicate nested folder)."""
    d = s1_patch_dir(dataset_root, patch_id_s1)
    try:
        with os.scandir(d) as it:
            return any(e.is_dir() for e in it)
    except FileNotFoundError:
        return False
