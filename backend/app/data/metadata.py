"""Load the meta CSV, ERA5 CSV and the original (non-grouped) splits."""

from __future__ import annotations

import os
from pathlib import Path

import pandas as pd

from app.core.errors import AppError

META_FILE = "ben-ge-8k_meta.csv"
ERA5_FILE = "ben-ge-8k_era-5.csv"
SPLIT_NAMES: tuple[str, ...] = ("train", "val", "test")
META_COLUMNS = (
    "patch_id", "patch_id_s1", "timestamp_s2", "timestamp_s1",
    "season_s2", "season_s1", "lon", "lat", "climatezone",
)
ERA5_VALUE_COLUMNS = (
    "atmpressure_level", "temperature_s2", "temperature_s1", "wind-u_s2", "wind-u_s1",
    "wind-v_s2", "wind-v_s1", "relhumidity_s2", "relhumidity_s1",
)


def season_from_month(month: int) -> str:
    """Meteorological season of a calendar month: DJF winter, MAM spring, JJA summer, SON autumn.

    ``season_s2`` in the CSV is a symmetric [0,1] sine encoding and cannot be inverted, so the
    season name is derived from the timestamp month instead (SPEC section 4).
    """
    if not 1 <= int(month) <= 12:
        raise ValueError(f"month out of range: {month}")
    m = int(month)
    if m in (12, 1, 2):
        return "winter"
    if m in (3, 4, 5):
        return "spring"
    if m in (6, 7, 8):
        return "summer"
    return "autumn"


def season_from_timestamp(ts: str | pd.Timestamp) -> str:
    return season_from_month(pd.Timestamp(ts).month)


def _require(path: Path) -> Path:
    if not path.is_file():
        raise AppError("DATASET_FILE_MISSING", f"Dataset file not found: {path.name}", status=503,
                       detail={"path": str(path)})
    return path


def load_meta(dataset_root: str | os.PathLike[str]) -> pd.DataFrame:
    """Meta table in file order. Validates columns and id uniqueness."""
    df = pd.read_csv(_require(Path(dataset_root) / META_FILE))
    missing = [c for c in META_COLUMNS if c not in df.columns]
    if missing:
        raise AppError("META_INVALID", f"Meta CSV missing columns: {missing}", status=503)
    if not df["patch_id"].is_unique:
        raise AppError("META_INVALID", "Meta CSV patch_id values are not unique.", status=503)
    return df


def load_era5(dataset_root: str | os.PathLike[str]) -> pd.DataFrame:
    """ERA5 table indexed by patch_id (status: unvalidated, informational only)."""
    df = pd.read_csv(_require(Path(dataset_root) / ERA5_FILE))
    return df.set_index("patch_id", drop=False)


def read_split_file(path: str | os.PathLike[str]) -> list[str]:
    """One patch id per line, no header."""
    with open(path, "r", encoding="utf-8") as fh:
        return [ln.strip() for ln in fh if ln.strip()]


def load_original_splits(dataset_root: str | os.PathLike[str]) -> dict[str, str]:
    """Map patch_id -> 'train'|'val'|'test' from ``splits/ben-ge-8k_<name>.csv``."""
    out: dict[str, str] = {}
    for name in SPLIT_NAMES:
        for pid in read_split_file(_require(Path(dataset_root) / "splits" / f"ben-ge-8k_{name}.csv")):
            out[pid] = name
    return out
