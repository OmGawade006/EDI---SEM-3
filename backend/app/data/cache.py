"""Preprocessed-array cache layout (memory-mapped .npy files + an index parquet).

artifacts/cache/
  s1.npy        (N, 2, 120, 120) float16   clipped dB, channels VV, VH
  s2.npy        (N, 10, 120, 120) uint16   bands S2_BANDS_USED, 20 m bands bilinear-upsampled
  index.parquet columns: row, patch_id, patch_id_s1, status
  norm_stats.json   (written by compute_norm_stats)

Row order = meta CSV order, so ``row`` is stable. ``status``: pending | done | s1_only_missing_B03 |
error. Arrays are created once with the full N and filled incrementally (resumable).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from app.data.paths import PATCH_SIZE_PX, S2_BANDS_USED

STATUS_PENDING = "pending"
STATUS_DONE = "done"
STATUS_NO_S2 = "s1_only_missing_B03"
STATUS_ERROR = "error"
USABLE_S1 = (STATUS_DONE, STATUS_NO_S2)
USABLE_S2 = (STATUS_DONE,)


@dataclass(frozen=True)
class CacheLayout:
    root: Path

    @property
    def s1_path(self) -> Path:
        return self.root / "s1.npy"

    @property
    def s2_path(self) -> Path:
        return self.root / "s2.npy"

    @property
    def index_path(self) -> Path:
        return self.root / "index.parquet"

    @property
    def norm_stats_path(self) -> Path:
        return self.root / "norm_stats.json"


def s1_shape(n: int) -> tuple[int, ...]:
    return (n, 2, PATCH_SIZE_PX, PATCH_SIZE_PX)


def s2_shape(n: int) -> tuple[int, ...]:
    return (n, len(S2_BANDS_USED), PATCH_SIZE_PX, PATCH_SIZE_PX)


def open_cache(layout: CacheLayout, patch_ids: list[str], patch_ids_s1: list[str]):
    """Create (or reopen for update) the cache. Returns (s1_memmap, s2_memmap, index_df).

    Raises ValueError if an existing cache does not match the requested patch list."""
    layout.root.mkdir(parents=True, exist_ok=True)
    n = len(patch_ids)
    if layout.index_path.is_file() and layout.s1_path.is_file() and layout.s2_path.is_file():
        index = pd.read_parquet(layout.index_path)
        if list(index["patch_id"]) != list(patch_ids):
            raise ValueError("Existing cache index does not match the current patch list; remove artifacts/cache to rebuild.")
        s1 = np.lib.format.open_memmap(layout.s1_path, mode="r+")
        s2 = np.lib.format.open_memmap(layout.s2_path, mode="r+")
        if s1.shape != s1_shape(n) or s2.shape != s2_shape(n):
            raise ValueError("Existing cache array shapes do not match.")
        return s1, s2, index
    s1 = np.lib.format.open_memmap(layout.s1_path, mode="w+", dtype=np.float16, shape=s1_shape(n))
    s2 = np.lib.format.open_memmap(layout.s2_path, mode="w+", dtype=np.uint16, shape=s2_shape(n))
    index = pd.DataFrame({
        "row": np.arange(n, dtype=np.int64),
        "patch_id": patch_ids,
        "patch_id_s1": patch_ids_s1,
        "status": STATUS_PENDING,
    })
    save_index(layout, index)
    return s1, s2, index


def save_index(layout: CacheLayout, index: pd.DataFrame) -> None:
    tmp = layout.index_path.with_suffix(".tmp")
    index.to_parquet(tmp, index=False)
    tmp.replace(layout.index_path)
