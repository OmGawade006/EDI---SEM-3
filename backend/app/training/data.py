"""Feature-set loading: frozen-encoder features row-aligned with the preprocessing cache + catalog.

``artifacts/features/<encoder>/{s1,s2}.npy`` (float32, N x D) are row-aligned with
``artifacts/cache/index.parquet`` (columns row, patch_id, status). The catalog supplies labels,
lat/lon, flags and the grouped split. Nothing here touches the raw dataset.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from app.core.config import Settings
from app.core.errors import AppError
from app.data.cache import STATUS_DONE, USABLE_S1, CacheLayout
from app.data.catalog import FLAG_MISSING_B03, Catalog
from app.data.labels import BEN19

N_CLASSES = len(BEN19)
SPLITS = ("train", "val", "test")


# ---------------------------------------------------------------- artifact paths
def features_dir(settings: Settings, encoder: str) -> Path:
    return settings.artifacts_dir / "features" / encoder


def runs_dir(settings: Settings) -> Path:
    return settings.artifacts_dir / "runs"


def eval_dir(settings: Settings) -> Path:
    return settings.artifacts_dir / "eval"


def index_root(settings: Settings) -> Path:
    return settings.artifacts_dir / "index"


# ---------------------------------------------------------------- feature set
@dataclass
class FeatureSet:
    """All arrays are row-aligned (length N)."""

    encoder: str
    patch_ids: list[str]
    s1: np.ndarray            # (N, D) float32 (rows without features are unspecified: use has_s1)
    s2: np.ndarray            # (N, D) float32
    has_s1: np.ndarray        # (N,) bool: S1 features usable
    has_s2: np.ndarray        # (N,) bool: S2 features usable (False for missing-B03)
    lat: np.ndarray           # (N,) float64
    lon: np.ndarray           # (N,) float64
    y19: np.ndarray           # (N, 19) float32 multi-hot BEN-19 (zeros where unlabeled)
    has_labels: np.ndarray    # (N,) bool
    split: np.ndarray         # (N,) '<U5': 'train' | 'val' | 'test' | ''
    season: list[str | None] = field(default_factory=list)
    climatezone: np.ndarray | None = None
    flags: list[list[str]] = field(default_factory=list)

    def __post_init__(self) -> None:
        n = len(self.patch_ids)
        for name in ("s1", "s2", "has_s1", "has_s2", "lat", "lon", "y19", "has_labels", "split"):
            if len(getattr(self, name)) != n:
                raise ValueError(f"FeatureSet.{name} has length {len(getattr(self, name))}, expected {n}")

    @property
    def n(self) -> int:
        return len(self.patch_ids)

    @property
    def dim(self) -> int:
        return int(self.s1.shape[1])

    def feats(self, modality: str) -> np.ndarray:
        return self.s1 if modality == "s1" else self.s2

    def has(self, modality: str) -> np.ndarray:
        return self.has_s1 if modality == "s1" else self.has_s2

    def rows(self, split: str, both: bool = False, labels: bool = False) -> np.ndarray:
        """Row indices of ``split`` with usable features (both modalities if ``both``)."""
        m = self.split == split
        m &= (self.has_s1 & self.has_s2) if both else (self.has_s1 | self.has_s2)
        if labels:
            m &= self.has_labels
        return np.flatnonzero(m)

    def row_of(self) -> dict[str, int]:
        return {p: i for i, p in enumerate(self.patch_ids)}


def labels_to_multihot(labels: list[str] | None) -> np.ndarray | None:
    if labels is None:
        return None
    v = np.zeros(N_CLASSES, dtype=np.float32)
    idx = {c: i for i, c in enumerate(BEN19)}
    for lab in labels:
        if lab in idx:
            v[idx[lab]] = 1.0
    return v


def _usable(arr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Rows must be flagged usable by the cache status AND hold finite, non-zero features."""
    finite = np.isfinite(arr).all(axis=1)
    nonzero = np.abs(arr).sum(axis=1) > 0
    return mask & finite & nonzero


def load_feature_set(
    settings: Settings,
    encoder: str,
    catalog: Catalog | None = None,
    split_field: str = "split_grouped",
    mmap: bool = False,
) -> FeatureSet:
    """Load features + catalog columns. Raises AppError if the feature files, cache index or grouped
    split are missing (so callers never silently train/evaluate on a wrong split)."""
    fdir = features_dir(settings, encoder)
    s1_path, s2_path = fdir / "s1.npy", fdir / "s2.npy"
    layout = CacheLayout(settings.cache_dir)
    for p in (s1_path, s2_path, layout.index_path):
        if not p.is_file():
            raise AppError("FEATURES_NOT_BUILT", f"Missing artifact: {p}", status=503, detail={"path": str(p)})
    index = pd.read_parquet(layout.index_path).sort_values("row").reset_index(drop=True)
    s1 = np.load(s1_path, mmap_mode="r" if mmap else None)
    s2 = np.load(s2_path, mmap_mode="r" if mmap else None)
    n = len(index)
    if s1.shape[0] != n or s2.shape[0] != n:
        raise AppError(
            "FEATURES_MISALIGNED",
            f"Feature rows ({s1.shape[0]}, {s2.shape[0]}) do not match cache index rows ({n}).",
            status=500,
        )
    s1 = np.asarray(s1, dtype=np.float32)
    s2 = np.asarray(s2, dtype=np.float32)
    status = index["status"].to_numpy()
    patch_ids = [str(p) for p in index["patch_id"]]

    cat = catalog if catalog is not None else Catalog.load(settings)
    lat = np.zeros(n)
    lon = np.zeros(n)
    y19 = np.zeros((n, N_CLASSES), dtype=np.float32)
    has_labels = np.zeros(n, dtype=bool)
    split = np.full(n, "", dtype="<U5")
    season: list[str | None] = [None] * n
    cz = np.zeros(n, dtype=np.int64)
    flags: list[list[str]] = [[] for _ in range(n)]
    for i, pid in enumerate(patch_ids):
        r: dict[str, Any] | None = cat.get(pid)
        if r is None:
            continue
        lat[i], lon[i] = r["lat"], r["lon"]
        mh = labels_to_multihot(r.get("labels_19"))
        if mh is not None:
            y19[i], has_labels[i] = mh, True
        split[i] = r.get(split_field) or ""
        season[i] = r.get("season")
        cz[i] = int(r["climatezone"])
        flags[i] = list(r.get("quality_flags") or [])
    if not (split != "").any():
        raise AppError(
            "SPLIT_NOT_BUILT",
            f"No patch has a value for catalog field {split_field!r}; build the grouped split first.",
            status=503,
        )
    no_b03 = np.array([FLAG_MISSING_B03 in f for f in flags], dtype=bool)
    has_s1 = _usable(s1, np.isin(status, USABLE_S1))
    has_s2 = _usable(s2, np.isin(status, (STATUS_DONE,)) & ~no_b03)
    return FeatureSet(
        encoder=encoder, patch_ids=patch_ids, s1=s1, s2=s2, has_s1=has_s1, has_s2=has_s2,
        lat=lat, lon=lon, y19=y19, has_labels=has_labels, split=split, season=season,
        climatezone=cz, flags=flags,
    )
