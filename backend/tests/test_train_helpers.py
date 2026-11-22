"""Synthetic feature sets with planted cross-modal structure (shared helpers; contains no tests)."""

from __future__ import annotations

import numpy as np

from app.core.config import Settings
from app.data.catalog import Catalog
from app.data.labels import BEN19
from app.training.data import FeatureSet

SEASONS = ("winter", "spring", "summer", "autumn")


def make_feature_set(n: int = 240, dim: int = 32, seed: int = 0, noise: float = 0.35) -> FeatureSet:
    """``n`` patches in n/2 locations (consecutive patches share a location, ~0.2 km apart).

    Both modalities see the same latent (class prototype + per-patch component) through different linear maps,
    so cross-modal alignment and label prediction are learnable. Patch 0 has no S2 features (like missing-B03),
    patches 1..4 have no labels. Splits are assigned per location (60/20/20)."""
    rng = np.random.default_rng(seed)
    n_loc = n // 2
    loc = np.arange(n) // 2
    lat0 = 40.0 + (np.arange(n_loc) // 20) * 0.5          # locations are >= 0.5 deg apart in lat or lon
    lon0 = 10.0 + (np.arange(n_loc) % 20) * 0.5
    lat = lat0[loc] + (np.arange(n) % 2) * 0.002          # 0.22 km between co-located patches
    lon = lon0[loc]
    protos = rng.normal(size=(len(BEN19), 12))
    y = np.zeros((n, len(BEN19)), dtype=np.float32)
    for i in range(n):
        k = rng.integers(1, 4)
        y[i, rng.choice(len(BEN19), size=k, replace=False)] = 1.0
    latent = y @ protos + rng.normal(size=(n, 12)) * 0.6 + rng.normal(size=(n, 12)) * 0.8
    A1, A2 = rng.normal(size=(12, dim)), rng.normal(size=(12, dim))
    s1 = (latent @ A1 + rng.normal(size=(n, dim)) * noise * 3).astype(np.float32)
    s2 = (latent @ A2 + rng.normal(size=(n, dim)) * noise * 3).astype(np.float32)
    loc_split = np.array(["train"] * int(n_loc * 0.6) + ["val"] * int(n_loc * 0.2))
    loc_split = np.concatenate([loc_split, ["test"] * (n_loc - len(loc_split))])
    split = loc_split[loc]
    has_labels = np.ones(n, dtype=bool)
    has_labels[1:5] = False
    y[~has_labels] = 0
    has_s1 = np.ones(n, dtype=bool)
    has_s2 = np.ones(n, dtype=bool)
    has_s2[0] = False
    return FeatureSet(
        encoder="synth", patch_ids=[f"P{i:04d}" for i in range(n)], s1=s1, s2=s2, has_s1=has_s1, has_s2=has_s2,
        lat=lat, lon=lon, y19=y, has_labels=has_labels, split=split.astype("<U5"),
        season=[SEASONS[i % 4] for i in range(n)], climatezone=(np.arange(n) % 3 + 1).astype(np.int64),
        flags=[["missing_band_B03"] if i == 0 else [] for i in range(n)],
    )


def make_catalog(fs: FeatureSet) -> Catalog:
    """Catalog rows consistent with a FeatureSet (labels None where unlabeled)."""
    rows = []
    for i, pid in enumerate(fs.patch_ids):
        labs = [BEN19[j] for j in np.flatnonzero(fs.y19[i])] if fs.has_labels[i] else None
        rows.append({
            "patch_id": pid, "patch_id_s1": "S1_" + pid, "split_original": None, "split_grouped": str(fs.split[i]),
            "split": str(fs.split[i]), "lat": float(fs.lat[i]), "lon": float(fs.lon[i]),
            "timestamp_s2": "2017-06-01 10:00:00", "timestamp_s1": "2017-06-01 10:00:00",
            "season_s2": 0.5, "season_s1": 0.5, "season": fs.season[i], "climatezone": int(fs.climatezone[i]),
            "labels_43": None, "labels_19": labs, "quality_flags": list(fs.flags[i]),
        })
    return Catalog(rows, "parquet", "grouped_v1")


def fresh_settings(tmp_path) -> Settings:
    return Settings(_env_file=None, dataset_root=None, artifacts_dir=tmp_path / "artifacts")
