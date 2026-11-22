"""Per-band normalisation statistics (computed on the TRAIN split only) with apply / inverse."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np


@dataclass
class BandStats:
    """Per-band stats; arrays have shape (C,)."""

    names: list[str]
    mean: np.ndarray
    std: np.ndarray
    p2: np.ndarray
    p98: np.ndarray
    n_patches: int
    n_pixels_sampled: int

    def to_dict(self) -> dict:
        return {
            "bands": self.names,
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "p2": self.p2.tolist(),
            "p98": self.p98.tolist(),
            "n_patches": self.n_patches,
            "n_pixels_sampled": self.n_pixels_sampled,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "BandStats":
        return cls(
            names=list(d["bands"]),
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
            p2=np.asarray(d["p2"], dtype=np.float64),
            p98=np.asarray(d["p98"], dtype=np.float64),
            n_patches=int(d["n_patches"]),
            n_pixels_sampled=int(d["n_pixels_sampled"]),
        )

    def _shape(self, x: np.ndarray) -> tuple[int, ...]:
        """Broadcast shape so stats align with the channel axis (axis -3 for (...,C,H,W))."""
        return (-1, 1, 1) if x.ndim >= 3 else (-1,)

    def apply(self, x: np.ndarray) -> np.ndarray:
        """(x - mean) / std, float32. Channel axis is -3 for image tensors, -1 for 1-D vectors."""
        s = self._shape(x)
        return ((x.astype(np.float32) - self.mean.reshape(s)) / np.maximum(self.std.reshape(s), 1e-6)).astype(np.float32)

    def inverse(self, z: np.ndarray) -> np.ndarray:
        s = self._shape(z)
        return (z.astype(np.float32) * np.maximum(self.std.reshape(s), 1e-6) + self.mean.reshape(s)).astype(np.float32)


def compute_band_stats(
    arr: np.ndarray,
    rows: Sequence[int],
    names: Sequence[str],
    pixels_per_patch_band: int = 2048,
    seed: int = 42,
) -> BandStats:
    """Stats over ``arr[rows]`` where arr is (N, C, H, W) (memmap ok). Mean/std are exact (float64
    streaming sums); percentiles use a seeded random pixel subsample per patch and band."""
    rows = list(rows)
    if not rows:
        raise ValueError("no rows to compute statistics from")
    c = arr.shape[1]
    if c != len(names):
        raise ValueError("names length does not match channel count")
    rng = np.random.default_rng(seed)
    s1 = np.zeros(c, dtype=np.float64)
    s2 = np.zeros(c, dtype=np.float64)
    count = 0
    samples: list[np.ndarray] = []
    for r in rows:
        patch = np.asarray(arr[r], dtype=np.float64).reshape(c, -1)
        s1 += patch.sum(axis=1)
        s2 += (patch ** 2).sum(axis=1)
        count += patch.shape[1]
        idx = rng.integers(0, patch.shape[1], size=min(pixels_per_patch_band, patch.shape[1]))
        samples.append(patch[:, idx])
    mean = s1 / count
    std = np.sqrt(np.maximum(s2 / count - mean ** 2, 0.0))
    pool = np.concatenate(samples, axis=1)
    p2, p98 = np.percentile(pool, [2, 98], axis=1)
    return BandStats(list(names), mean, std, p2, p98, len(rows), int(pool.shape[1]))


def save_stats(path: str | Path, stats_by_modality: dict[str, BandStats], meta: dict | None = None) -> None:
    payload = {"modalities": {k: v.to_dict() for k, v in stats_by_modality.items()}, **(meta or {})}
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(payload, indent=2), encoding="utf-8")


def load_stats(path: str | Path) -> dict[str, BandStats]:
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return {k: BandStats.from_dict(v) for k, v in data["modalities"].items()}
