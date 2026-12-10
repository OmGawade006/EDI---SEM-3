"""Location-grouped train/val/test split.

Two patches belong to the same group when their centres are <= ``radius_km`` apart (transitively,
union-find). Neighbour search uses a 3-D unit-sphere grid hash (cell edge >= radius), so there is no
latitude distortion and no scipy/sklearn dependency. Whole groups are assigned to a split.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Sequence

import numpy as np

from app.data.geo import EARTH_RADIUS_KM, haversine_km

DEFAULT_RADIUS_KM = 1.3
DEFAULT_RATIOS = {"train": 0.8, "val": 0.1, "test": 0.1}


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))
        self.size = [1] * n

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra == rb:
            return
        if self.size[ra] < self.size[rb]:
            ra, rb = rb, ra
        self.parent[rb] = ra
        self.size[ra] += self.size[rb]


def _unit_xyz_km(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    la, lo = np.radians(lat), np.radians(lon)
    return EARTH_RADIUS_KM * np.stack(
        [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], axis=1
    )


def neighbour_pairs(lat: Sequence[float], lon: Sequence[float], radius_km: float = DEFAULT_RADIUS_KM) -> list[tuple[int, int]]:
    """All index pairs (i<j) whose great-circle distance is <= radius_km (grid hash + exact haversine)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    xyz = _unit_xyz_km(lat, lon)
    cell = radius_km * 1.01  # chord <= arc, so any pair within radius shares/neighbours a cell
    keys = np.floor(xyz / cell).astype(np.int64)
    buckets: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for i, k in enumerate(map(tuple, keys)):
        buckets[k].append(i)
    offsets = [(dx, dy, dz) for dx in (-1, 0, 1) for dy in (-1, 0, 1) for dz in (-1, 0, 1)]
    pairs: list[tuple[int, int]] = []
    for (kx, ky, kz), members in buckets.items():
        cand: list[int] = []
        for dx, dy, dz in offsets:
            cand.extend(buckets.get((kx + dx, ky + dy, kz + dz), ()))
        cand_arr = np.asarray(cand)
        for i in members:
            js = cand_arr[cand_arr > i]
            if js.size == 0:
                continue
            d = haversine_km(lat[i], lon[i], lat[js], lon[js])
            for j in js[d <= radius_km]:
                pairs.append((i, int(j)))
    return pairs


def build_groups(lat: Sequence[float], lon: Sequence[float], radius_km: float = DEFAULT_RADIUS_KM) -> np.ndarray:
    """Group id (0..G-1) per point; points linked by <= radius_km chains share an id."""
    n = len(lat)
    uf = _UnionFind(n)
    for i, j in neighbour_pairs(lat, lon, radius_km):
        uf.union(i, j)
    roots: dict[int, int] = {}
    gid = np.empty(n, dtype=np.int64)
    for i in range(n):
        gid[i] = roots.setdefault(uf.find(i), len(roots))
    return gid


def assign_groups(
    group_ids: np.ndarray,
    ratios: dict[str, float] | None = None,
    seed: int = 42,
) -> list[str]:
    """Greedy whole-group assignment: shuffle groups (seeded), sort by size desc (stable), then give
    each group to the split with the largest remaining deficit relative to its target size."""
    ratios = ratios or DEFAULT_RATIOS
    if abs(sum(ratios.values()) - 1.0) > 1e-9:
        raise ValueError("ratios must sum to 1")
    n = len(group_ids)
    sizes = Counter(group_ids.tolist())
    gids = sorted(sizes)
    rng = np.random.default_rng(seed)
    order = list(rng.permutation(gids))
    order.sort(key=lambda g: -sizes[g])  # stable: ties keep shuffled order
    targets = {s: r * n for s, r in ratios.items()}
    counts = {s: 0 for s in ratios}
    group_split: dict[int, str] = {}
    for g in order:
        best = max(ratios, key=lambda s: (targets[s] - counts[s]) / max(targets[s], 1e-9))
        group_split[int(g)] = best
        counts[best] += sizes[g]
    return [group_split[int(g)] for g in group_ids]


def min_cross_split_distance_km(
    lat: Sequence[float], lon: Sequence[float], split: Sequence[str], chunk: int = 512
) -> tuple[float, int]:
    """Independent brute-force check. Returns (minimum distance between points in different
    splits in km, number of cross-split pairs within DEFAULT_RADIUS_KM)."""
    lat = np.asarray(lat, dtype=np.float64)
    lon = np.asarray(lon, dtype=np.float64)
    sp = np.asarray(split)
    best = math.inf
    close = 0
    for s in range(0, len(lat), chunk):
        e = min(s + chunk, len(lat))
        d = haversine_km(lat[s:e, None], lon[s:e, None], lat[None, :], lon[None, :])
        cross = sp[s:e, None] != sp[None, :]
        dc = np.where(cross, d, np.inf)
        if dc.size:
            best = min(best, float(dc.min()))
            close += int((dc <= DEFAULT_RADIUS_KM).sum())
    return best, close // 2


def assert_no_leakage(
    lat: Sequence[float], lon: Sequence[float], split: Sequence[str], radius_km: float = DEFAULT_RADIUS_KM
) -> float:
    """Raise AssertionError if any cross-split pair is within radius_km; return the min cross distance."""
    best, close = min_cross_split_distance_km(lat, lon, split)
    if best <= radius_km:
        raise AssertionError(
            f"Leakage: {close} cross-split pair(s) within {radius_km} km (min {best:.4f} km)"
        )
    return best


@dataclass
class GroupStats:
    n_patches: int
    n_groups: int
    n_singletons: int
    max_group_size: int
    size_histogram: dict[int, int]


def group_stats(group_ids: np.ndarray) -> GroupStats:
    sizes = Counter(group_ids.tolist())
    hist = Counter(sizes.values())
    return GroupStats(
        n_patches=int(len(group_ids)),
        n_groups=len(sizes),
        n_singletons=int(hist.get(1, 0)),
        max_group_size=int(max(sizes.values())) if sizes else 0,
        size_histogram={int(k): int(v) for k, v in sorted(hist.items())},
    )


def grouped_split(
    lat: Sequence[float],
    lon: Sequence[float],
    ratios: dict[str, float] | None = None,
    seed: int = 42,
    radius_km: float = DEFAULT_RADIUS_KM,
) -> tuple[list[str], np.ndarray]:
    """Full pipeline: groups -> assignment. Returns (split name per point, group id per point)."""
    gid = build_groups(lat, lon, radius_km)
    return assign_groups(gid, ratios, seed), gid
