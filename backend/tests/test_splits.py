import numpy as np

from app.data.geo import haversine_km
from app.data.splits import (
    DEFAULT_RADIUS_KM, assert_no_leakage, build_groups, grouped_split, min_cross_split_distance_km,
    neighbour_pairs,
)


def _synthetic_points(seed=3):
    """Random cluster centres across latitudes; each cluster gets 1-6 points spaced ~0.8 km (chains
    exceed 1.3 km end to end, so transitive grouping matters)."""
    rng = np.random.default_rng(seed)
    lat, lon = [], []
    for _ in range(150):
        clat, clon = rng.uniform(-60, 70), rng.uniform(-170, 170)
        for k in range(rng.integers(1, 7)):
            lat.append(clat + k * 0.8 / 111.19 * rng.choice([1, 1, 1, 0.9]))
            lon.append(clon + rng.normal(0, 0.0004))
    return np.array(lat), np.array(lon)


def test_neighbour_pairs_match_brute_force():
    lat, lon = _synthetic_points()
    got = set(neighbour_pairs(lat, lon))
    d = haversine_km(lat[:, None], lon[:, None], lat[None, :], lon[None, :])
    expect = {(i, j) for i in range(len(lat)) for j in range(i + 1, len(lat)) if d[i, j] <= DEFAULT_RADIUS_KM}
    assert got == expect and len(expect) > 20


def test_grouped_split_has_no_cross_split_pair_within_radius():
    lat, lon = _synthetic_points()
    split, gid = grouped_split(lat, lon, seed=42)
    best, close = min_cross_split_distance_km(lat, lon, split)
    assert close == 0 and best > DEFAULT_RADIUS_KM
    assert assert_no_leakage(lat, lon, split) > DEFAULT_RADIUS_KM
    # every group lives entirely in one split
    for g in set(gid):
        assert len({split[i] for i in np.where(gid == g)[0]}) == 1


def test_split_ratios_roughly_80_10_10_and_deterministic():
    lat, lon = _synthetic_points()
    s1, _ = grouped_split(lat, lon, seed=42)
    s2, _ = grouped_split(lat, lon, seed=42)
    assert s1 == s2
    n = len(s1)
    for name, frac in (("train", 0.8), ("val", 0.1), ("test", 0.1)):
        assert abs(s1.count(name) / n - frac) < 0.05


def test_leakage_assertion_fires_on_bad_split():
    import pytest

    lat, lon = np.array([10.0, 10.005]), np.array([20.0, 20.0])  # ~0.55 km apart
    with pytest.raises(AssertionError):
        assert_no_leakage(lat, lon, ["train", "test"])
    assert build_groups(lat, lon).tolist() == [0, 0]
