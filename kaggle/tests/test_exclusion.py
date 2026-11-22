from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import benge_exclusion as bx

ROOT = Path(__file__).resolve().parents[2]
BENGE_META = ROOT / "data" / "ben-ge-8k" / "ben-ge-8k_meta.csv"
SPLITS = ROOT / "backend" / "artifacts" / "splits" / "grouped_v1"
REBEN_META = ROOT / "kaggle" / "_research" / "metadata.parquet"


def test_name_helpers():
    assert bx.split_ij("S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57") == (26, 57)
    assert bx.tile_from_reben_patch_id("S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57") == "33UUP"
    assert bx.tile_from_benge_s1("S1B_IW_GRDH_1SDV_20170929T045327_34TCR_64_46") == "34TCR"
    assert bx.utm_epsg("34TCR") == 32634 and bx.utm_epsg("33GUP") == 32733
    assert bx.normalise_time_name("S2B_MSIL2A_20170924T93021_3_17") == "S2B_MSIL2A_20170924T093021_3_17"
    assert bx.normalise_time_name("S2B_MSIL2A_20170924T093021_3_17") == "S2B_MSIL2A_20170924T093021_3_17"


def _synthetic():
    """Two BEN-GE patches in one tile; reBEN has them (other date), a neighbour, a far patch and an unanchored tile."""
    from pyproj import Transformer

    tr = Transformer.from_crs("EPSG:32633", "EPSG:4326", always_xy=True)
    x0, y0 = 500000.0, 5400000.0

    def centre(i, j):
        return tr.transform(x0 + (i + .5) * 1200, y0 - (j + .5) * 1200)

    rows = []
    for pid, (i, j) in {"S2A_MSIL2A_20170613T101031_10_20": (10, 20), "S2A_MSIL2A_20170613T101031_30_20": (30, 20),
                        "S2A_MSIL2A_20170613T101031_50_20": (50, 20)}.items():
        lon, lat = centre(i, j)
        rows.append({"patch_id": pid, "patch_id_s1": f"S1A_IW_GRDH_1SDV_20170612T165809_33UUP_{i}_{j}", "lon": lon, "lat": lat})
    benge = pd.DataFrame(rows)
    sp = {"train": [rows[2]["patch_id"]], "val": [rows[0]["patch_id"]], "test": [rows[1]["patch_id"]]}
    sc = "S2A_MSIL2A_20170101T101031_N9999_R022_T33UUP"
    reben = pd.DataFrame({
        "patch_id": [f"{sc}_10_20",   # same footprint, other date  -> proximity
                     f"{sc}_11_20",   # edge neighbour (1.2 km)      -> proximity
                     f"{sc}_12_20",   # 2.4 km                       -> kept
                     f"{sc}_50_20",   # BEN-GE *train* patch footprint, other date -> kept (train not guarded by default)
                     f"{sc}_31_21",   # diagonal 1.7 km              -> kept
                     "S2A_MSIL2A_20170101T101031_N9999_R022_T35VNL_5_5",  # unanchored tile -> kept
                     f"{sc}_70_70"],
        "s2v1_name": ["S2A_MSIL2A_20170101T101031_10_20", "S2A_MSIL2A_20170101T101031_11_20", "x1", "x2", "x3", "x4",
                      "S2A_MSIL2A_20170613T101031_50_20"],  # last: v1 name equals a BEN-GE train patch -> name match
    })
    return benge, sp, reben


def test_tile_origin_roundtrip_and_exclusion():
    benge, sp, reben = _synthetic()
    origins, info = bx.derive_tile_origins(benge)
    assert info["max_origin_spread_m"] < 0.01
    assert origins["33UUP"] == pytest.approx((500000.0, 5400000.0), abs=0.01)
    res = bx.build_exclusion(benge, sp, reben)
    sc = "S2A_MSIL2A_20170101T101031_N9999_R022_T33UUP"
    assert res["exclude_patch_ids"] == sorted([f"{sc}_10_20", f"{sc}_11_20", f"{sc}_70_70"])
    st = res["stats"]
    assert st["n_name_matches"] == 1 and st["n_proximity_hits"] == 2 and st["n_reben_tiles_unanchored"] == 1
    strict = bx.build_exclusion(benge, sp, reben, guard_splits=("train", "val", "test"))
    assert f"{sc}_50_20" in strict["exclude_patch_ids"]


def test_within_radius_matches_haversine():
    rng = np.random.default_rng(0)
    lon_b, lat_b = rng.uniform(10, 12, 50), rng.uniform(45, 70, 50)
    lon_a, lat_a = lon_b + rng.normal(0, 0.012, 50), lat_b + rng.normal(0, 0.01, 50)
    got = bx.within_radius(lon_a, lat_a, lon_b, lat_b, 1.3)
    p1, p2 = np.radians(lat_a), np.radians(lat_b)
    a = np.sin((p2 - p1) / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(np.radians(lon_b - lon_a) / 2) ** 2
    d = 2 * bx.EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    # a[k] vs b[k] distance is what the generator controls; any-b check must be >= that pairwise indicator
    assert got[d <= 1.3].all()
    assert got.sum() >= (d <= 1.3).sum()


@pytest.mark.skipif(not (BENGE_META.is_file() and SPLITS.is_dir() and REBEN_META.is_file()), reason="real inputs not present")
def test_real_inputs_consistency():
    """Every reBEN patch that is a v1 name-match of a guarded BEN-GE patch must also be caught by the proximity rule
    (distance ~0). This validates the reconstructed (i, j) -> position convention on real data."""
    benge = pd.read_csv(BENGE_META)
    sp = bx.load_splits(SPLITS)
    reben = pd.read_parquet(REBEN_META, columns=["patch_id", "s2v1_name"])
    res = bx.build_exclusion(benge, sp, reben)
    guarded = set(sp["val"]) | set(sp["test"])
    hit_names = reben[reben["s2v1_name"].isin(guarded)]["patch_id"]
    assert len(hit_names) > 500
    # recompute proximity only (no name rule): use empty benge name keys by renaming v1 names
    reben2 = reben.assign(s2v1_name="nomatch")
    res2 = bx.build_exclusion(benge, sp, reben2)
    assert set(hit_names) <= set(res2["exclude_patch_ids"])
    assert res["stats"]["tile_origin_info"]["max_origin_spread_m"] < 5.0
    assert res["stats"]["n_excluded_total"] == len(res["exclude_patch_ids"])


def test_guard_all_equals_train_val_test_and_is_superset_of_default():
    benge, sp, reben = _synthetic()
    sc = "S2A_MSIL2A_20170101T101031_N9999_R022_T33UUP"
    a = bx.build_exclusion(benge, sp, reben, guard_splits=("all",))
    b = bx.build_exclusion(benge, sp, reben, guard_splits=("train", "val", "test"))
    d = bx.build_exclusion(benge, sp, reben)
    assert a["exclude_patch_ids"] == b["exclude_patch_ids"]
    assert set(d["exclude_patch_ids"]) < set(a["exclude_patch_ids"]) and f"{sc}_50_20" in a["exclude_patch_ids"]
    assert a["guard_splits"] == ["all"] and set(a["tile_origins"]) == {"33UUP"}
