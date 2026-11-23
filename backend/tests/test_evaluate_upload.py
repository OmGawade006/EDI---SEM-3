"""scripts/evaluate_upload.py pure helpers: export -> reader round trip, variants, ranks, summary (no model, no data)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import evaluate_upload as E  # noqa: E402
from app.upload.reader import parse_upload  # noqa: E402


def _s1(seed=0):
    rng = np.random.default_rng(seed)
    return np.stack([rng.uniform(-24, -2, (120, 120)), rng.uniform(-30, -5, (120, 120))]).astype(np.float16).astype(np.float32)


def _s2(seed=0):
    return np.random.default_rng(seed).integers(200, 4000, (12, 120, 120)).astype(np.uint16)


@pytest.mark.parametrize("perband", [False, True])
def test_s1_export_roundtrip_and_location(perband):
    a = _s1()
    p = parse_upload(E.export_files(a, "s1", "PATCH_X", perband, lat=48.1, lon=11.5))
    assert p.modality == "s1" and np.array_equal(p.array, a) and not p.cropped
    assert abs(p.centre_lat_lon[0] - 48.1) < 0.01 and abs(p.centre_lat_lon[1] - 11.5) < 0.01


@pytest.mark.parametrize("perband", [False, True])
def test_s2_export_roundtrip(perband):
    a = _s2()
    files = E.export_files(a, "s2", "PATCH_X", perband, lat=-33.9, lon=151.2)
    assert len(files) == (12 if perband else 1)
    p = parse_upload(files)
    assert p.modality == "s2" and np.array_equal(p.array, a) and p.pixel_size_m == 10
    assert abs(p.centre_lat_lon[0] + 33.9) < 0.01


def test_export_without_location_has_none():
    p = parse_upload(E.export_files(_s1(), "s1", "P", False))
    assert p.centre_lat_lon is None


def test_variants():
    s2, s1 = _s2(), _s1()
    assert E.apply_variant(s2, "s2", "clean_multi") is s2
    g = E.apply_variant(s2, "s2", "gain1.1")
    assert g.dtype == np.uint16 and np.allclose(g.astype(float), np.rint(s2 * 1.1), atol=1)
    sh = E.apply_variant(s1, "s1", "shift4")
    assert np.array_equal(sh[..., 4:], s1[..., :-4]) and np.array_equal(sh[..., 0], s1[..., 0])
    n1, n2 = E.apply_variant(s1, "s1", "noise0.5db", seed=3), E.apply_variant(s1, "s1", "noise0.5db", seed=3)
    assert np.array_equal(n1, n2) and abs(float(np.std(n1 - s1)) - 0.5) < 0.02
    with pytest.raises(ValueError):
        E.apply_variant(s1, "s1", "gain1.1")
    with pytest.raises(ValueError):
        E.apply_variant(s2, "s2", "noise0.5db")


def test_variant_survives_reader_and_changes_array():
    p = parse_upload(E.export_files(E.apply_variant(_s1(), "s1", "noise0.5db", seed=1), "s1", "P", False))
    assert not np.array_equal(p.array, _s1()) and p.modality == "s1"


def test_rank_of_and_cosine():
    v = np.eye(4, dtype=np.float32)
    q = np.array([0.1, 0.9, 0.5, 0.0], dtype=np.float32)
    assert E.rank_of(v, q, 1) == 1 and E.rank_of(v, q, 2) == 2 and E.rank_of(v, q, 3) == 4
    assert E.rank_of(v, np.ones(4, np.float32), 2) == 3          # ties: lower index ranks first
    assert abs(E.cosine([1, 0], [1, 1]) - 2 ** -0.5) < 1e-9


def test_wilson_and_select_patches():
    lo, hi = E.wilson(5, 10)
    assert 0.2 < lo < 0.5 < hi < 0.8
    assert np.isnan(E.wilson(0, 0)[0])
    ids = [f"p{i}" for i in range(50)]
    a, b = E.select_patches(ids, 5, 0), E.select_patches(ids, 5, 0)
    assert a == b and len(set(a)) == 5 and E.select_patches(ids, 5, 1) != a


def _rec(pid, mod, var, rank, cos=0.9, matched=None):
    return {"patch_id": pid, "modality": mod, "variant": var, "rank_cos": rank, "rank_pipeline": rank if rank <= 50 else None,
            "cos": cos, "matched": matched, "encode_ms": 100.0, "total_ms": 200.0}


def test_summarize_paired_columns():
    recs = []
    for i, (rb, ru) in enumerate([(1, 1), (3, 3), (20, 12)]):
        recs.append(_rec(f"p{i}", "s1", "patch_id", rb, cos=1.0))
        recs.append(_rec(f"p{i}", "s1", "clean_multi", ru, matched=True))
    rows = E.summarize(recs)
    assert [r["variant"] for r in rows] == ["patch_id", "clean_multi"]
    base, up = rows
    assert base["R@1"] == pytest.approx(1 / 3) and base["R@10"] == pytest.approx(2 / 3) and base["dup_match_rate"] is None
    assert up["R@10"] == pytest.approx(2 / 3) and up["n_paired"] == 3
    assert up["same_rank_as_patch_id"] == pytest.approx(2 / 3) and up["mean_rank_diff_vs_patch_id"] == pytest.approx(-8 / 3)
    assert up["dup_match_rate"] == 1.0 and up["total_ms"]["median"] == 200.0
