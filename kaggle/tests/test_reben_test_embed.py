"""Tiny/synthetic tests for kaggle/reben_test_embed.py (no network, no Kaggle, CPU only)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import benge_exclusion as bx
import reben_finetune as rf
import reben_test_embed as te

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def dry(tmp_path_factory):
    base = tmp_path_factory.mktemp("embed_dry")
    r = te.run(["--dry-run", "--work-dir", str(base / "work")])
    return base, r


def test_benge_norm_constants_match_backend_file():
    p = ROOT / "backend" / "artifacts" / "cache" / "norm_stats.json"
    if not p.is_file():
        pytest.skip("backend norm_stats.json not present")
    ref = json.loads(p.read_text())
    for m in ("s1", "s2"):
        assert te.BENGE_NORM_STATS["modalities"][m]["mean"] == ref["modalities"][m]["mean"]
        assert te.BENGE_NORM_STATS["modalities"][m]["std"] == ref["modalities"][m]["std"]
        assert te.BENGE_NORM_STATS["modalities"][m]["bands"] == ref["modalities"][m]["bands"]


def test_ft_constants_match_local_export_sidecar():
    p = ROOT / "models" / "croma_reben_ft" / "croma_base_reben_ft_ep8.pt.json"
    if not p.is_file():
        pytest.skip("local export sidecar not present")
    side = json.loads(p.read_text())
    assert side["sha256"] == te.FT_EXPORT_SHA256 and side["epoch"] == te.FT_EXPECTED_EPOCH and side["step"] == te.FT_EXPECTED_STEP


def test_reben_centres_match_benge_exclusion():
    ids = ["S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57", "S2A_MSIL2A_20170613T101031_N9999_R022_T34TCR_3_90",
           "S2A_MSIL2A_20170613T101031_N9999_R022_T35VNL_5_5"]
    origins = {"33UUP": (399960.0, 5700000.0), "34TCR": (399960.0, 4900020.0)}
    lon, lat = te.reben_centres(ids, origins)
    lon2, lat2, pos = bx.reben_centres(ids, origins)
    np.testing.assert_allclose(lon, lon2)
    np.testing.assert_allclose(lat, lat2)
    assert pos.tolist() == [True, True, False] and np.isnan(lon[2])


def _meta():
    rows = []
    for k in range(30):
        rows.append({"patch_id": f"S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_{k}_5", "s1_name": f"S1A_x_33UUP_{k}_5",
                     "labels": np.array([rf.CLASS_NAMES[k % 19]] if k != 4 else [], dtype=object),
                     "split": "test" if k % 3 else "train", "country": "Austria", "contains_seasonal_snow": False,
                     "contains_cloud_or_shadow": bool(k % 7 == 0)})
    return pd.DataFrame(rows)


def test_select_test_patches_rules_and_determinism():
    meta = _meta()
    excl = {meta.patch_id[1], meta.patch_id[2]}
    sel, st = te.select_test_patches(meta, excl, 12, 42)
    assert set(sel.patch_id) <= set(meta.loc[meta.split == "test", "patch_id"])   # test split only
    assert not (set(sel.patch_id) & excl)                                          # leakage list honoured
    assert meta.patch_id[4] not in set(sel.patch_id)                               # unlabeled (k=4) dropped
    assert st["n_test_unlabeled_dropped"] == 1 and st["n_test_excluded_leakage_guard"] == 2
    assert len(sel) == 12 and sel.patch_id.is_monotonic_increasing
    sel2, _ = te.select_test_patches(meta.sample(frac=1, random_state=1), excl, 12, 42)  # input order does not matter
    assert sel.patch_id.tolist() == sel2.patch_id.tolist()
    sel3, _ = te.select_test_patches(meta, excl, 12, 7)
    assert sel3.patch_id.tolist() != sel.patch_id.tolist()
    assert sum(st["class_counts"].values()) == sum(len(x) for x in sel.labels_19)
    assert isinstance(sel.labels_19[0], list)
    big, _ = te.select_test_patches(meta, excl, 10_000, 42)
    assert len(big) == st["n_pool"]


def test_load_exclusion_all_requires_full_guard(tmp_path):
    p = tmp_path / "e.json"
    p.write_text(json.dumps({"guard_splits": ["val", "test"], "exclude_patch_ids": ["a"], "tile_origins": {}}))
    with pytest.raises(SystemExit):
        te.load_exclusion_all(p)
    assert te.load_exclusion_all(p, require_full_guard=False)[0] == {"a"}
    p.write_text(json.dumps({"guard_splits": ["train", "val", "test"], "exclude_patch_ids": ["a", "b"]}))
    assert te.load_exclusion_all(p)[0] == {"a", "b"}
    p.write_text(json.dumps({"guard_splits": ["all"], "exclude_patch_ids": ["a"]}))
    assert te.load_exclusion_all(p)[0] == {"a"}


def test_real_exclusion_all_file_is_full_guard():
    p = ROOT / "kaggle" / "benge_exclusion_all.json"
    if not p.is_file():
        pytest.skip("not built")
    ids, sha, data = te.load_exclusion_all(p)
    assert len(ids) > len(json.loads((ROOT / "kaggle" / "benge_exclusion.json").read_text())["exclude_patch_ids"])
    assert len(data["tile_origins"]) >= 54


def test_verify_rebuilt_paths(tmp_path):
    torch = rf._torch()
    st = {"g": {"w": torch.arange(6, dtype=torch.float32).reshape(2, 3)}}
    pc = te.param_checksum(st)
    ok = te.verify_rebuilt(st, "0" * 64, pc, tmp_path)               # file sha differs, tensors identical -> param checksum
    assert ok["verified_by"] == "param_checksum" and not ok["file_sha256_match"]
    sha = ok["rebuilt_file_sha256"]
    assert te.verify_rebuilt(st, sha, "bad", tmp_path)["verified_by"] == "file_sha256"   # same name + torch -> same file bytes
    st2 = {"g": {"w": st["g"]["w"] + 1e-3}}
    with pytest.raises(SystemExit):
        te.verify_rebuilt(st2, sha, pc, tmp_path)
    assert te.param_checksum(st) != te.param_checksum(st2)


def test_dry_run_end_to_end(dry):
    base, r = dry
    work = Path(r["work"])
    info = json.loads((work / "run_info.json").read_text())
    meta = pd.read_parquet(work / "meta.parquet")
    n = len(meta)
    assert n == 40 and info["n_selected"] == 40
    for e in ("frozen", "ft"):
        for m in ("s1", "s2"):
            a = np.load(work / f"embeddings_{e}_{m}.npy")
            assert a.shape == (n, 64) and a.dtype == np.float16
            enc = meta["encoded"].to_numpy()
            assert np.isfinite(a.astype(np.float32)).all()
            assert (np.abs(a[enc].astype(np.float32)).sum(1) > 0).all()    # encoded rows are non-zero
            assert (a[~enc] == 0).all()                                    # missing rows are zero
    assert info["n_encoded"] == int(meta["encoded"].sum()) and info["n_encoded"] >= n - 1
    assert info["finetuned_model"]["verified_by"] in ("file_sha256", "param_checksum")
    # frozen and fine-tuned encoders really differ
    f = np.load(work / "embeddings_frozen_s2.npy").astype(np.float32)
    t = np.load(work / "embeddings_ft_s2.npy").astype(np.float32)
    assert np.abs(f - t).max() > 1e-3
    # columns and no leakage / test-only
    for c in ("patch_id", "s1_name", "labels_19", "lat", "lon", "country", "contains_cloud_or_shadow", "contains_seasonal_snow"):
        assert c in meta
    full = pd.read_parquet(Path(r["scratch"]).parent / "synthetic_reben" / "metadata.parquet")
    assert set(meta.patch_id) <= set(full.loc[full.split == "test", "patch_id"])
    excl = json.loads((Path(r["scratch"]).parent / "synthetic_reben" / "benge_exclusion_all.json").read_text())["exclude_patch_ids"]
    assert not (set(meta.patch_id) & set(excl))
    assert np.isfinite(meta[["lat", "lon"]].to_numpy()).all()
    assert 40 < meta.lat.min() < 60


def test_dry_run_embeddings_match_direct_forward(dry):
    """Row k of the frozen/ft embeddings equals a direct forward of that row's shard with the same models and stats."""
    torch = rf._torch()
    base, r = dry
    work, scratch = Path(r["work"]), Path(r["scratch"])
    meta = pd.read_parquet(work / "meta.parquet")
    row = int(np.flatnonzero(meta["encoded"].to_numpy())[3])
    weights = scratch / "fake_inputs" / "CROMA_tiny.pt"
    frozen, _ = te.build_frozen("tiny", str(weights))
    ft, _, _ = te.rebuild_finetuned(scratch / "fake_inputs" / "edi-croma-reben-finetune" / "ckpt" / "ckpt_last.pt", "tiny", str(weights))
    ds = rf.BatchDataset(scratch / "shards", len(meta), [np.array([row])],
                         {"tile": np.zeros(len(meta), np.int32), "i": np.zeros(len(meta), np.int32), "j": np.zeros(len(meta), np.int32),
                          "y": np.zeros((len(meta), 19), np.uint8)})
    b = ds[0]
    stats_ft = rf.stats_arrays(json.loads((scratch / "fake_inputs" / "edi-croma-reben-finetune" / "norm_stats_reben.json").read_text()))
    with torch.no_grad():
        for enc, model, st in (("frozen", frozen, rf.stats_arrays(te.BENGE_NORM_STATS)), ("ft", ft, stats_ft)):
            s1, s2 = rf.to_croma_inputs(b, st, torch.device("cpu"), aug=False)
            g1, g2 = model.gap(s1, s2)
            np.testing.assert_allclose(np.load(work / f"embeddings_{enc}_s1.npy")[row].astype(np.float32), g1[0].numpy(), atol=2e-3, rtol=2e-3)
            np.testing.assert_allclose(np.load(work / f"embeddings_{enc}_s2.npy")[row].astype(np.float32), g2[0].numpy(), atol=2e-3, rtol=2e-3)


def test_dry_run_deterministic_and_resumable(dry, tmp_path):
    base, r = dry
    work = Path(r["work"])
    before = {k: np.load(work / f"embeddings_{k}.npy").copy() for k in ("frozen_s1", "ft_s2")}
    r2 = te.run(["--dry-run", "--work-dir", str(work)])          # same work dir: everything already encoded
    assert r2["info"]["encode"]["rows_todo"] == 0
    for k, v in before.items():
        np.testing.assert_array_equal(np.load(work / f"embeddings_{k}.npy"), v)
    r3 = te.run(["--dry-run", "--work-dir", str(tmp_path / "other" / "work")])   # fresh dir: same selection, same numbers
    assert r3["info"]["selection"]["selection_sha256"] == r["info"]["selection"]["selection_sha256"]
    np.testing.assert_allclose(np.load(Path(r3["work"]) / "embeddings_frozen_s1.npy").astype(np.float32),
                               before["frozen_s1"].astype(np.float32), atol=1e-3)


def test_time_budget_stops_extraction_cleanly(tmp_path):
    r = te.run(["--dry-run", "--work-dir", str(tmp_path / "w" / "work"), "--time-budget-hours", "0", "--encode-reserve-hours", "0"])
    assert r["info"]["extract_stopped_for_time"] is True
    assert r["n_encoded"] == 0
    meta = pd.read_parquet(Path(r["work"]) / "meta.parquet")
    assert len(meta) == 40 and not meta["encoded"].any()
