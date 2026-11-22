"""CROMA encoder tests. Random weights only: no download, no dataset access."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from app.data.cache import STATUS_DONE, STATUS_NO_S2, CacheLayout, save_index
from app.data.paths import S2_BANDS_ALL
from app.models import croma
from app.models.croma import (
    CROMA_S1_BANDS, CROMA_S2_BANDS, PretrainedCROMA, croma_norm_params, load_croma, preprocess_s1, preprocess_s2,
)
from app.preprocessing.normalize import compute_band_stats, save_stats
from app.preprocessing.sentinel2 import S2_BANDS_CROMA, load_s2_croma, read_s2_band
from conftest import P_NOB03, P_NORMAL

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import build_cache  # noqa: E402
import extract_features  # noqa: E402

torch.set_num_threads(2)


@pytest.fixture(scope="module")
def embedder():
    torch.manual_seed(0)
    return load_croma(size="base", weights_path=None, device="cpu")


# ---------------------------------------------------------------- model ----------------------
def test_encode_shapes_random_weights(embedder):
    s1 = torch.rand(2, 2, 120, 120)
    s2 = torch.rand(2, 12, 120, 120)
    with torch.inference_mode():
        e1, e2 = embedder.encode_s1(s1), embedder.encode_s2(s2)
    assert e1.shape == (2, 768) and e2.shape == (2, 768)
    assert torch.isfinite(e1).all() and torch.isfinite(e2).all()
    assert not embedder.training and all(not p.requires_grad for p in embedder.parameters())


def test_unimodal_param_counts_match_official_layout(embedder):
    m = embedder.model
    assert len(m.s1_encoder.transformer.layers) == 6 and len(m.s2_encoder.transformer.layers) == 12
    assert not hasattr(m, "cross_encoder")
    assert m.s1_encoder.linear_input.in_features == 8 * 8 * 2 and m.s2_encoder.linear_input.in_features == 8 * 8 * 12
    assert m.attn_bias.shape == (1, 16, 225, 225)
    keys = set(m.official_state())
    assert keys == {"s1_encoder", "s1_GAP_FFN", "s2_encoder", "s2_GAP_FFN"}


def test_official_state_roundtrip_and_nested_layouts(embedder):
    torch.manual_seed(1)
    other = croma.CromaEmbedder(PretrainedCROMA(size="base", modality="unimodal"))
    other.eval()
    state = embedder.model.official_state()
    assert croma._extract_official_layout({"model": state}) is state
    assert croma._extract_official_layout({"unrelated": 1}) is None
    other.model.load_official_state(state)
    x = torch.rand(1, 2, 120, 120)
    with torch.inference_mode():
        assert torch.allclose(embedder.encode_s1(x), other.encode_s1(x), atol=1e-5)


def test_load_croma_from_file_official_and_flat(tmp_path, embedder):
    # Save only the S1 branch layout is not a valid checkpoint; use the full unimodal state.
    p = tmp_path / "ft.pt"
    torch.save(embedder.model.official_state(), p)
    loaded = load_croma(size="base", weights_path=p)
    x = torch.rand(1, 12, 120, 120)
    with torch.inference_mode():
        assert torch.allclose(embedder.encode_s2(x), loaded.encode_s2(x), atol=1e-5)
    flat = tmp_path / "flat.pt"
    torch.save(embedder.model.state_dict(), flat)
    loaded2 = load_croma(size="base", weights_path=flat)
    with torch.inference_mode():
        assert torch.allclose(embedder.encode_s2(x), loaded2.encode_s2(x), atol=1e-5)
    bad = tmp_path / "bad.pt"
    torch.save({"foo": torch.zeros(1)}, bad)
    with pytest.raises(ValueError):
        load_croma(size="base", weights_path=bad)


def test_patchify_matches_einops_when_available():
    einops = pytest.importorskip("einops")
    x = torch.rand(2, 3, 16, 24)
    ref = einops.rearrange(x, "b c (h i) (w j) -> b (h w) (c i j)", i=8, j=8)
    assert torch.equal(croma._to_patches(x, 8), ref)
    t = torch.rand(2, 5, 32)
    h = einops.rearrange(t, "b n (h d) -> b h n d", h=4)
    assert torch.equal(croma._split_heads(t, 4), h)
    assert torch.equal(croma._merge_heads(h), einops.rearrange(h, "b h n d -> b n (h d)"))


# ---------------------------------------------------------------- preprocessing ----------------
def test_band_order_constants():
    assert CROMA_S1_BANDS == ("VV", "VH")
    assert CROMA_S2_BANDS == S2_BANDS_CROMA == S2_BANDS_ALL
    assert "B10" not in CROMA_S2_BANDS and len(CROMA_S2_BANDS) == 12
    assert CROMA_S2_BANDS.index("B8A") == 8 and CROMA_S2_BANDS.index("B09") == 9


def test_load_s2_croma_channel_order(synthetic_root):
    x = load_s2_croma(synthetic_root, P_NORMAL)
    assert x.shape == (12, 120, 120) and x.dtype == np.uint16
    for c, band in enumerate(CROMA_S2_BANDS):
        assert np.array_equal(x[c], read_s2_band(synthetic_root, P_NORMAL, band)), band


def test_normalisation_matches_readme_formula():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 4000, (3, 12, 8, 8)).astype(np.float32)
    mean = rng.uniform(500, 2000, 12)
    std = rng.uniform(100, 800, 12)
    out = preprocess_s2(x, mean, std).numpy()
    for c in range(12):  # README: min = mean-2std, max = mean+2std, clip((x-min)/(max-min), 0, 1)
        lo, hi = mean[c] - 2 * std[c], mean[c] + 2 * std[c]
        assert np.allclose(out[:, c], np.clip((x[:, c] - lo) / (hi - lo), 0, 1), atol=1e-5)
    assert out.min() >= 0.0 and out.max() <= 1.0 and out.dtype == np.float32
    # the README computes mean/std from the batch itself; with those stats the result is identical
    xb = rng.normal(5, 3, (6, 2, 8, 8)).astype(np.float32)
    ref = []
    for c in range(2):
        m, s = xb[:, c].mean(), xb[:, c].std()
        ref.append(np.clip((xb[:, c] - (m - 2 * s)) / (4 * s), 0, 1))
    got = preprocess_s1(xb, [xb[:, c].mean() for c in range(2)], [xb[:, c].std() for c in range(2)]).numpy()
    assert np.allclose(got, np.stack(ref, axis=1), atol=1e-4)
    lo, hi = croma_norm_params([10.0], [2.0])
    assert lo[0] == 6.0 and hi[0] == 14.0


def test_preprocess_validates_shapes():
    with pytest.raises(ValueError):
        preprocess_s2(np.zeros((1, 10, 8, 8)), [0] * 12, [1] * 12)
    with pytest.raises(ValueError):
        preprocess_s1(np.zeros((1, 2, 8, 8)), [0], [1])
    assert preprocess_s1(np.zeros((2, 8, 8)), [0, 0], [1, 1]).shape == (1, 2, 8, 8)


# ---------------------------------------------------------------- cache + extraction -----------
def _synthetic_cache(tmp_path: Path, n: int = 4, with_missing_b03: bool = True) -> CacheLayout:
    layout = CacheLayout(tmp_path / "cache")
    ids = [f"p{i}" for i in range(n)]
    s1, s2, index = build_cache.open_cache_12(layout, ids, [f"q{i}" for i in range(n)])
    assert s2.shape == (n, 12, 120, 120) and s2.dtype == np.uint16 and s1.dtype == np.float16
    rng = np.random.default_rng(3)
    s1[:] = rng.uniform(-25, 0, s1.shape).astype(np.float16)
    s2[:] = rng.integers(0, 4000, s2.shape).astype(np.uint16)
    s1.flush(); s2.flush()
    index["status"] = STATUS_DONE
    if with_missing_b03:
        index.loc[n - 1, "status"] = STATUS_NO_S2
        s2[n - 1] = 0
        s2.flush()
    save_index(layout, index)
    save_stats(layout.norm_stats_path, {
        "s1": compute_band_stats(s1, range(n), ["VV", "VH"], 500),
        "s2": compute_band_stats(s2, range(n - 1), list(CROMA_S2_BANDS), 500),
    })
    return layout


def test_build_cache_12_band_helpers(tmp_path, synthetic_root):
    layout = CacheLayout(tmp_path / "c")
    s1, s2, index = build_cache.open_cache_12(layout, [P_NORMAL, P_NOB03], ["a", "b"])
    assert s2.shape[1] == 12
    a1, a2, status, err = build_cache.load_one(synthetic_root, P_NORMAL, "S1B_IW_GRDH_1SDV_20170929T045327_34TCR_13_48")
    assert status == STATUS_DONE and a2.shape == (12, 120, 120) and a1.shape == (2, 120, 120) and err == ""
    _, b2, status, _ = build_cache.load_one(synthetic_root, P_NOB03, "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_12_84")
    assert status == STATUS_NO_S2 and b2 is None
    del s1, s2
    # reopening is resumable; a legacy 10-band cache is refused
    build_cache.open_cache_12(layout, [P_NORMAL, P_NOB03], ["a", "b"])
    from app.data.cache import open_cache
    legacy = CacheLayout(tmp_path / "legacy")
    open_cache(legacy, ["x"], ["y"])
    with pytest.raises(ValueError):
        build_cache.open_cache_12(legacy, ["x"], ["y"])


def test_extract_features_synthetic_cache_resumable(tmp_path):
    layout = _synthetic_cache(tmp_path)
    out = tmp_path / "features" / "croma_base"
    kwargs = dict(cache_dir=layout.root, out_dir=out, encoder="croma_base", weights=tmp_path / "missing.pt",
                  batch_size=2, allow_random_weights=True, log=lambda *_: None)
    with pytest.raises(FileNotFoundError):  # no silent random weights
        extract_features.run_extraction(**{**kwargs, "allow_random_weights": False})

    first = extract_features.run_extraction(**kwargs, limit=2)
    assert first["per_modality"]["s1"]["encoded_this_run"] == 2 and first["per_modality"]["s2"]["encoded_this_run"] == 2
    second = extract_features.run_extraction(**kwargs)
    assert second["per_modality"]["s1"]["encoded_this_run"] == 2   # rows 2, 3 (row 3 is S1-only)
    assert second["per_modality"]["s2"]["encoded_this_run"] == 1   # row 2 only; row 3 has no usable S2
    third = extract_features.run_extraction(**kwargs)
    assert third["per_modality"]["s1"]["encoded_this_run"] == 0

    f1, f2 = np.load(out / "s1.npy"), np.load(out / "s2.npy")
    v1, v2 = np.load(out / "valid_s1.npy"), np.load(out / "valid_s2.npy")
    assert f1.shape == f2.shape == (4, 768) and f1.dtype == np.float32
    assert v1.tolist() == [True] * 4 and v2.tolist() == [True, True, True, False]
    assert not f2[3].any() and np.isfinite(f1).all() and f1[0].any()
    meta = json.loads((out / "meta.json").read_text())
    assert meta["encoder"] == "croma_base" and meta["n"] == 4 and meta["dim"] == 768
    assert meta["weights_sha256"].startswith("random_init") and meta["valid_s1"] == 4 and meta["valid_s2"] == 3
    assert meta["torch_version"] == torch.__version__

    assert not np.allclose(f1[0], f1[1])  # different patches -> different embeddings


def test_extract_refuses_to_mix_features(tmp_path):
    layout = _synthetic_cache(tmp_path, n=2, with_missing_b03=False)
    out = tmp_path / "f"
    common = dict(cache_dir=layout.root, out_dir=out, batch_size=2, allow_random_weights=True, log=lambda *_: None)
    extract_features.run_extraction(weights=tmp_path / "w.pt", limit=1, **common)
    meta_path = out / "meta.json"
    meta = json.loads(meta_path.read_text())
    meta["weights_sha256"] = "someotherweights"
    meta_path.write_text(json.dumps(meta))
    with pytest.raises(RuntimeError, match="different weights"):
        extract_features.run_extraction(weights=tmp_path / "w.pt", **common)


def test_extract_requires_norm_stats(tmp_path):
    layout = _synthetic_cache(tmp_path, n=2, with_missing_b03=False)
    layout.norm_stats_path.unlink()
    with pytest.raises(FileNotFoundError):
        extract_features.run_extraction(layout.root, tmp_path / "o", allow_random_weights=True, log=lambda *_: None)
