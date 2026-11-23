"""scripts/tune_fusion.py: fused embeddings == convex score fusion, cached eval == protocol, VAL-only tuning."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import tune_fusion as T  # noqa: E402

from app.evaluation import protocol as P  # noqa: E402
from app.training.runs import frozen_embeddings  # noqa: E402
from test_train_helpers import make_feature_set  # noqa: E402


@pytest.fixture(scope="module")
def fs():
    return make_feature_set(n=240, dim=32, seed=1)


@pytest.fixture(scope="module")
def systems(fs):
    emb_a = frozen_embeddings(fs)
    rng = np.random.default_rng(5)
    noisy = {m: v + 0.3 * rng.normal(size=v.shape).astype(np.float32) for m, v in emb_a.items()}
    emb_b = {m: (v / np.linalg.norm(v, axis=1, keepdims=True)).astype(np.float32) for m, v in noisy.items()}
    pa = {m: np.clip(0.6 * fs.y19 + 0.4 * rng.random(fs.y19.shape), 0, 1) for m in ("s1", "s2")}
    pb = {m: np.clip(0.3 * fs.y19 + 0.7 * rng.random(fs.y19.shape), 0, 1) for m in ("s1", "s2")}
    return emb_a, pa, emb_b, pb


def test_fused_inner_product_is_convex_score_mix(systems):
    emb_a, _, emb_b, _ = systems
    for alpha in (0.0, 0.3, 1.0):
        f = T.fuse_embeddings(emb_a, emb_b, alpha)
        assert f["s1"].shape[1] == emb_a["s1"].shape[1] * 2
        np.testing.assert_allclose(np.linalg.norm(f["s1"], axis=1), 1.0, atol=1e-5)
        got = f["s1"][:20] @ f["s2"][:30].T
        want = alpha * (emb_a["s1"][:20] @ emb_a["s2"][:30].T) + (1 - alpha) * (emb_b["s1"][:20] @ emb_b["s2"][:30].T)
        np.testing.assert_allclose(got, want, atol=1e-5)
    assert T.fuse_embeddings(emb_a, None, 0.2)["s1"].shape == emb_a["s1"].shape
    with pytest.raises(ValueError):
        T.fuse_embeddings(emb_a, emb_b, 1.5)


def test_fuse_probs_modes(systems):
    _, pa, _, pb = systems
    np.testing.assert_allclose(T.fuse_probs(pa, pb, 0.25)["s1"], 0.25 * pa["s1"] + 0.75 * pb["s1"])
    assert T.fuse_probs(pa, pb, 0.25, "a") is pa and T.fuse_probs(pa, pb, 0.25, "b") is pb
    assert T.fuse_probs(pa, None, 0.25) is pa
    with pytest.raises(ValueError):
        T.fuse_probs(pa, pb, 0.5, "max")


@pytest.mark.parametrize("weight", [None, 0.0, 1.5])
def test_cached_eval_matches_protocol(fs, systems, weight):
    emb_a, pa, emb_b, pb = systems
    emb = T.fuse_embeddings(emb_a, emb_b, 0.6)
    probs = T.fuse_probs(pa, pb, 0.6)
    cm = T.build_cached_modes(fs, "val")
    got = T.evaluate_cached(fs, cm, emb, probs, weight)
    for q, t in P.MODES:
        ref = P.evaluate_mode(fs, q, t, "val", emb, probs, weight)
        assert set(got[(q, t)]["pair"]) == set(ref.pair)
        for k, v in ref.pair.items():
            np.testing.assert_array_equal(got[(q, t)]["pair"][k], v)
        for k, v in ref.semantic.items():
            np.testing.assert_array_equal(got[(q, t)]["semantic"][k], v)


def test_objective_and_selection():
    row = {"val_strict_map@10": 0.4, "val_pair_recall@1": 0.8, "val_pair_recall@10": 1.0}
    assert T.objective(row) == pytest.approx(0.5 * 0.4 + 0.25 * 0.8 + 0.25 * 1.0)
    table = [{"alpha": 0.5, "weight": 1.0, "objective": 0.7}, {"alpha": 0.5, "weight": 0.5, "objective": 0.7},
             {"alpha": 1.0, "weight": 0.5, "objective": 0.7}, {"alpha": 0.0, "weight": 0.0, "objective": float("nan")}]
    best = T.select(table)
    assert best["weight"] == 0.5 and best["alpha"] == 1.0


def test_tune_uses_val_only(fs, systems, monkeypatch):
    emb_a, pa, emb_b, pb = systems
    seen = []
    orig = T.build_cached_modes
    monkeypatch.setattr(T, "build_cached_modes", lambda f, split: (seen.append(split), orig(f, split))[1])
    best, table = T.tune(fs, emb_a, pa, emb_b, pb, (0.0, 0.5, 1.0), (0.0, 1.0))
    assert seen == ["val"]
    assert len(table) == 6 and best in table
    assert best["objective"] == max(r["objective"] for r in table)
    # single system: alpha fixed to 1
    best1, table1 = T.tune(fs, emb_a, pa, None, None, (0.0, 0.5), (0.0, 1.0))
    assert {r["alpha"] for r in table1} == {1.0} and len(table1) == 2


def test_subset_and_intersection(fs):
    rows = T.subset_rows(fs, 10)
    sub = T.take_rows(fs, rows)
    for s in ("train", "val", "test"):
        assert (sub.split == s).sum() == min(10, (fs.split == s).sum())
    assert len(sub.patch_ids) == len(rows) == sub.s1.shape[0]
    assert T.subset_rows(fs, None).size == fs.n
    import dataclasses

    fs_b = dataclasses.replace(fs, has_s1=np.r_[False, fs.has_s1[1:]])
    inter = T.intersect_feature_sets(fs, fs_b)
    assert not inter.has_s1[0] and inter.has_s2.sum() == fs.has_s2.sum()
