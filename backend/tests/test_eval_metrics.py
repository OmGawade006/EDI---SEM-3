"""Metric correctness on hand-computed cases."""

from __future__ import annotations

import math

import numpy as np
import pytest

from app.evaluation import metrics as M


def test_pair_recall_and_mrr():
    ranks = np.array([1, 3, 10, 11, np.inf])
    assert M.pair_recall_at_k(ranks, 1).tolist() == [1, 0, 0, 0, 0]
    assert M.pair_recall_at_k(ranks, 5).tolist() == [1, 1, 0, 0, 0]
    assert M.pair_recall_at_k(ranks, 10).tolist() == [1, 1, 1, 0, 0]
    assert M.mrr(ranks) == pytest.approx((1 + 1 / 3 + 0.1 + 1 / 11 + 0) / 5)


def test_precision_recall_f1_ap():
    rel = np.array([[1, 0, 1, 0, 0], [0, 0, 0, 0, 0]])
    n_rel = np.array([4, 0])
    assert M.precision_at_k(rel, 5).tolist() == pytest.approx([0.4, 0.0])
    r = M.recall_at_k(rel, n_rel, 5)
    assert r[0] == pytest.approx(0.5) and math.isnan(r[1])
    f1 = M.f1_at_k(rel, n_rel, 5)
    assert f1[0] == pytest.approx(2 * 0.4 * 0.5 / 0.9) and math.isnan(f1[1])
    ap = M.average_precision_at_k(rel, n_rel, 5)
    assert ap[0] == pytest.approx((1 + 2 / 3) / 4) and math.isnan(ap[1])
    # k=1 only sees the first hit; denominator min(n_rel, k) = 1
    assert M.average_precision_at_k(rel, n_rel, 1)[0] == pytest.approx(1.0)


def test_k_larger_than_list_is_zero_padded():
    rel = np.array([[1, 1]])
    assert M.precision_at_k(rel, 5)[0] == pytest.approx(2 / 5)
    assert M.recall_at_k(rel, np.array([2]), 5)[0] == pytest.approx(1.0)


def test_ndcg_with_jaccard_gain():
    gain = np.array([[1.0, 0.0, 0.5]])
    ideal = np.array([[1.0, 0.5, 0.5]])
    dcg = 1 + 0 + 0.5 / math.log2(4)
    idcg = 1 + 0.5 / math.log2(3) + 0.5 / math.log2(4)
    assert M.ndcg_at_k(gain, ideal, 3)[0] == pytest.approx(dcg / idcg)
    assert math.isnan(M.ndcg_at_k(np.zeros((1, 3)), np.zeros((1, 3)), 3)[0])
    # perfect ordering = 1
    assert M.ndcg_at_k(ideal, ideal, 3)[0] == pytest.approx(1.0)


def test_jaccard_matrix():
    a = np.array([[1, 1, 0], [0, 0, 0]])
    b = np.array([[1, 0, 0], [0, 1, 1], [0, 0, 0]])
    j = M.jaccard_matrix(a, b)
    assert j[0].tolist() == pytest.approx([0.5, 1 / 3, 0.0])
    assert j[1].tolist() == [0.0, 0.0, 0.0]  # empty vs anything = 0, never NaN


def test_bootstrap_ci_properties():
    rng = np.random.default_rng(1)
    v = rng.uniform(size=200)
    a = M.bootstrap_mean_ci(v, n_boot=500, seed=3)
    b = M.bootstrap_mean_ci(v, n_boot=500, seed=3)
    assert a == b  # deterministic
    assert a["value"] == pytest.approx(v.mean())
    assert a["ci_low"] < a["value"] < a["ci_high"]
    assert a["ci_high"] - a["ci_low"] < 0.2
    const = M.bootstrap_mean_ci(np.full(50, 0.3), n_boot=100)
    assert const["ci_low"] == pytest.approx(0.3) and const["ci_high"] == pytest.approx(0.3)


def test_bootstrap_ignores_nan_and_handles_empty():
    v = np.array([1.0, np.nan, 0.0, np.nan])
    out = M.bootstrap_mean_ci(v, n_boot=50)
    assert out["value"] == pytest.approx(0.5)
    assert M.bootstrap_mean_ci(np.array([np.nan, np.nan]))["value"] is None
    assert M.bootstrap_mean_ci(v, n_boot=0)["ci_low"] is None


def test_ece_hand_computed():
    p = np.array([0.9, 0.9, 0.1, 0.1])
    y = np.array([1, 0, 0, 0])
    ece, bins = M.expected_calibration_error(p, y, 15)
    assert ece == pytest.approx(0.5 * 0.4 + 0.5 * 0.1)
    assert sum(b["n"] for b in bins) == 4 and len(bins) == 15
    full = [b for b in bins if b["n"] == 2 and b["mean_confidence"] > 0.5][0]
    assert full["empirical_accuracy"] == pytest.approx(0.5)


def test_ece_perfect_and_edges():
    p = np.array([0.0, 0.0, 1.0, 1.0])
    y = np.array([0, 0, 1, 1])
    assert M.expected_calibration_error(p, y)[0] == pytest.approx(0.0)  # p=1.0 lands in the last bin


def test_mean_std():
    d = M.mean_std([1.0, 3.0, None])
    assert d["mean"] == 2.0 and d["n"] == 2 and d["std"] == pytest.approx(math.sqrt(2))
    assert M.mean_std([])["mean"] is None
