"""Retrieval metrics (numpy only). Every function returns PER-QUERY values so that callers can
average them and bootstrap confidence intervals over queries.

Conventions
-----------
* ``rel``  : (Q, K) float/bool array, ``rel[q, i] = 1`` iff the item at rank ``i+1`` of query ``q`` is relevant.
* ``n_rel``: (Q,) number of relevant items in the whole (non-excluded) gallery.
* Queries with ``n_rel == 0`` yield ``NaN`` for recall/F1/AP/NDCG (undefined) and are ignored by
  :func:`bootstrap_mean_ci` / :func:`nanmean`.
* ``ranks``: (Q,) 1-based rank of the exact ground-truth item (``inf``/``NaN`` = not retrievable).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np


# ---------------------------------------------------------------- exact-pair metrics
def pair_recall_at_k(ranks: np.ndarray, k: int) -> np.ndarray:
    """1.0 if the true pair is within the top-k, else 0.0 (per query)."""
    r = np.asarray(ranks, dtype=np.float64)
    return (r <= k).astype(np.float64)


def reciprocal_rank(ranks: np.ndarray) -> np.ndarray:
    """1/rank per query (0 for ``inf``/``NaN`` ranks)."""
    r = np.asarray(ranks, dtype=np.float64)
    out = np.zeros_like(r)
    ok = np.isfinite(r) & (r >= 1)
    out[ok] = 1.0 / r[ok]
    return out


def mrr(ranks: np.ndarray) -> float:
    return float(reciprocal_rank(ranks).mean())


# ---------------------------------------------------------------- semantic metrics
def _top(rel: np.ndarray, k: int) -> np.ndarray:
    rel = np.asarray(rel, dtype=np.float64)
    if rel.shape[1] < k:  # gallery smaller than k: missing ranks count as non-relevant
        rel = np.pad(rel, ((0, 0), (0, k - rel.shape[1])))
    return rel[:, :k]


def precision_at_k(rel: np.ndarray, k: int) -> np.ndarray:
    return _top(rel, k).sum(axis=1) / k


def recall_at_k(rel: np.ndarray, n_rel: np.ndarray, k: int) -> np.ndarray:
    n_rel = np.asarray(n_rel, dtype=np.float64)
    hits = _top(rel, k).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = hits / n_rel
    out[n_rel <= 0] = np.nan
    return out


def f1_at_k(rel: np.ndarray, n_rel: np.ndarray, k: int) -> np.ndarray:
    p = precision_at_k(rel, k)
    r = recall_at_k(rel, n_rel, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        f = np.where((p + r) > 0, 2 * p * r / (p + r), 0.0)
    f[np.isnan(r)] = np.nan
    return f


def average_precision_at_k(rel: np.ndarray, n_rel: np.ndarray, k: int) -> np.ndarray:
    """AP@k = (1/min(n_rel, k)) * sum_{i<=k} P@i * rel_i. NaN when ``n_rel == 0``."""
    r = _top(rel, k)
    cum = np.cumsum(r, axis=1)
    prec = cum / np.arange(1, k + 1)[None, :]
    num = (prec * r).sum(axis=1)
    denom = np.minimum(np.asarray(n_rel, dtype=np.float64), k)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = num / denom
    out[denom <= 0] = np.nan
    return out


def ndcg_at_k(gain: np.ndarray, ideal_gain: np.ndarray, k: int) -> np.ndarray:
    """NDCG@k with graded gains (here: Jaccard of label sets).

    ``gain``      (Q, K) gain of the retrieved items in rank order.
    ``ideal_gain``(Q, K) the best achievable gains for that query, sorted descending.
    DCG = sum_i gain_i / log2(i + 1) (i from 1). NaN when the ideal DCG is 0."""
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    dcg = (_top(gain, k) * disc[None, :]).sum(axis=1)
    idcg = (_top(ideal_gain, k) * disc[None, :]).sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = dcg / idcg
    out[idcg <= 0] = np.nan
    return out


def jaccard_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise Jaccard between binary label matrices ``a`` (Q, C) and ``b`` (G, C); 0 if both empty."""
    a = (np.asarray(a) > 0).astype(np.float64)
    b = (np.asarray(b) > 0).astype(np.float64)
    inter = a @ b.T
    union = a.sum(1)[:, None] + b.sum(1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(union > 0, inter / union, 0.0)


# ---------------------------------------------------------------- bootstrap
def nanmean(values: np.ndarray) -> float:
    v = np.asarray(values, dtype=np.float64)
    v = v[~np.isnan(v)]
    return float("nan") if v.size == 0 else float(v.mean())


def bootstrap_indices(n: int, n_boot: int = 1000, seed: int = 0) -> np.ndarray:
    """(n_boot, n) resample indices (with replacement) shared by all metrics of one mode."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n))


def bootstrap_mean_ci(
    values: np.ndarray,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
    boot_idx: np.ndarray | None = None,
) -> dict[str, float | None]:
    """Mean over queries with a percentile bootstrap CI (resampling queries).

    NaN entries are ignored (inside every resample). Returns ``{"value", "ci_low", "ci_high"}``;
    CI fields are ``None`` when ``n_boot == 0`` and ``value`` is ``None`` if nothing is defined."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0 or np.all(np.isnan(v)):
        return {"value": None, "ci_low": None, "ci_high": None}
    value = nanmean(v)
    if n_boot <= 0 or v.size < 2:
        return {"value": value, "ci_low": None, "ci_high": None}
    idx = boot_idx if boot_idx is not None else bootstrap_indices(v.size, n_boot, seed)
    sample = v[idx]
    valid = ~np.isnan(sample)
    counts = valid.sum(axis=1)
    sums = np.where(valid, sample, 0.0).sum(axis=1)
    means = sums[counts > 0] / counts[counts > 0]
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": value, "ci_low": float(lo), "ci_high": float(hi)}


# ---------------------------------------------------------------- calibration
def expected_calibration_error(
    p: np.ndarray, y: np.ndarray, n_bins: int = 15
) -> tuple[float, list[dict[str, Any]]]:
    """ECE with equal-width bins over [0, 1] plus the reliability table.

    ECE = sum_b (n_b / n) * |acc_b - conf_b|. Returns (ece, bins) where each bin is
    ``{"lo","hi","n","mean_confidence","empirical_accuracy"}`` (the last two are None if n == 0)."""
    p = np.asarray(p, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if p.size == 0:
        return float("nan"), []
    b = np.minimum((p * n_bins).astype(int), n_bins - 1)
    b = np.maximum(b, 0)
    ece = 0.0
    bins: list[dict[str, Any]] = []
    for i in range(n_bins):
        m = b == i
        n = int(m.sum())
        row: dict[str, Any] = {
            "lo": i / n_bins, "hi": (i + 1) / n_bins, "n": n,
            "mean_confidence": None, "empirical_accuracy": None,
        }
        if n:
            conf, acc = float(p[m].mean()), float(y[m].mean())
            row["mean_confidence"], row["empirical_accuracy"] = conf, acc
            ece += n / p.size * abs(acc - conf)
        bins.append(row)
    return float(ece), bins


def mean_std(values: Sequence[float]) -> dict[str, float | int | None]:
    v = np.asarray([x for x in values if x is not None and not np.isnan(x)], dtype=np.float64)
    if v.size == 0:
        return {"mean": None, "std": None, "n": 0}
    return {"mean": float(v.mean()), "std": float(v.std(ddof=1)) if v.size > 1 else 0.0, "n": int(v.size)}
