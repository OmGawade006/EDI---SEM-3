"""Cluster bootstrap statistics for the explanation faithfulness report.

Pairs that share a query are not independent (true counterpart + top-1), so confidence intervals resample whole
QUERIES (clusters), not pairs."""

from __future__ import annotations

import numpy as np


def cluster_bootstrap_mean(values: np.ndarray, groups: np.ndarray, n_boot: int = 1000, alpha: float = 0.05,
                           seed: int = 0) -> dict[str, float | int | None]:
    """Mean of ``values`` (NaN ignored) with a percentile CI from resampling groups with replacement."""
    v = np.asarray(values, dtype=np.float64)
    g = np.asarray(groups)
    ok = ~np.isnan(v)
    if not ok.any():
        return {"value": None, "ci_low": None, "ci_high": None, "n": 0}
    v, g = v[ok], g[ok]
    value = float(v.mean())
    uniq, inv = np.unique(g, return_inverse=True)
    sums = np.bincount(inv, weights=v, minlength=len(uniq))
    cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
    if n_boot <= 0 or len(uniq) < 2:
        return {"value": value, "ci_low": None, "ci_high": None, "n": int(v.size)}
    idx = np.random.default_rng(seed).integers(0, len(uniq), size=(n_boot, len(uniq)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {"value": value, "ci_low": float(lo), "ci_high": float(hi), "n": int(v.size)}


def _col(records: list[dict], side: str, method: str, key: str) -> np.ndarray:
    out = []
    for r in records:
        v = r["sides"].get(side, {}).get(method, {}).get(key)
        out.append(np.nan if v is None else v)
    return np.asarray(out, dtype=np.float64)


def aggregate(records: list[dict], methods: list[str], n_boot: int = 1000, seed: int = 0) -> list[dict]:
    """Per-method report rows from per-pair records (each ``{"query", "q_mod", "kind", "sides": {...}}``).

    Headline numbers are for the CANDIDATE side; the query side is reported under ``query_side`` when present.
    ``paired_vs_random`` compares every method with ``random`` pair by pair on the same side."""
    groups = np.asarray([r["query"] + "|" + r["q_mod"] for r in records])
    sides_present = [s for s in ("candidate", "query") if any(s in r["sides"] for r in records)]
    rows = []
    for m in methods:
        row: dict = {"method": m}
        for side in sides_present:
            blk: dict = {}
            for key in ("deletion_auc", "insertion_auc"):
                blk[key] = cluster_bootstrap_mean(_col(records, side, m, key), groups, n_boot, seed=seed)
            if m != "random" and "random" in methods:
                blk["paired_vs_random"] = {
                    key: paired_difference(_col(records, side, m, key), _col(records, side, "random", key), groups,
                                           n_boot, seed=seed)
                    for key in ("deletion_auc", "insertion_auc")
                }
            blk["saliency_s_mean"] = _mean(_col(records, side, m, "saliency_s"))
            blk["faithfulness_s_mean"] = _mean(_col(records, side, m, "faithfulness_s"))
            if side == "candidate":
                row.update(blk)
                row["by_kind"] = {
                    kind: {k: cluster_bootstrap_mean(_col([r for r in records if r["kind"] == kind], side, m, k),
                                                     np.asarray([r["query"] for r in records if r["kind"] == kind]),
                                                     n_boot=0)
                           for k in ("deletion_auc", "insertion_auc")}
                    for kind in sorted({r["kind"] for r in records})
                }
            else:
                row["query_side"] = blk
        rows.append(row)
    return rows


def _mean(a: np.ndarray) -> float | None:
    a = a[~np.isnan(a)]
    return float(a.mean()) if a.size else None


def paired_difference(a: np.ndarray, b: np.ndarray, groups: np.ndarray, n_boot: int = 1000, seed: int = 0) -> dict:
    """Paired comparison ``a - b`` (per pair): mean difference with cluster-bootstrap CI, two-sided bootstrap p
    (2 * min(P(mean<=0), P(mean>=0)), floored at 1/n_boot), and the fraction of pairs with a < b / a > b."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    d = a - b
    ci = cluster_bootstrap_mean(d, groups, n_boot=n_boot, seed=seed)
    ok = ~np.isnan(d)
    out = dict(ci)
    out["frac_a_lower"] = float((d[ok] < 0).mean()) if ok.any() else None
    out["frac_a_higher"] = float((d[ok] > 0).mean()) if ok.any() else None
    p = None
    if ok.any() and n_boot > 0 and len(np.unique(np.asarray(groups)[ok])) >= 2:
        g = np.asarray(groups)[ok]
        dv = d[ok]
        uniq, inv = np.unique(g, return_inverse=True)
        sums = np.bincount(inv, weights=dv, minlength=len(uniq))
        cnts = np.bincount(inv, minlength=len(uniq)).astype(np.float64)
        idx = np.random.default_rng(seed + 1).integers(0, len(uniq), size=(n_boot, len(uniq)))
        means = sums[idx].sum(1) / cnts[idx].sum(1)
        p = float(max(2 * min((means <= 0).mean(), (means >= 0).mean()), 1.0 / n_boot))
        p = min(p, 1.0)
    out["p_value"] = p
    return out
