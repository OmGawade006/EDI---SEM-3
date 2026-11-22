"""Calibrated relevance confidence: L2-regularised logistic regression (numpy Newton/IRLS, no sklearn).

Features per returned candidate: [similarity, semantic, rank, margin]. Targets: R2 relevance (shares >= 1
BEN-19 label with the query). Fitted on VAL, evaluated (ECE, reliability) on TEST by ``scripts/evaluate.py``.
Two variants are stored because semantic verification can be switched off per request:
``with_semantic`` (4 features) and ``no_semantic`` (3 features, semantic dropped).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

FEATURES_FULL = ("similarity", "semantic", "rank", "margin")
FEATURES_NO_SEM = ("similarity", "rank", "margin")
CONFIDENCE_FILE = "confidence.json"


def feature_matrix(
    similarity: np.ndarray, semantic: np.ndarray | None, rank: np.ndarray, margin: np.ndarray, with_semantic: bool
) -> np.ndarray:
    cols = [similarity]
    if with_semantic:
        cols.append(semantic if semantic is not None else np.zeros_like(similarity))
    cols += [rank, margin]
    return np.stack([np.asarray(c, dtype=np.float64) for c in cols], axis=1)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35, 35)))


@dataclass
class ConfidenceModel:
    feature_names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float
    n_fit: int = 0
    base_rate: float | None = None

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = (np.asarray(X, dtype=np.float64) - self.mean) / self.scale
        return _sigmoid(Z @ self.coef + self.intercept)

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_names": list(self.feature_names), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
            "coef": self.coef.tolist(), "intercept": float(self.intercept), "n_fit": self.n_fit,
            "base_rate": self.base_rate,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConfidenceModel":
        return cls(tuple(d["feature_names"]), np.array(d["mean"]), np.array(d["scale"]), np.array(d["coef"]),
                   float(d["intercept"]), int(d.get("n_fit", 0)), d.get("base_rate"))


def fit_logistic(X: np.ndarray, y: np.ndarray, feature_names: tuple[str, ...], l2: float = 1.0,
                 max_iter: int = 100, tol: float = 1e-8) -> ConfidenceModel:
    """Fit on standardised features by Newton's method with an L2 penalty on the weights (not the bias).

    Degenerate case (all labels equal) yields a constant predictor at the (smoothed) base rate."""
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if X.ndim != 2 or X.shape[0] == 0 or X.shape[0] != y.shape[0]:
        raise ValueError("fit_logistic needs a non-empty (n, d) matrix and matching labels")
    mean = X.mean(axis=0)
    scale = X.std(axis=0)
    scale = np.where(scale < 1e-9, 1.0, scale)
    Z = (X - mean) / scale
    n, d = Z.shape
    A = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(d + 1)
    reg = np.diag([l2] * d + [0.0])
    base = float(y.mean())
    if base in (0.0, 1.0):
        b = float(np.log((base * n + 0.5) / ((1 - base) * n + 0.5)))
        return ConfidenceModel(feature_names, mean, scale, np.zeros(d), b, n, base)
    for _ in range(max_iter):
        p = _sigmoid(A @ w)
        grad = A.T @ (p - y) + reg @ w
        H = A.T @ (A * (p * (1 - p))[:, None]) + reg + 1e-9 * np.eye(d + 1)
        step = np.linalg.solve(H, grad)
        w -= step
        if np.abs(step).max() < tol:
            break
    return ConfidenceModel(feature_names, mean, scale, w[:d], float(w[d]), n, base)


@dataclass
class ConfidenceBundle:
    with_semantic: ConfidenceModel | None
    no_semantic: ConfidenceModel | None

    def pick(self, semantic_available: bool) -> ConfidenceModel | None:
        return self.with_semantic if semantic_available and self.with_semantic is not None else self.no_semantic

    def to_dict(self) -> dict[str, Any]:
        return {
            "with_semantic": self.with_semantic.to_dict() if self.with_semantic else None,
            "no_semantic": self.no_semantic.to_dict() if self.no_semantic else None,
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "ConfidenceBundle":
        f = lambda k: ConfidenceModel.from_dict(d[k]) if d.get(k) else None  # noqa: E731
        return cls(f("with_semantic"), f("no_semantic"))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "ConfidenceBundle | None":
        if not path.is_file():
            return None
        return cls.from_dict(json.loads(path.read_text(encoding="utf-8")))


def fit_bundle(
    rows_plain: dict[str, np.ndarray], rows_semantic: dict[str, np.ndarray] | None = None, l2: float = 1.0
) -> ConfidenceBundle:
    """Fit from rows produced by ``protocol.collect_confidence_rows`` (pooled over modes).

    ``rows_plain``: candidates ranked by similarity only (no verification) -> ``no_semantic`` model.
    ``rows_semantic``: candidates ranked after verification -> ``with_semantic`` model (optional)."""
    X_ns = feature_matrix(rows_plain["similarity"], None, rows_plain["rank"], rows_plain["margin"], False)
    no_sem = fit_logistic(X_ns, rows_plain["y"], FEATURES_NO_SEM, l2)
    sem = None
    if rows_semantic is not None:
        r = rows_semantic
        X = feature_matrix(r["similarity"], r["semantic"], r["rank"], r["margin"], True)
        sem = fit_logistic(X, r["y"], FEATURES_FULL, l2)
    return ConfidenceBundle(sem, no_sem)
