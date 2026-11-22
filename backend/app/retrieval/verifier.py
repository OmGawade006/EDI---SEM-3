"""Semantic verification: compare the query's PREDICTED labels with each candidate's ground-truth labels.

semantic(q, c) = soft-Jaccard(p_q, y_c) = <p, y> / (sum(p) + |y| - <p, y>)   in [0, 1]
fused          = similarity + weight * semantic            (re-ranks only the top-M by similarity)

The same functions are used by the live engine and by ``scripts/evaluate.py`` (ablation C), so the
offline numbers describe the served behaviour. ``weight`` is tuned on VAL only (see evaluate.py).
"""

from __future__ import annotations

import numpy as np

DEFAULT_RERANK_DEPTH = 50   # M: candidates (by similarity) that verification may re-order
DEFAULT_WEIGHT = 0.5        # used only when no tuned weight artifact exists (flagged in the trace)
PREDICTION_THRESHOLD = 0.5  # probability above which a predicted label is shown as evidence


def soft_jaccard(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Pairwise soft Jaccard. ``p`` (Q, C) probabilities, ``y`` (G, C) binary -> (Q, G); 0 if both empty."""
    p = np.asarray(p, dtype=np.float64)
    y = (np.asarray(y) > 0).astype(np.float64)
    inter = p @ y.T
    union = p.sum(1)[:, None] + y.sum(1)[None, :] - inter
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.where(union > 1e-12, inter / union, 0.0)
    return out


def fuse(similarity: np.ndarray, semantic: np.ndarray, weight: float) -> np.ndarray:
    return np.asarray(similarity, dtype=np.float64) + float(weight) * np.asarray(semantic, dtype=np.float64)


def rerank_order(similarity: np.ndarray, semantic: np.ndarray | None, weight: float) -> np.ndarray:
    """Order (descending fused score; ties keep similarity order) of a candidate list (..., M)."""
    fused = fuse(similarity, semantic, weight) if semantic is not None else np.asarray(similarity, dtype=np.float64)
    return np.argsort(-fused, axis=-1, kind="stable")


def predicted_labels(probs: np.ndarray, names: tuple[str, ...], threshold: float = PREDICTION_THRESHOLD) -> list[str]:
    """Label names whose probability >= threshold, most probable first."""
    order = np.argsort(-probs)
    return [names[i] for i in order if probs[i] >= threshold]
