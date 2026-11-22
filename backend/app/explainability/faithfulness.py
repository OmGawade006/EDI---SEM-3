"""Deletion / insertion faithfulness curves (Petsiuk et al., RISE) for one explained side.

Pixels (all bands together) are ordered by saliency, largest first. Deletion replaces the top ``k/steps`` of the
pixels by the baseline image; insertion starts from the baseline image and reveals the top ``k/steps`` pixels of
the real image. The score after each step is recorded (the other side of the pair stays fixed). AUC = trapezoid
area over the fraction axis [0, 1] of ``score / score(unperturbed)``. Lower deletion-AUC and higher
insertion-AUC mean a more faithful map.
"""

from __future__ import annotations

import numpy as np
import torch

from app.explainability.saliency import ScoreFn

STEPS = 20  # 5 % of the pixels per step


def _trapz(y: np.ndarray, dx: float) -> float:
    return float(np.sum((y[1:] + y[:-1]) * 0.5) * dx)


def perturbed_images(x: torch.Tensor, baseline: torch.Tensor, saliency: np.ndarray, mode: str,
                     steps: int = STEPS) -> torch.Tensor:
    """(steps + 1, C, H, W) images; image k has round(k/steps * H*W) pixels deleted (or inserted)."""
    c, h, w = x.shape
    order = np.argsort(-np.asarray(saliency, dtype=np.float64).reshape(-1), kind="stable")
    rank = np.empty(h * w, np.int64)
    rank[order] = np.arange(h * w)                       # rank 0 = most salient pixel
    rank_t = torch.from_numpy(rank.reshape(1, h, w))
    out = []
    for k in range(steps + 1):
        n = int(round(k / steps * h * w))
        top = rank_t < n                                  # (1, H, W) bool: the n most salient pixels
        if mode == "deletion":
            out.append(torch.where(top, baseline, x))
        elif mode == "insertion":
            out.append(torch.where(top, x, baseline))
        else:
            raise ValueError("mode must be 'deletion' or 'insertion'")
    return torch.stack(out).detach()


def curve_scores(score_fn: ScoreFn, imgs: torch.Tensor, batch: int = 8) -> np.ndarray:
    outs = []
    with torch.no_grad():
        for i in range(0, imgs.shape[0], batch):
            outs.append(score_fn(imgs[i: i + batch]).detach().cpu().numpy())
    return np.concatenate(outs).astype(np.float64)


def faithfulness(score_fn: ScoreFn, x: torch.Tensor, baseline: torch.Tensor, saliency: np.ndarray,
                 steps: int = STEPS, batch: int = 8, s_full: float | None = None,
                 s_base: float | None = None) -> dict:
    """Deletion and insertion curves + normalised AUCs for one saliency map.

    ``s_full`` / ``s_base`` (scores of the unperturbed image and of the baseline image) can be passed in when
    they are already known (they are shared by all methods of a pair) to save two forward passes each."""
    di = perturbed_images(x, baseline, saliency, "deletion", steps)
    ii = perturbed_images(x, baseline, saliency, "insertion", steps)
    # endpoints are known: deletion[0] = insertion[-1] = x, deletion[-1] = insertion[0] = baseline
    inner = torch.cat([di[1:-1], ii[1:-1]])
    mid = curve_scores(score_fn, inner, batch)
    if s_full is None or s_base is None:
        ends = curve_scores(score_fn, torch.stack([x.detach(), baseline.detach()]), batch)
        s_full, s_base = float(ends[0]), float(ends[1])
    n = steps - 1
    del_curve = np.concatenate([[s_full], mid[:n], [s_base]])
    ins_curve = np.concatenate([[s_base], mid[n:], [s_full]])
    norm = abs(s_full) > 1e-6
    d_auc = _trapz(del_curve / s_full, 1.0 / steps) if norm else float("nan")
    i_auc = _trapz(ins_curve / s_full, 1.0 / steps) if norm else float("nan")
    return {"deletion_auc": d_auc, "insertion_auc": i_auc, "score_full": float(s_full), "score_baseline": float(s_base),
            "deletion_curve": del_curve.tolist(), "insertion_curve": ins_curve.tolist(), "steps": steps}
