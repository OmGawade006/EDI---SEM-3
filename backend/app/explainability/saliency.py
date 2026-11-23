"""Saliency methods for one side of a (query, candidate) pair (SPEC 7.8).

Every method works on a ``score_fn(images) -> scores``: ``images`` is (B, C, H, W) in the explained side's input
space, ``scores`` is (B,) and differentiable w.r.t. ``images``; the other side's embedding is fixed inside the
score function. ``x`` is one image (C, H, W) and ``baseline`` the reference image of the same shape (the per-band
mean image). Each method returns a float32 (H, W) map. Sign convention: larger = this region raised the match
score more (gradxinput and random are non-negative / uniform by definition).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

ScoreFn = Callable[[torch.Tensor], torch.Tensor]
METHODS = ("gradxinput", "integrated_gradients", "occlusion")
ALL_METHODS = METHODS + ("random",)
EVAL_ONLY_METHODS = ("occlusion10",)  # accepted by compute() for the faithfulness evaluation, not offered in the UI

IG_STEPS = 16
OCCLUSION_PATCH = 20
OCCLUSION_STRIDE = 20


def gradxinput(score_fn: ScoreFn, x: torch.Tensor, baseline: torch.Tensor | None = None) -> np.ndarray:
    """|d score / d x * x| summed over bands (one forward + one backward pass)."""
    xi = x.detach().clone()[None].requires_grad_(True)
    with torch.enable_grad():
        s = score_fn(xi).sum()
        (g,) = torch.autograd.grad(s, xi)
    return (g[0] * x).abs().sum(0).detach().numpy().astype(np.float32)


def integrated_gradients(score_fn: ScoreFn, x: torch.Tensor, baseline: torch.Tensor, steps: int = IG_STEPS,
                         batch: int = 4, return_info: bool = False):
    """Integrated gradients (Sundararajan et al.), midpoint Riemann sum over ``steps`` points of the straight
    path baseline -> x, summed over bands (signed map). ``return_info`` additionally returns the completeness
    check: ``sum(attribution)`` vs ``score(x) - score(baseline)`` (they agree as steps grow)."""
    delta = (x - baseline).detach()
    alphas = (torch.arange(steps, dtype=torch.float32) + 0.5) / steps
    acc = torch.zeros_like(x)
    for i in range(0, steps, batch):
        a = alphas[i: i + batch].view(-1, 1, 1, 1)
        pts = (baseline[None] + a * delta[None]).requires_grad_(True)
        with torch.enable_grad():
            s = score_fn(pts).sum()
            (g,) = torch.autograd.grad(s, pts)
        acc += g.sum(0)
    attr = delta * acc / steps
    m = attr.sum(0).detach().numpy().astype(np.float32)
    if not return_info:
        return m
    with torch.no_grad():
        ends = score_fn(torch.stack([x, baseline]).detach())
    s_x, s_b = float(ends[0]), float(ends[1])
    return m, {"score_x": s_x, "score_baseline": s_b, "sum_attribution": float(attr.sum()),
               "completeness_gap": float(attr.sum()) - (s_x - s_b), "steps": steps}


def occlusion(score_fn: ScoreFn, x: torch.Tensor, baseline: torch.Tensor, patch: int = OCCLUSION_PATCH,
              stride: int = OCCLUSION_STRIDE, batch: int = 8) -> np.ndarray:
    """Slide a ``patch`` x ``patch`` window (all bands) replaced by the baseline; each window's value is the
    score drop ``score(x) - score(occluded)``; overlapping windows are averaged per pixel. With the defaults
    (20 px, stride 20) on a 120 px image this is the 6 x 6 grid of the spec."""
    _, h, w = x.shape
    rows = list(range(0, h - patch + 1, stride))
    cols = list(range(0, w - patch + 1, stride))
    boxes = [(r, c) for r in rows for c in cols]
    with torch.no_grad():
        s0 = float(score_fn(x[None].detach())[0])
        drops = []
        for i in range(0, len(boxes), batch):
            chunk = boxes[i: i + batch]
            xs = x[None].detach().repeat(len(chunk), 1, 1, 1)
            for k, (r, c) in enumerate(chunk):
                xs[k, :, r: r + patch, c: c + patch] = baseline[:, r: r + patch, c: c + patch]
            drops.extend((s0 - score_fn(xs)).tolist())
    total = np.zeros((h, w), np.float64)
    count = np.zeros((h, w), np.float64)
    for (r, c), d in zip(boxes, drops):
        total[r: r + patch, c: c + patch] += d
        count[r: r + patch, c: c + patch] += 1
    return (total / np.maximum(count, 1)).astype(np.float32)


def random_map(shape: tuple[int, int] = (120, 120), seed: int = 0) -> np.ndarray:
    """Uniform noise map (faithfulness baseline only; never shown in the UI)."""
    return np.random.default_rng(seed).random(shape).astype(np.float32)


def compute(method: str, score_fn: ScoreFn, x: torch.Tensor, baseline: torch.Tensor, seed: int = 0,
            ig_steps: int = IG_STEPS, batch: int = 4) -> np.ndarray:
    if method == "gradxinput":
        return gradxinput(score_fn, x, baseline)
    if method == "integrated_gradients":
        return integrated_gradients(score_fn, x, baseline, steps=ig_steps, batch=batch)
    if method == "occlusion":
        return occlusion(score_fn, x, baseline, batch=2 * batch)
    if method == "occlusion10":  # finer evaluation-only variant: 10 px windows, stride 10 (12 x 12 grid)
        return occlusion(score_fn, x, baseline, patch=10, stride=10, batch=2 * batch)
    if method == "random":
        return random_map(tuple(x.shape[-2:]), seed)
    raise ValueError(f"unknown method {method!r}; choose from {ALL_METHODS}")
