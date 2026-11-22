"""Pair selection and per-pair faithfulness evaluation (used by scripts/eval_explanations.py and the tests)."""

from __future__ import annotations

import time
from typing import Any, Sequence

import numpy as np
import torch

from app.explainability import faithfulness as faith
from app.explainability import saliency
from app.explainability.model import LiveModel

SIDE_NAMES = {"query": "q", "candidate": "c"}


def evaluate_pair(model: LiveModel, q_mod: str, raw_q: np.ndarray, c_mod: str, raw_c: np.ndarray,
                  methods: Sequence[str] = saliency.ALL_METHODS, sides: Sequence[str] = ("candidate", "query"),
                  ig_steps: int = saliency.IG_STEPS, faith_steps: int = faith.STEPS, seed: int = 0,
                  keep_maps: bool = False, batch: int = 4) -> dict[str, Any]:
    """Saliency + deletion/insertion faithfulness of every method for one (query, candidate) pair.

    Each side is perturbed on its own while the other side's embedding stays fixed. Returns
    ``{"score", "sides": {side: {method: {...}}}}`` (+ ``"maps"`` when ``keep_maps``)."""
    u = {"q": model.to_u(q_mod, raw_q)[0], "c": model.to_u(c_mod, raw_c)[0]}
    out: dict[str, Any] = {"score": model.pair_score(q_mod, u["q"], c_mod, u["c"]), "sides": {}, "maps": {}}
    spec = {"query": (q_mod, c_mod, "q", "c"), "candidate": (c_mod, q_mod, "c", "q")}
    for side in sides:
        mod, other_mod, key, other_key = spec[side]
        fn = model.score_fn(mod, other_mod, u[other_key])
        base = model.baseline(mod)
        ends = faith.curve_scores(fn, torch.stack([u[key], base]), batch=2)
        s_full, s_base = float(ends[0]), float(ends[1])
        res: dict[str, Any] = {}
        for method in methods:
            t0 = time.perf_counter()
            m = saliency.compute(method, fn, u[key], base, seed=seed, ig_steps=ig_steps, batch=batch)
            t1 = time.perf_counter()
            f = faith.faithfulness(fn, u[key], base, m, steps=faith_steps, batch=8, s_full=s_full, s_base=s_base)
            t2 = time.perf_counter()
            res[method] = {
                "deletion_auc": f["deletion_auc"], "insertion_auc": f["insertion_auc"],
                "score_full": f["score_full"], "score_baseline": f["score_baseline"],
                "deletion_curve": f["deletion_curve"], "insertion_curve": f["insertion_curve"],
                "saliency_s": t1 - t0, "faithfulness_s": t2 - t1,
                "map_finite": bool(np.isfinite(m).all()), "map_max_abs": float(np.abs(m).max()),
            }
            if keep_maps:
                out["maps"].setdefault(side, {})[method] = m
        out["sides"][side] = res
    if not keep_maps:
        out.pop("maps")
    return out


def select_pairs(test_patch_ids: Sequence[str], s1_vecs: np.ndarray, s2_vecs: np.ndarray, s1_ids: Sequence[str],
                 s2_ids: Sequence[str], n_queries: int, seed: int = 0) -> list[dict[str, Any]]:
    """Deterministic cross-modal pair list.

    ``n_queries`` test patches (present in both indexes) are drawn with a seeded shuffle; the first half become
    s1->s2 queries, the second half s2->s1 queries (disjoint patches). Each query yields its TRUE counterpart pair
    and, if different, the top-1 pair retrieved from the whole live gallery (cosine on the index vectors)."""
    pos1 = {p: i for i, p in enumerate(s1_ids)}
    pos2 = {p: i for i, p in enumerate(s2_ids)}
    pool = [p for p in test_patch_ids if p in pos1 and p in pos2]
    order = np.random.default_rng(seed).permutation(len(pool))
    chosen = [pool[i] for i in order[:n_queries]]
    n_a = (len(chosen) + 1) // 2
    pairs: list[dict[str, Any]] = []
    for k, pid in enumerate(chosen):
        q_mod, c_mod = ("s1", "s2") if k < n_a else ("s2", "s1")
        qv = (s1_vecs if q_mod == "s1" else s2_vecs)[(pos1 if q_mod == "s1" else pos2)[pid]]
        gal, gal_ids = (s2_vecs, s2_ids) if c_mod == "s2" else (s1_vecs, s1_ids)
        top = gal_ids[int(np.argmax(gal @ qv))]
        pairs.append({"query": pid, "q_mod": q_mod, "candidate": pid, "c_mod": c_mod, "kind": "true"})
        if top != pid:
            pairs.append({"query": pid, "q_mod": q_mod, "candidate": top, "c_mod": c_mod, "kind": "top1"})
    for i, p in enumerate(pairs):
        p["index"] = i
    return pairs
