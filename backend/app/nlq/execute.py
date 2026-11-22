"""Plan execution (SPEC 7.9) on the live retrieval index. Nothing here is learned from the text: scores are the
index's model-predicted label probabilities (``label_probs_<mod>.npy``) or the normal image-retrieval engine.

Label search: candidates = patches of the target modality (default s2) passing the season/region filters;
score = mean predicted probability of the include classes minus the max predicted probability of any exclude class;
patches whose predicted probability for an exclude class exceeds EXCLUDE_HARD_THRESHOLD are removed outright.

Patch-similarity mode (``similar_to_patch_id``): engine.search (same scoring as the image console) with the season
filter; the region, include/exclude classes are applied as post-filters over the engine's top-50 pool, so fewer than
top_k rows can come back (stated in the trace).
"""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from app.core.errors import AppError
from app.data.labels import BEN19
from app.nlq.schema import QueryPlan
from app.retrieval.verifier import PREDICTION_THRESHOLD

EXCLUDE_HARD_THRESHOLD = 0.5
CLASS_INDEX = {c: i for i, c in enumerate(BEN19)}
NO_CONFIDENCE_NOTE = "not calibrated for text queries"


def _stage(name: str, t0: float, note: str, status: str = "executed") -> dict[str, Any]:
    return {"name": name, "status": status, "ms": round((time.perf_counter() - t0) * 1000, 3), "note": note}


def resolve_patch(engine: Any, patch_id: str) -> tuple[str, str] | None:
    """(s2 patch id, query modality) for an S2 id or an S1 id; None if the catalog does not know it."""
    row = engine.catalog.get(patch_id)
    if row is not None:
        return row["patch_id"], "s2"
    for r in engine.meta["s1"]["rows"]:
        if r.get("patch_id_s1") == patch_id:
            return r["patch_id"], "s1"
    return None


def _explanation(p: np.ndarray, plan: QueryPlan) -> str:
    named = [(c, float(p[CLASS_INDEX[c]])) for c in plan.include_classes]
    extra = [(BEN19[j], float(p[j])) for j in np.argsort(-p)[:5]
             if p[j] >= PREDICTION_THRESHOLD and BEN19[j] not in plan.include_classes]
    shown = named + extra[:3]
    if not shown:
        return "Model predicts no class above 0.50 for this patch."
    return "Model predicts " + ", ".join(f"{c} ({v:.2f})" for c, v in shown) + " for this patch."


def _region_mask(lat: np.ndarray, lon: np.ndarray, plan: QueryPlan) -> np.ndarray:
    r = plan.region
    if r is None:
        return np.ones(len(lat), dtype=bool)
    return (lat >= r.lat_min) & (lat <= r.lat_max) & (lon >= r.lon_min) & (lon <= r.lon_max)


def _label_search(engine: Any, plan: QueryPlan, split: str | None) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    stages: list[dict[str, Any]] = []
    if not plan.include_classes:
        raise AppError("NLQ_NO_CRITERIA", "The plan has no classes to search for. Add at least one class "
                       "(or a similar-to patch id).", status=422)
    mod = plan.target_modality or "s2"
    gm = engine.meta[mod]
    probs = engine.label_probs[mod]
    n = probs.shape[0]

    t0 = time.perf_counter()
    allow = np.ones(n, dtype=bool)
    notes: list[str] = []
    if plan.season:
        allow &= np.isin(gm["season"], list(plan.season))
        notes.append("season " + "/".join(plan.season))
    if plan.region is not None:
        allow &= _region_mask(gm["lat"], gm["lon"], plan)
        notes.append(f"region {plan.region.name} (approximate bounding box)")
    if split is not None:
        sp = np.array([r.get("split") for r in gm["rows"]], dtype=object)
        allow &= sp == split
        notes.append(f"split {split}")
    inc = [CLASS_INDEX[c] for c in plan.include_classes]
    exc = [CLASS_INDEX[c] for c in plan.exclude_classes]
    n_before_excl = int(allow.sum())
    if exc:
        allow &= probs[:, exc].max(axis=1) <= EXCLUDE_HARD_THRESHOLD
        notes.append(f"hard-excluded predicted p>{EXCLUDE_HARD_THRESHOLD:g} for {len(exc)} class(es)")
    n_cand = int(allow.sum())
    stages.append(_stage("filter", t0, f"{n_cand} of {n} {mod.upper()} patches pass"
                         + (": " + "; ".join(notes) if notes else " (no filters)")
                         + (f" ({n_before_excl - n_cand} removed by exclusions)" if exc else "")))

    t0 = time.perf_counter()
    score = probs[:, inc].mean(axis=1).astype(np.float64)
    if exc:
        score = score - probs[:, exc].max(axis=1)
    score = np.where(allow, score, -np.inf)
    order = np.argsort(-score, kind="stable")[: min(plan.top_k, n_cand)]
    stages.append(_stage("rank", t0, "score = mean predicted p(include) - max predicted p(exclude); "
                         f"index {engine.version}"))

    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    for rank, g in enumerate(order, start=1):
        g = int(g)
        row = gm["rows"][g]
        labels = row.get("labels_19")
        results.append({
            "rank": rank, "patch_id": row["patch_id"], "modality": mod,
            "lat": float(row["lat"]), "lon": float(row["lon"]), "labels_19": labels,
            "scores": {"similarity": float(score[g]), "semantic": None, "fused": None},
            "confidence": None,
            "evidence": {"shared_labels": [c for c in plan.include_classes if labels and c in labels],
                         "predicted_query_labels": None},
            "explanation": _explanation(probs[g], plan),
        })
    stages.append(_stage("explain", t0, "deterministic template from predicted probabilities; "
                         "confidence omitted: " + NO_CONFIDENCE_NOTE))
    return results, n_cand, stages


def _similar_search(engine: Any, plan: QueryPlan) -> tuple[list[dict[str, Any]], int, list[dict[str, Any]]]:
    stages: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    res = resolve_patch(engine, plan.similar_to_patch_id or "")
    if res is None:
        raise AppError("PATCH_NOT_FOUND", f"Unknown patch id {plan.similar_to_patch_id!r}.", status=404,
                       detail={"patch_id": plan.similar_to_patch_id})
    pid, qmod = res
    tmod = plan.target_modality or qmod
    filters = {"season": list(plan.season) or None, "exclude_same_location": qmod == tmod}
    out = engine.search(pid, qmod, tmod, top_k=50, filters=filters, options={"semantic_verification": True, "explain": True})
    pool = out["results"]
    stages.append(_stage("filter", t0, f"image retrieval {qmod.upper()}->{tmod.upper()} for {pid}; pool of {len(pool)} "
                         "(engine top-50)" + (f"; season {'/'.join(plan.season)}" if plan.season else "")))

    t0 = time.perf_counter()
    gm = engine.meta[tmod]
    probs = engine.label_probs[tmod] if engine.label_probs is not None else None
    keep: list[dict[str, Any]] = []
    for r in pool:
        pos = engine.pos[tmod][r["patch_id"]]
        if plan.region is not None:
            reg = plan.region
            if not (reg.lat_min <= r["lat"] <= reg.lat_max and reg.lon_min <= r["lon"] <= reg.lon_max):
                continue
        if probs is not None:
            if any(probs[pos, CLASS_INDEX[c]] > EXCLUDE_HARD_THRESHOLD for c in plan.exclude_classes):
                continue
            if any(probs[pos, CLASS_INDEX[c]] < PREDICTION_THRESHOLD for c in plan.include_classes):
                continue
        keep.append(r)
    n_cand = len(keep)
    keep = keep[: plan.top_k]
    for i, r in enumerate(keep, start=1):
        r["rank"] = i
    stages.append(_stage("rank", t0, "kept the engine's fused ranking; post-filters: "
                         + ("; ".join(x for x in [
                             f"region {plan.region.name}" if plan.region else "",
                             "exclude classes p<=0.5" if plan.exclude_classes else "",
                             "include classes p>=0.5" if plan.include_classes else ""] if x) or "none")))
    stages.append({"name": "explain", "status": "executed", "ms": None,
                   "note": "engine template explanations (image-retrieval scores and calibrated confidence)"})
    return keep, n_cand, stages


def execute_plan(engine: Any, plan: QueryPlan, *, split: str | None = None) -> dict[str, Any]:
    """Run a plan. ``split`` (evaluation only) restricts label-search candidates to one catalog split."""
    if engine is None:
        raise AppError("INDEX_NOT_BUILT", "No retrieval index has been built yet.", status=503)
    if engine.label_probs is None:
        raise AppError("NLQ_UNAVAILABLE", "The active index has no label head, so text queries cannot be scored.",
                       status=503)
    t0 = time.perf_counter()
    stages = [_stage("plan", t0, f"parser={plan.parser}; {plan.summary}"[:300])]
    if plan.similar_to_patch_id:
        results, n_cand, rest = _similar_search(engine, plan)
    else:
        results, n_cand, rest = _label_search(engine, plan, split)
    return {"plan": plan, "results": results, "n_candidates": n_cand, "trace": {"stages": stages + rest},
            "index": {"version": engine.version, "built_at": engine.built_at}}
