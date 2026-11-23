"""Evaluation protocol (SPEC section 7.4): gallery/query construction and per-query metric computation.

Definitions (all on one split; the headline uses the grouped_v1 TEST split)
-------------------------------------------------------------------------
* Gallery of a mode ``q -> t`` = split patches with usable ``t`` features (missing-B03 patches never have
  usable S2 features, so they are out of every S2 gallery and are not S2 queries).
* Queries: patches with usable ``q`` features; for cross-modal modes also with usable ``t`` features, so
  that the exact pair exists in the gallery.
* Same-modal modes: the query itself and every gallery patch within 1.3 km of the query are excluded.
  Cross-modal modes exclude nothing (the exact pair is the R1 target).
* R1 (cross-modal): rank of the exact pair -> ``pair_recall@{1,5,10}``, ``pair_mrr``.
  Rank = 1 + number of gallery items with a strictly higher score (ties are not penalised).
* R2 (all modes): relevant iff the candidate shares >= 1 BEN-19 label with the query ->
  ``precision@K``, ``recall@K``, ``f1@K``, ``map@K`` for K in {5,10,20} and ``ndcg@10`` (gain = Jaccard).
  Only labeled patches take part in R2 (queries and gallery).
* R2 strict (``strict_*`` metrics): relevant iff Jaccard(label sets) >= 0.5 (``--strict-jaccard``).
  ``base_rate`` / ``strict_base_rate`` = mean over queries of the relevant fraction of the gallery (chance).
* Optional semantic verification (ablation C) re-orders the top-M by similarity with
  ``similarity + w * soft_jaccard(predicted_query_labels, candidate_labels)``.
  ``verify_labels`` selects where ``candidate_labels`` come from:
  - ``"catalog"`` (default, config C): the candidate's catalogue BEN-19 labels. These are ALSO the relevance
    labels, so this variant is circular / optimistic for the semantic metrics.
  - ``"predicted"`` (config C'): the label head's prediction for the candidate in its own (target) modality,
    binarised at ``PRED_LABEL_THRESHOLD`` (top-1 label kept if none passes). No candidate ground truth is used
    by the ranking; ground truth is only used to score it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from app.evaluation import metrics as M
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH, PREDICTION_THRESHOLD, rerank_order, soft_jaccard
from app.training.data import FeatureSet
from app.training.heads import SAME_LOCATION_KM

K_VALUES: tuple[int, ...] = (5, 10, 20)
NDCG_K = 10
PAIR_KS: tuple[int, ...] = (1, 5, 10)
MODES: tuple[tuple[str, str], ...] = (("s1", "s1"), ("s1", "s2"), ("s2", "s1"), ("s2", "s2"))
CONFIDENCE_TOP_K = 10
STRICT_JACCARD = 0.5  # strict relevance: Jaccard(query labels, candidate labels) >= this
VERIFY_LABEL_SOURCES: tuple[str, ...] = ("catalog", "predicted")
PRED_LABEL_THRESHOLD = PREDICTION_THRESHOLD  # 0.5, same threshold the live engine uses to show predicted labels


def predicted_label_sets(probs: np.ndarray, threshold: float = PRED_LABEL_THRESHOLD) -> np.ndarray:
    """Binary (N, C) label sets from label-head probabilities: p >= threshold; rows with no label above the
    threshold keep their single most probable label (every BEN-19 labelled patch has >= 1 label)."""
    p = np.asarray(probs, dtype=np.float64)
    y = (p >= threshold).astype(np.float32)
    if p.size:
        empty = y.sum(axis=1) == 0
        if empty.any():
            y[np.flatnonzero(empty), p[empty].argmax(axis=1)] = 1.0
    return y


def candidate_labels(
    fs: FeatureSet, probs: dict[str, np.ndarray] | None, target_mod: str, rows: np.ndarray, verify_labels: str = "catalog",
) -> np.ndarray:
    """Candidate label sets used by semantic verification (NOT by scoring): catalogue labels or predicted ones."""
    if verify_labels == "catalog":
        return fs.y19[rows]
    if verify_labels == "predicted":
        if probs is None:
            raise ValueError("verify_labels='predicted' needs label probabilities")
        return predicted_label_sets(probs[target_mod][rows])
    raise ValueError(f"unknown verify_labels {verify_labels!r}; choose from {VERIFY_LABEL_SOURCES}")


def mode_kind(query: str, target: str) -> str:
    return "same_modal" if query == target else "cross_modal"


def haversine_matrix(lat_a: np.ndarray, lon_a: np.ndarray, lat_b: np.ndarray, lon_b: np.ndarray) -> np.ndarray:
    from app.data.geo import haversine_km

    return haversine_km(lat_a[:, None], lon_a[:, None], lat_b[None, :], lon_b[None, :])


@dataclass
class ModeData:
    query_mod: str
    target_mod: str
    query_rows: np.ndarray    # (Q,) global row indices
    gallery_rows: np.ndarray  # (G,) global row indices
    exclude: np.ndarray       # (Q, G) bool, True = removed from this query's gallery
    pair_col: np.ndarray      # (Q,) gallery column of the exact pair (-1 for same-modal)

    @property
    def kind(self) -> str:
        return mode_kind(self.query_mod, self.target_mod)


def build_mode(
    fs: FeatureSet,
    query_mod: str,
    target_mod: str,
    split: str,
    require_labels: bool = False,
    same_location_km: float = SAME_LOCATION_KM,
) -> ModeData:
    """Construct queries, gallery and exclusions for one mode on ``split`` (see module docstring)."""
    in_split = fs.split == split
    if require_labels:
        in_split = in_split & fs.has_labels
    gal_mask = in_split & fs.has(target_mod)
    q_mask = in_split & fs.has(query_mod)
    if query_mod != target_mod:
        q_mask &= fs.has(target_mod)
    gallery = np.flatnonzero(gal_mask)
    queries = np.flatnonzero(q_mask)
    if query_mod == target_mod:
        dist = haversine_matrix(fs.lat[queries], fs.lon[queries], fs.lat[gallery], fs.lon[gallery])
        exclude = dist <= same_location_km  # includes the query itself (distance 0)
        exclude |= queries[:, None] == gallery[None, :]
        pair_col = np.full(len(queries), -1, dtype=np.int64)
    else:
        exclude = np.zeros((len(queries), len(gallery)), dtype=bool)
        pos = {int(r): i for i, r in enumerate(gallery)}
        pair_col = np.array([pos[int(r)] for r in queries], dtype=np.int64)
    return ModeData(query_mod, target_mod, queries, gallery, exclude, pair_col)


def similarity(emb: dict[str, np.ndarray], md: ModeData) -> np.ndarray:
    """(Q, G) cosine/inner-product scores from L2-normalised embeddings (row-aligned with the FeatureSet)."""
    return (emb[md.query_mod][md.query_rows] @ emb[md.target_mod][md.gallery_rows].T).astype(np.float32)


# ---------------------------------------------------------------- ranking
@dataclass
class Ranking:
    """Top-M candidates per query in final (fused) order. ``valid`` marks real (non-excluded) candidates."""

    cand: np.ndarray            # (Q, M) gallery columns
    sim: np.ndarray             # (Q, M)
    sem: np.ndarray | None      # (Q, M) semantic scores or None
    fused: np.ndarray           # (Q, M)
    valid: np.ndarray           # (Q, M) bool


def rank_candidates(
    sim: np.ndarray,
    exclude: np.ndarray,
    sem_matrix: np.ndarray | None = None,
    weight: float = 0.0,
    depth: int = DEFAULT_RERANK_DEPTH,
) -> Ranking:
    """Top-``depth`` by similarity, then (optionally) re-ordered by ``sim + weight * sem``."""
    masked = np.where(exclude, -np.inf, sim.astype(np.float64))
    g = masked.shape[1]
    m = min(depth, g)
    part = np.argpartition(-masked, m - 1, axis=1)[:, :m] if m < g else np.tile(np.arange(g), (masked.shape[0], 1))
    top_sim = np.take_along_axis(masked, part, axis=1)
    order = np.argsort(-top_sim, axis=1, kind="stable")
    cand = np.take_along_axis(part, order, axis=1)
    top_sim = np.take_along_axis(top_sim, order, axis=1)
    sem = np.take_along_axis(sem_matrix, cand, axis=1) if sem_matrix is not None else None
    if sem is not None:
        o2 = rerank_order(np.where(np.isfinite(top_sim), top_sim, -1e9), sem, weight)
        cand = np.take_along_axis(cand, o2, axis=1)
        top_sim = np.take_along_axis(top_sim, o2, axis=1)
        sem = np.take_along_axis(sem, o2, axis=1)
    valid = np.isfinite(top_sim)
    fused = top_sim + (weight * sem if sem is not None else 0.0)
    return Ranking(cand=cand, sim=top_sim, sem=sem, fused=fused, valid=valid)


def pair_ranks(sim: np.ndarray, md: ModeData, ranking: Ranking | None = None) -> np.ndarray:
    """1-based rank of the exact pair per query. With ``ranking`` (verification) a pair inside the re-ranked
    top-M takes its position there; otherwise the plain similarity rank is used."""
    masked = np.where(md.exclude, -np.inf, sim.astype(np.float64))
    true = masked[np.arange(len(md.query_rows)), md.pair_col]
    base = 1.0 + (masked > true[:, None]).sum(axis=1)
    if ranking is None:
        return base
    hit = ranking.cand == md.pair_col[:, None]
    found = hit.any(axis=1)
    pos = hit.argmax(axis=1) + 1.0
    return np.where(found, pos, base)


# ---------------------------------------------------------------- per-query metrics
def pair_metrics(ranks: np.ndarray) -> dict[str, np.ndarray]:
    out = {f"pair_recall@{k}": M.pair_recall_at_k(ranks, k) for k in PAIR_KS}
    out["pair_mrr"] = M.reciprocal_rank(ranks)
    return out


def semantic_metrics(
    ranking: Ranking, md: ModeData, y_query: np.ndarray, y_gallery: np.ndarray,
    strict_jaccard: float = STRICT_JACCARD,
) -> dict[str, np.ndarray]:
    """R2 metrics per query (any shared label) plus ``strict_*`` metrics (label Jaccard >= ``strict_jaccard``)
    and the per-query chance levels ``base_rate`` / ``strict_base_rate``.
    ``y_*`` are binary label matrices for the mode's queries/gallery."""
    kmax = max(max(K_VALUES), NDCG_K)
    shared = ((y_query @ y_gallery.T) > 0) & ~md.exclude
    n_rel = shared.sum(axis=1)
    cand = ranking.cand[:, :kmax]
    valid = ranking.valid[:, :kmax]
    rel = np.take_along_axis(shared, cand, axis=1) & valid
    jac = M.jaccard_matrix(y_query, y_gallery)
    jac = np.where(md.exclude, 0.0, jac)
    gain = np.take_along_axis(jac, cand, axis=1) * valid
    ideal = -np.sort(-jac, axis=1)[:, :kmax]
    out: dict[str, np.ndarray] = {}
    for k in K_VALUES:
        out[f"precision@{k}"] = M.precision_at_k(rel, k)
        out[f"recall@{k}"] = M.recall_at_k(rel, n_rel, k)
        out[f"f1@{k}"] = M.f1_at_k(rel, n_rel, k)
        out[f"map@{k}"] = M.average_precision_at_k(rel, n_rel, k)
    out[f"ndcg@{NDCG_K}"] = M.ndcg_at_k(gain, ideal, NDCG_K)
    # strict relevance: Jaccard(label sets) >= threshold (never true for excluded items: jac was zeroed)
    strict = (jac >= strict_jaccard) & ~md.exclude
    n_strict = strict.sum(axis=1)
    srel = np.take_along_axis(strict, cand, axis=1) & valid
    for k in K_VALUES:
        out[f"strict_precision@{k}"] = M.precision_at_k(srel, k)
        out[f"strict_recall@{k}"] = M.recall_at_k(srel, n_strict, k)
        out[f"strict_f1@{k}"] = M.f1_at_k(srel, n_strict, k)
        out[f"strict_map@{k}"] = M.average_precision_at_k(srel, n_strict, k)
    # chance level: fraction of the (non-excluded) gallery that is relevant, per query
    avail = (~md.exclude).sum(axis=1).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        out["base_rate"] = np.where(avail > 0, n_rel / avail, np.nan)
        out["strict_base_rate"] = np.where(avail > 0, n_strict / avail, np.nan)
    return out


@dataclass
class ModeResult:
    query_mod: str
    target_mod: str
    n_pair_queries: int
    n_sem_queries: int
    gallery_size: int
    pair: dict[str, np.ndarray]       # empty for same-modal
    semantic: dict[str, np.ndarray]
    sem_ranking: Ranking | None
    sem_rel: np.ndarray | None        # (Q, M) bool relevance of ranked candidates (for confidence fitting)

    @property
    def kind(self) -> str:
        return mode_kind(self.query_mod, self.target_mod)


def evaluate_mode(
    fs: FeatureSet,
    query_mod: str,
    target_mod: str,
    split: str,
    emb: dict[str, np.ndarray],
    probs: dict[str, np.ndarray] | None = None,
    weight: float | None = None,
    depth: int = DEFAULT_RERANK_DEPTH,
    strict_jaccard: float = STRICT_JACCARD,
    verify_labels: str = "catalog",
) -> ModeResult:
    """Evaluate one mode. ``probs`` (modality -> (N, 19) label probabilities) and ``weight`` enable semantic
    verification; with ``weight=None`` the ranking is the plain similarity ranking. ``verify_labels`` picks the
    candidate label source of the verifier ("catalog" = config C, "predicted" = config C'); relevance for
    scoring always uses the catalogue labels."""
    if verify_labels not in VERIFY_LABEL_SOURCES:
        raise ValueError(f"unknown verify_labels {verify_labels!r}; choose from {VERIFY_LABEL_SOURCES}")
    use_sem = probs is not None and weight is not None
    pair: dict[str, np.ndarray] = {}
    n_pair = 0
    if query_mod != target_mod:
        md1 = build_mode(fs, query_mod, target_mod, split, require_labels=False)
        n_pair = len(md1.query_rows)
        if n_pair:
            sim1 = similarity(emb, md1)
            rk1 = None
            if use_sem:
                sem1 = soft_jaccard(probs[query_mod][md1.query_rows],
                                    candidate_labels(fs, probs, target_mod, md1.gallery_rows, verify_labels))
                rk1 = rank_candidates(sim1, md1.exclude, sem1, float(weight), depth)
            pair = pair_metrics(pair_ranks(sim1, md1, rk1))
    md2 = build_mode(fs, query_mod, target_mod, split, require_labels=True)
    if len(md2.query_rows) == 0:
        return ModeResult(query_mod, target_mod, n_pair, 0, len(md2.gallery_rows), pair, {}, None, None)
    sim2 = similarity(emb, md2)
    yq, yg = fs.y19[md2.query_rows], fs.y19[md2.gallery_rows]
    sem2 = (soft_jaccard(probs[query_mod][md2.query_rows],
                         candidate_labels(fs, probs, target_mod, md2.gallery_rows, verify_labels))
            if use_sem else None)
    ranking = rank_candidates(sim2, md2.exclude, sem2, float(weight or 0.0), depth)
    semantic = semantic_metrics(ranking, md2, yq, yg, strict_jaccard)
    shared = ((yq @ yg.T) > 0) & ~md2.exclude
    rel = np.take_along_axis(shared, ranking.cand, axis=1) & ranking.valid
    return ModeResult(query_mod, target_mod, n_pair, len(md2.query_rows), len(md2.gallery_rows),
                      pair, semantic, ranking, rel)


def collect_confidence_rows(res: ModeResult, top_k: int = CONFIDENCE_TOP_K) -> dict[str, np.ndarray]:
    """Flatten the top-k of every query into rows [similarity, semantic, rank, margin] + relevance label ``y``.

    margin_i = fused_i - fused_{i+1} (to the next candidate in the re-ranked list); semantic is 0 where no
    verification was applied."""
    rk = res.sem_ranking
    if rk is None:
        z = np.zeros(0)
        return {"similarity": z, "semantic": z, "rank": z, "margin": z, "y": z}
    q, m = rk.cand.shape
    k = min(top_k, m)
    nxt = np.concatenate([rk.fused[:, 1:], rk.fused[:, -1:]], axis=1)
    with np.errstate(invalid="ignore"):
        margin = np.where(np.isfinite(nxt) & np.isfinite(rk.fused), rk.fused - nxt, 0.0)
    sem = rk.sem if rk.sem is not None else np.zeros_like(rk.sim)
    rank = np.tile(np.arange(1, m + 1, dtype=np.float64), (q, 1))
    ok = rk.valid[:, :k]
    sel = lambda a: np.asarray(a, dtype=np.float64)[:, :k][ok]  # noqa: E731
    return {
        "similarity": sel(rk.sim), "semantic": sel(sem), "rank": sel(rank), "margin": sel(margin),
        "y": sel(res.sem_rel.astype(np.float64)),
    }


def semantic_mean_for_tuning(results: list[ModeResult], key: str = "map@10") -> float:
    """Mean over modes of the mean per-query metric (used to tune the verification weight on VAL)."""
    vals = [M.nanmean(r.semantic[key]) for r in results if r.semantic]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")
