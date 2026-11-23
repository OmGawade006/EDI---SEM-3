"""Re-tune the semantic-verification weight against a LARGE gallery (VAL queries vs VAL + TRAIN gallery).

Why: ``scripts/evaluate.py`` tunes the weight with VAL queries against the 800-patch VAL gallery. The live
console searches all 8,000 patches and the reBEN test gallery has 20k items; on large galleries the label
re-ranking can push the exact cross-modal pair out of the top-10, so a weight tuned on 800 items may be too high.

Protocol (same definitions as app/evaluation/protocol.py, only the gallery changes):
* queries  = grouped_v1 VAL patches (usable query features; cross-modal also need the pair in the gallery);
* gallery  = VAL + TRAIN patches with usable target features (TEST is never touched);
* same-modal modes exclude the query and every gallery item within 1.3 km; cross-modal exclude nothing;
* objective "balanced" = 0.5 * mean_4_modes(strict_map@10) + 0.5 * mean_cross_modes(pair_recall@10)
  (ties -> smaller weight; the selection function is app.evaluation.report.select_weight).
CAVEAT: TRAIN patches were seen by the heads during training. They only act as distractors in the gallery
(no TRAIN patch is ever a query), but their embeddings/label probabilities may be "cleaner" than truly unseen
data, so absolute numbers are not held-out numbers. Only the relative ordering of weights is used.

Usage (from backend/):
    python scripts/tune_verifier_gallery.py --run-id <run_id> [--reference-eval <eval_id>] [--threads 2]
    python scripts/tune_verifier_gallery.py --run-id <run_id> --limit 100 --gallery-limit 1000   # smoke

Writes artifacts/eval/verifier_gallery_<run_id>/{grid.json, verifier.json, report.md}
(+ confidence.json copied from --reference-eval, or refitted with --fit-confidence), so that
``python scripts/build_index.py --run-id <run_id> --eval-id verifier_gallery_<run_id>`` can consume it.
"""

from __future__ import annotations

import argparse
import os
import sys


def _set_threads(argv: list[str]) -> None:
    """Cap BLAS/OpenMP threads before numpy is imported (``--threads N``)."""
    n = None
    for i, a in enumerate(argv):
        if a == "--threads" and i + 1 < len(argv):
            n = argv[i + 1]
        elif a.startswith("--threads="):
            n = a.split("=", 1)[1]
    if n:
        for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ[var] = str(n)


if __name__ == "__main__":
    _set_threads(sys.argv[1:])

import json  # noqa: E402
import shutil  # noqa: E402
import time  # noqa: E402
from datetime import datetime, timezone  # noqa: E402
from typing import Any, Sequence  # noqa: E402

import _common  # noqa: E402,F401
import numpy as np  # noqa: E402

from app.evaluation import metrics as M  # noqa: E402
from app.evaluation import protocol as P  # noqa: E402
from app.evaluation import report as R  # noqa: E402
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH, soft_jaccard  # noqa: E402
from app.training.data import FeatureSet  # noqa: E402
from app.training.heads import SAME_LOCATION_KM  # noqa: E402

DEFAULT_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
REQUIRED_GRID: tuple[float, ...] = (0.0, 0.1, 0.25, 0.5, 0.75, 1.0, 1.5)
OBJECTIVE_NAME = "balanced"
CAVEAT = ("TRAIN patches were seen by the alignment/label heads during training; they are used only as gallery "
          "distractors (never as queries). Absolute numbers are therefore not held-out numbers; only the relative "
          "ordering of the weights is used for the selection. TEST patches are excluded entirely.")


# ---------------------------------------------------------------- protocol (cross-split gallery)
def subset_rows(rows: np.ndarray, limit: int | None, seed: int) -> np.ndarray:
    """Deterministic random subset of ``rows`` (sorted), or all rows if ``limit`` is None/too large."""
    rows = np.asarray(rows)
    if limit is None or limit >= len(rows):
        return rows
    rng = np.random.default_rng(seed)
    return np.sort(rng.choice(rows, size=int(limit), replace=False))


def build_mode_gallery(
    fs: FeatureSet,
    query_mod: str,
    target_mod: str,
    query_rows: np.ndarray,
    gallery_rows: np.ndarray,
    require_labels: bool = False,
    same_location_km: float = SAME_LOCATION_KM,
) -> P.ModeData:
    """Like ``protocol.build_mode`` but with explicit candidate query/gallery row sets (e.g. VAL vs VAL+TRAIN).

    ``query_rows`` / ``gallery_rows`` are candidate global rows; usability (``has_*``, labels) is applied here.
    Cross-modal queries must have their exact pair in the gallery (i.e. be part of ``gallery_rows``)."""
    q = np.asarray(query_rows, dtype=np.int64)
    g = np.asarray(gallery_rows, dtype=np.int64)
    g = g[fs.has(target_mod)[g]]
    q = q[fs.has(query_mod)[q]]
    if require_labels:
        g = g[fs.has_labels[g]]
        q = q[fs.has_labels[q]]
    if query_mod != target_mod:
        q = q[np.isin(q, g)]
    g = np.sort(g)
    q = np.sort(q)
    if query_mod == target_mod:
        dist = P.haversine_matrix(fs.lat[q], fs.lon[q], fs.lat[g], fs.lon[g])
        exclude = dist <= same_location_km
        exclude |= q[:, None] == g[None, :]
        pair_col = np.full(len(q), -1, dtype=np.int64)
    else:
        exclude = np.zeros((len(q), len(g)), dtype=bool)
        pair_col = np.searchsorted(g, q).astype(np.int64)
    return P.ModeData(query_mod, target_mod, q, g, exclude, pair_col)


def _mode_cache(fs: FeatureSet, emb: dict[str, np.ndarray], probs: dict[str, np.ndarray], q: str, t: str,
                query_rows: np.ndarray, gallery_rows: np.ndarray) -> dict[str, Any]:
    """Weight-independent matrices of one mode (similarity + semantic), computed once for the whole grid."""
    c: dict[str, Any] = {"q": q, "t": t, "pair": None}
    if q != t:
        md1 = build_mode_gallery(fs, q, t, query_rows, gallery_rows, require_labels=False)
        if len(md1.query_rows):
            c["pair"] = (md1, P.similarity(emb, md1), soft_jaccard(probs[q][md1.query_rows], fs.y19[md1.gallery_rows]))
    md2 = build_mode_gallery(fs, q, t, query_rows, gallery_rows, require_labels=True)
    c["sem"] = None
    if len(md2.query_rows):
        c["sem"] = (md2, P.similarity(emb, md2), soft_jaccard(probs[q][md2.query_rows], fs.y19[md2.gallery_rows]))
    c["md2"] = md2
    return c


def _eval_cached(fs: FeatureSet, c: dict[str, Any], weight: float, depth: int, strict_jaccard: float) -> P.ModeResult:
    q, t = c["q"], c["t"]
    pair: dict[str, np.ndarray] = {}
    n_pair = 0
    if c["pair"] is not None:
        md1, sim1, sem1 = c["pair"]
        n_pair = len(md1.query_rows)
        rk1 = P.rank_candidates(sim1, md1.exclude, sem1, float(weight), depth)
        pair = P.pair_metrics(P.pair_ranks(sim1, md1, rk1))
    md2 = c["md2"]
    if c["sem"] is None:
        return P.ModeResult(q, t, n_pair, 0, len(md2.gallery_rows), pair, {}, None, None)
    _, sim2, sem2 = c["sem"]
    yq, yg = fs.y19[md2.query_rows], fs.y19[md2.gallery_rows]
    ranking = P.rank_candidates(sim2, md2.exclude, sem2, float(weight), depth)
    semantic = P.semantic_metrics(ranking, md2, yq, yg, strict_jaccard)
    shared = ((yq @ yg.T) > 0) & ~md2.exclude
    rel = np.take_along_axis(shared, ranking.cand, axis=1) & ranking.valid
    return P.ModeResult(q, t, n_pair, len(md2.query_rows), len(md2.gallery_rows), pair, semantic, ranking, rel)


def _plain_result(fs: FeatureSet, c: dict[str, Any], depth: int) -> P.ModeResult | None:
    """Similarity-only ranking (no verification) of the labeled mode, for the no_semantic confidence model."""
    if c["sem"] is None:
        return None
    md2, sim2, _ = c["sem"]
    yq, yg = fs.y19[md2.query_rows], fs.y19[md2.gallery_rows]
    ranking = P.rank_candidates(sim2, md2.exclude, None, 0.0, depth)
    shared = ((yq @ yg.T) > 0) & ~md2.exclude
    rel = np.take_along_axis(shared, ranking.cand, axis=1) & ranking.valid
    return P.ModeResult(c["q"], c["t"], 0, len(md2.query_rows), len(md2.gallery_rows), {}, {}, ranking, rel)


def _mean(vals: list[float]) -> float:
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def tune_gallery_weight(
    fs: FeatureSet,
    emb: dict[str, np.ndarray],
    probs: dict[str, np.ndarray],
    query_rows: np.ndarray,
    gallery_rows: np.ndarray,
    grid: Sequence[float] = DEFAULT_GRID,
    strict_jaccard: float = P.STRICT_JACCARD,
    depth: int = DEFAULT_RERANK_DEPTH,
) -> tuple[float, list[dict[str, Any]]]:
    """Grid-search the verification weight with the balanced objective on (query_rows -> gallery_rows).

    Returns (selected weight, table). Each table row has the same columns as ``report.tune_weight``
    (weight, val_strict_map@10, val_pair_recall@10, val_map@10, objective) plus a per-mode breakdown.
    Modes are processed one at a time (outer loop) so only one mode's (Q, G) matrices are in memory."""
    by_w: dict[float, list[P.ModeResult]] = {float(w): [] for w in grid}
    for q, t in P.MODES:
        c = _mode_cache(fs, emb, probs, q, t, query_rows, gallery_rows)
        for w in by_w:
            by_w[w].append(_eval_cached(fs, c, w, depth, strict_jaccard))
        del c
    table: list[dict[str, Any]] = []
    for w, res in by_w.items():
        smap = P.semantic_mean_for_tuning(res, "strict_map@10")
        prec = _mean([M.nanmean(r.pair["pair_recall@10"]) for r in res if r.pair])
        lmap = P.semantic_mean_for_tuning(res, "map@10")
        per_mode = {}
        for r in res:
            d: dict[str, Any] = {"n_pair_queries": r.n_pair_queries, "n_sem_queries": r.n_sem_queries,
                                 "gallery_size": r.gallery_size}
            for k in ("strict_map@10", "map@10", "strict_precision@10"):
                if r.semantic:
                    d[k] = M.nanmean(r.semantic[k])
            for k in ("pair_recall@1", "pair_recall@10", "pair_mrr"):
                if r.pair:
                    d[k] = M.nanmean(r.pair[k])
            per_mode[R.mode_key(r.query_mod, r.target_mod)] = d
        table.append({"weight": float(w), "val_strict_map@10": smap, "val_pair_recall@10": prec, "val_map@10": lmap,
                      "objective": R.balanced_objective(smap, prec), "per_mode": per_mode})
    return R.select_weight(table, OBJECTIVE_NAME), table


def default_rows(fs: FeatureSet, query_split: str = "val", gallery_splits: Sequence[str] = ("val", "train"),
                 limit: int | None = None, gallery_limit: int | None = None, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """(query rows, gallery rows). ``limit`` subsamples the queries; ``gallery_limit`` subsamples only the
    distractor rows (gallery splits other than the query split), so every query keeps its pair."""
    if "test" in gallery_splits or query_split == "test":
        raise ValueError("TEST must not be used for tuning")
    q = subset_rows(np.flatnonzero(fs.split == query_split), limit, seed)
    extra = np.flatnonzero(np.isin(fs.split, [s for s in gallery_splits if s != query_split]))
    extra = subset_rows(extra, gallery_limit, seed + 1)
    own = np.flatnonzero(fs.split == query_split) if query_split in gallery_splits else np.zeros(0, dtype=np.int64)
    return q, np.sort(np.concatenate([own, extra]).astype(np.int64))


# ---------------------------------------------------------------- report
def render_report(out: dict[str, Any]) -> str:
    def f4(x: Any) -> str:
        return "n/a" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.4f}"

    L = [f"# Verification weight on a large gallery: {out['run_id']}", ""]
    L.append(f"Generated {out['generated_at']} by `scripts/tune_verifier_gallery.py`"
             + (" (**SMOKE / SUBSET RUN - not a full result**)" if out["subset"] else " (full run)") + ".")
    L.append("")
    L.append(f"* Queries: {out['n_query_patches']} {out['query_split'].upper()} patches; gallery: "
             f"{out['n_gallery_patches']} patches from {'+'.join(s.upper() for s in out['gallery_splits'])} (TEST excluded).")
    L.append(f"* Objective (`{OBJECTIVE_NAME}`): {R.OBJECTIVE_FORMULAS[OBJECTIVE_NAME]}; ties -> smaller weight; "
             f"re-rank depth M = {out['rerank_depth']}; strict Jaccard >= {out['strict_jaccard']}.")
    L.append("* Same-modal modes exclude the query and gallery items within 1.3 km; cross-modal modes exclude nothing.")
    L.append(f"* Caveat: {CAVEAT}")
    L.append("")
    L.append(f"Selected weight: **{out['weight']}**"
             + (f" (reference weight from `{out['reference_eval']}`: {out['reference_weight']})"
                if out.get("reference_weight") is not None else ""))
    if out.get("warning"):
        L += ["", out["warning"]]
    L += ["", "| weight | strict mAP@10 (4 modes) | pair R@10 (2 cross) | loose mAP@10 | objective | S1->S2 pair R@10 | S2->S1 pair R@10 | |",
          "|---|---|---|---|---|---|---|---|"]
    for g in out["grid"]:
        pm = g["per_mode"]
        marks = []
        if g["weight"] == out["weight"]:
            marks.append("**selected**")
        if out.get("reference_weight") is not None and g["weight"] == out["reference_weight"]:
            marks.append("reference")
        L.append(f"| {g['weight']} | {f4(g['val_strict_map@10'])} | {f4(g['val_pair_recall@10'])} | {f4(g['val_map@10'])} | "
                 f"{f4(g['objective'])} | {f4(pm.get('s1->s2', {}).get('pair_recall@10'))} | "
                 f"{f4(pm.get('s2->s1', {}).get('pair_recall@10'))} | {' '.join(marks)} |")
    L += ["", "## Applying the weight to the live index", "",
          "Not done by this script. To rebuild the index with this weight (and the confidence model in this dir):", "",
          f"    python scripts/build_index.py --run-id {out['run_id']} --eval-id {out['eval_id']} --version <new_version>", "",
          "build_index.py reads `artifacts/eval/<eval-id>/verifier.json` (`weight`) and `confidence.json`; "
          "add `--no-activate` to build without switching the active index.", ""]
    return "\n".join(L)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-id", required=True, help="heads run id (artifacts/runs/<run_id>)")
    ap.add_argument("--grid", type=float, nargs="+", default=list(DEFAULT_GRID))
    ap.add_argument("--query-split", default="val")
    ap.add_argument("--gallery-splits", default="val,train", help="comma list; 'test' is refused")
    ap.add_argument("--limit", type=int, default=None, help="subsample N query patches (smoke)")
    ap.add_argument("--gallery-limit", type=int, default=None, help="subsample N distractor patches (smoke)")
    ap.add_argument("--seed", type=int, default=0, help="subsampling seed")
    ap.add_argument("--strict-jaccard", type=float, default=P.STRICT_JACCARD)
    ap.add_argument("--depth", type=int, default=DEFAULT_RERANK_DEPTH)
    ap.add_argument("--reference-eval", default=None,
                    help="existing eval id (e.g. croma_concat_frozen_ft_v1): its weight is added to the grid and "
                         "reported; its confidence.json is copied unless --fit-confidence")
    ap.add_argument("--fit-confidence", action="store_true",
                    help="refit confidence.json on VAL queries vs this gallery at the selected weight")
    ap.add_argument("--out-id", default=None, help="output eval id (default verifier_gallery_<run_id>)")
    ap.add_argument("--threads", type=int, default=None, help="cap BLAS/torch threads")
    args = ap.parse_args()

    from app.retrieval.confidence import fit_bundle
    from app.training.data import eval_dir, load_feature_set
    from app.training.runs import embed_all, load_run

    if args.threads:
        import torch

        torch.set_num_threads(args.threads)
    settings, log = _common.init("tune_verifier_gallery")
    gallery_splits = tuple(s.strip() for s in args.gallery_splits.split(",") if s.strip())
    grid = sorted(set(float(w) for w in args.grid))
    ref_weight = None
    ref_dir = None
    if args.reference_eval:
        ref_dir = eval_dir(settings) / args.reference_eval
        vp = ref_dir / "verifier.json"
        if vp.is_file():
            ref_weight = float(json.loads(vp.read_text(encoding="utf-8"))["weight"])
            grid = sorted(set(grid) | {ref_weight})
        else:
            log.warning("no verifier.json in %s", ref_dir)

    t0 = time.perf_counter()
    model, cfg = load_run(settings, args.run_id)
    fs = load_feature_set(settings, cfg["encoder"])
    emb, probs = embed_all(model, fs)
    q_rows, g_rows = default_rows(fs, args.query_split, gallery_splits, args.limit, args.gallery_limit, args.seed)
    log.info("queries %d (%s) gallery %d (%s)", len(q_rows), args.query_split, len(g_rows), "+".join(gallery_splits))
    weight, table = tune_gallery_weight(fs, emb, probs, q_rows, g_rows, grid, args.strict_jaccard, args.depth)
    warn = R.grid_edge_warning(weight, grid)
    subset = args.limit is not None or args.gallery_limit is not None

    out_id = args.out_id or f"verifier_gallery_{args.run_id}"
    out_dir = eval_dir(settings) / out_id
    out_dir.mkdir(parents=True, exist_ok=True)
    conf_note = None
    if args.fit_confidence:
        plain, sem = [], []
        for q, t in P.MODES:
            c = _mode_cache(fs, emb, probs, q, t, q_rows, g_rows)
            r = _plain_result(fs, c, args.depth)
            if r is not None:
                plain.append(r)
            sem.append(_eval_cached(fs, c, weight, args.depth, args.strict_jaccard))
            del c
        bundle = fit_bundle(R.pooled_confidence_rows({(r.query_mod, r.target_mod): r for r in plain}),
                            R.pooled_confidence_rows({(r.query_mod, r.target_mod): r for r in sem if r.sem_ranking is not None}))
        bundle.save(out_dir / "confidence.json")
        conf_note = "refitted on VAL queries vs this gallery at the selected weight"
    elif ref_dir is not None and (ref_dir / "confidence.json").is_file():
        shutil.copyfile(ref_dir / "confidence.json", out_dir / "confidence.json")
        conf_note = f"copied unchanged from {args.reference_eval} (fitted on the 800-patch VAL gallery)"

    elapsed = time.perf_counter() - t0
    out = {
        "run_id": args.run_id, "eval_id": out_id, "encoder": cfg["encoder"],
        "generated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "query_split": args.query_split, "gallery_splits": list(gallery_splits),
        "n_query_patches": int(len(q_rows)), "n_gallery_patches": int(len(g_rows)),
        "subset": subset, "limit": args.limit, "gallery_limit": args.gallery_limit, "seed": args.seed,
        "objective_name": OBJECTIVE_NAME, "objective": R.OBJECTIVE_FORMULAS[OBJECTIVE_NAME],
        "strict_jaccard": args.strict_jaccard, "rerank_depth": args.depth,
        "weight": weight, "warning": warn, "reference_eval": args.reference_eval, "reference_weight": ref_weight,
        "confidence": conf_note, "caveat": CAVEAT, "elapsed_s": round(elapsed, 1), "grid": table,
    }
    (out_dir / "grid.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    (out_dir / "verifier.json").write_text(json.dumps({
        "weight": weight, "tuned_on": "val", "objective": OBJECTIVE_NAME,
        "gallery": "+".join(gallery_splits), "n_gallery": int(len(g_rows)), "subset": subset}), encoding="utf-8")
    (out_dir / "report.md").write_text(render_report(out), encoding="utf-8")
    log.info("wrote %s (%.1fs)", out_dir, elapsed)
    print(json.dumps({"eval_id": out_id, "dir": str(out_dir), "weight": weight, "reference_weight": ref_weight,
                      "n_query": int(len(q_rows)), "n_gallery": int(len(g_rows)), "subset": subset,
                      "elapsed_s": round(elapsed, 1)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
