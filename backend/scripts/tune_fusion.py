"""Score fusion of two trained heads systems (e.g. frozen-CROMA heads + reBEN-fine-tuned heads), tuned on VAL.

Why: the frozen heads keep the best exact-pair R@1, the fine-tuned / concat heads the best strict semantic
precision. Instead of retraining heads on a weighted concatenation, we fuse the two *already trained* heads:

    z_fused(x) = [ sqrt(alpha) * z_A(x) , sqrt(1 - alpha) * z_B(x) ]     (z_A, z_B L2-normalised, 256-d each)
    cos(z_fused(q), z_fused(c)) = alpha * cos_A(q, c) + (1 - alpha) * cos_B(q, c)

so the fused embedding is still unit-norm and its inner product IS the convex score fusion; a vector index over
the 512-d fused vectors serves exactly the evaluated ranking (no retraining, no extra model). The label-head
probabilities used by semantic verification are mixed the same way (``--probs mix``: alpha*p_A + (1-alpha)*p_B).

alpha AND the verification weight w are chosen jointly on the VAL split only (grid search) by

    objective = 0.5 * mean_4_modes(val strict_map@10)
              + 0.25 * mean_cross_modes(val pair_recall@1)
              + 0.25 * mean_cross_modes(val pair_recall@10)

(coefficients configurable). TEST is touched only once, with the selected (alpha, w), through the unchanged
``app.evaluation.report.build_report`` (configs A/B/C; A = the same alpha-fusion of the raw frozen features).
With a single ``--run-a`` (no ``--run-b``) alpha is fixed to 1 and only w is re-tuned for the new objective
(e.g. the existing concat heads).

Usage (from backend/):
    python scripts/tune_fusion.py --run-a <frozen_heads_run> --run-b <ft_heads_run> --eval-id fusion_v1 [--eval-test]
    python scripts/tune_fusion.py --run-a r0 r1 r2 --run-b q0 q1 q2 --eval-test ...   # seeds paired by position
    python scripts/tune_fusion.py ... --limit 300          # smoke: at most 300 patches per split (writes under _smoke)

Writes artifacts/fusion/<eval_id>/tuning.json (VAL grid) and, with --eval-test,
artifacts/eval/<eval_id>/{report.json, report.md, confidence.json, verifier.json, fusion.json}.
``--save-embeddings`` also writes the fused 512-d embeddings/probs of the primary seed to artifacts/fusion/<eval_id>/.
Existing directories are never overwritten unless ``--overwrite``.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import _common  # noqa: F401
import numpy as np

from app.evaluation import metrics as M
from app.evaluation import protocol as P
from app.evaluation import report as R
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH, soft_jaccard
from app.training.data import FeatureSet

ALPHA_GRID: tuple[float, ...] = tuple(round(a, 2) for a in np.linspace(0.0, 1.0, 11))
WEIGHT_GRID: tuple[float, ...] = R.WEIGHT_GRID
DEFAULT_COEFS = {"strict_map@10": 0.5, "pair_recall@1": 0.25, "pair_recall@10": 0.25}
PROB_MODES = ("mix", "a", "b")


# ---------------------------------------------------------------- fusion primitives
def fuse_embeddings(emb_a: dict[str, np.ndarray], emb_b: dict[str, np.ndarray] | None, alpha: float) -> dict[str, np.ndarray]:
    """[sqrt(alpha) z_A, sqrt(1-alpha) z_B] per modality (unit norm if z_A, z_B are). ``emb_b=None`` -> z_A."""
    if emb_b is None:
        return {m: np.asarray(v, dtype=np.float32) for m, v in emb_a.items()}
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"alpha must be in [0, 1], got {alpha}")
    a, b = np.float32(np.sqrt(alpha)), np.float32(np.sqrt(1.0 - alpha))
    return {m: np.concatenate([a * np.asarray(emb_a[m], np.float32), b * np.asarray(emb_b[m], np.float32)], axis=1)
            for m in emb_a}


def fuse_probs(p_a: dict[str, np.ndarray], p_b: dict[str, np.ndarray] | None, alpha: float, mode: str = "mix") -> dict[str, np.ndarray]:
    if mode not in PROB_MODES:
        raise ValueError(f"unknown probs mode {mode!r}; choose from {PROB_MODES}")
    if p_b is None or mode == "a":
        return p_a
    if mode == "b":
        return p_b
    return {m: alpha * np.asarray(p_a[m], np.float64) + (1.0 - alpha) * np.asarray(p_b[m], np.float64) for m in p_a}


def objective(row: dict[str, float], coefs: dict[str, float] = DEFAULT_COEFS) -> float:
    return float(sum(c * row[f"val_{k}"] for k, c in coefs.items()))


def intersect_feature_sets(fs_a: FeatureSet, fs_b: FeatureSet | None) -> FeatureSet:
    """fs_a with usability masks AND-ed with fs_b's (same rows required); labels/split/geo come from fs_a."""
    if fs_b is None:
        return fs_a
    if fs_a.patch_ids != fs_b.patch_ids:
        raise SystemExit("feature sets are not row-aligned (different patch_ids)")
    if not np.array_equal(fs_a.split, fs_b.split):
        raise SystemExit("feature sets disagree on the split")
    return dataclasses.replace(fs_a, has_s1=fs_a.has_s1 & fs_b.has_s1, has_s2=fs_a.has_s2 & fs_b.has_s2)


def subset_rows(fs: FeatureSet, limit: int | None, seed: int = 0) -> np.ndarray:
    """Rows kept for a smoke run: per split at most ``limit`` random rows (all rows if limit is None)."""
    if not limit:
        return np.arange(fs.n)
    rng = np.random.default_rng(seed)
    keep = []
    for s in np.unique(fs.split):
        r = np.flatnonzero(fs.split == s)
        keep.append(np.sort(rng.choice(r, size=min(limit, len(r)), replace=False)) if len(r) > limit else r)
    return np.sort(np.concatenate(keep))


def take_rows(fs: FeatureSet, rows: np.ndarray) -> FeatureSet:
    sel = lambda a: [a[i] for i in rows] if isinstance(a, list) else a[rows]  # noqa: E731
    return dataclasses.replace(
        fs, patch_ids=sel(fs.patch_ids), s1=fs.s1[rows], s2=fs.s2[rows], has_s1=fs.has_s1[rows], has_s2=fs.has_s2[rows],
        lat=fs.lat[rows], lon=fs.lon[rows], y19=fs.y19[rows], has_labels=fs.has_labels[rows], split=fs.split[rows],
        season=sel(fs.season) if fs.season else [], climatezone=fs.climatezone[rows] if fs.climatezone is not None else None,
        flags=sel(fs.flags) if fs.flags else [])


# ---------------------------------------------------------------- cached evaluation (== protocol.evaluate_mode)
@dataclasses.dataclass
class CachedModes:
    """ModeData of every mode of one split, built once (the haversine exclusions are the expensive part)."""

    split: str
    pair: dict[tuple[str, str], P.ModeData]
    sem: dict[tuple[str, str], P.ModeData]


def build_cached_modes(fs: FeatureSet, split: str) -> CachedModes:
    pair = {(q, t): P.build_mode(fs, q, t, split, require_labels=False) for q, t in P.MODES if q != t}
    sem = {(q, t): P.build_mode(fs, q, t, split, require_labels=True) for q, t in P.MODES}
    return CachedModes(split, pair, sem)


def evaluate_cached(
    fs: FeatureSet, cm: CachedModes, emb: dict[str, np.ndarray], probs: dict[str, np.ndarray] | None,
    weight: float | None, strict_jaccard: float = P.STRICT_JACCARD, depth: int = DEFAULT_RERANK_DEPTH,
) -> dict[tuple[str, str], dict[str, dict[str, np.ndarray]]]:
    """Per mode {"pair": {...}, "semantic": {...}} per-query metric vectors; same computation as
    ``protocol.evaluate_mode`` (catalogue candidate labels) but with the mode construction cached."""
    use_sem = probs is not None and weight is not None
    out: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]] = {}
    for q, t in P.MODES:
        pair: dict[str, np.ndarray] = {}
        md1 = cm.pair.get((q, t))
        if md1 is not None and len(md1.query_rows):
            sim1 = P.similarity(emb, md1)
            rk1 = None
            if use_sem:
                sem1 = soft_jaccard(probs[q][md1.query_rows], fs.y19[md1.gallery_rows])
                rk1 = P.rank_candidates(sim1, md1.exclude, sem1, float(weight), depth)
            pair = P.pair_metrics(P.pair_ranks(sim1, md1, rk1))
        md2 = cm.sem[(q, t)]
        semantic: dict[str, np.ndarray] = {}
        if len(md2.query_rows):
            sim2 = P.similarity(emb, md2)
            yq, yg = fs.y19[md2.query_rows], fs.y19[md2.gallery_rows]
            sem2 = soft_jaccard(probs[q][md2.query_rows], yg) if use_sem else None
            ranking = P.rank_candidates(sim2, md2.exclude, sem2, float(weight or 0.0), depth)
            semantic = P.semantic_metrics(ranking, md2, yq, yg, strict_jaccard)
        out[(q, t)] = {"pair": pair, "semantic": semantic}
    return out


def summarize_val(res: dict[tuple[str, str], dict[str, dict[str, np.ndarray]]]) -> dict[str, float]:
    def mean_of(group: str, key: str) -> float:
        vals = [M.nanmean(r[group][key]) for r in res.values() if r[group] and key in r[group]]
        vals = [v for v in vals if not np.isnan(v)]
        return float(np.mean(vals)) if vals else float("nan")

    return {
        "val_strict_map@10": mean_of("semantic", "strict_map@10"),
        "val_pair_recall@1": mean_of("pair", "pair_recall@1"),
        "val_pair_recall@10": mean_of("pair", "pair_recall@10"),
        "val_map@10": mean_of("semantic", "map@10"),
        "val_s1->s2_pair_recall@1": float(M.nanmean(res[("s1", "s2")]["pair"]["pair_recall@1"]))
        if res[("s1", "s2")]["pair"] else float("nan"),
        "val_s1->s2_strict_precision@10": float(M.nanmean(res[("s1", "s2")]["semantic"]["strict_precision@10"]))
        if res[("s1", "s2")]["semantic"] else float("nan"),
    }


def select(table: list[dict[str, float]]) -> dict[str, float]:
    """Best row by objective; ties -> smaller verification weight, then larger alpha."""
    valid = [r for r in table if not np.isnan(r["objective"])]
    if not valid:
        raise SystemExit("no valid tuning row (empty VAL split?)")
    return max(valid, key=lambda r: (round(r["objective"], 12), -r["weight"], r["alpha"]))


def tune(
    fs: FeatureSet, emb_a: dict, probs_a: dict, emb_b: dict | None, probs_b: dict | None,
    alphas: tuple[float, ...], weights: tuple[float, ...], coefs: dict[str, float] = DEFAULT_COEFS,
    probs_mode: str = "mix", strict_jaccard: float = P.STRICT_JACCARD, split: str = "val", log=None,
) -> tuple[dict[str, float], list[dict[str, float]]]:
    """Joint grid search of (alpha, weight) on ``split`` (VAL). Returns (selected row, full table)."""
    cm = build_cached_modes(fs, split)
    alphas = alphas if emb_b is not None else (1.0,)
    table: list[dict[str, float]] = []
    for a in alphas:
        emb = fuse_embeddings(emb_a, emb_b, a)
        probs = fuse_probs(probs_a, probs_b, a, probs_mode)
        for w in weights:
            row = {"alpha": float(a), "weight": float(w), **summarize_val(evaluate_cached(fs, cm, emb, probs, w, strict_jaccard))}
            row["objective"] = objective(row, coefs)
            table.append(row)
        if log:
            best = max((r for r in table if r["alpha"] == float(a)), key=lambda r: r["objective"])
            log.info("alpha %.2f: best w %.2f obj %.4f (R@1 %.4f R@10 %.4f smap %.4f)", a, best["weight"], best["objective"],
                     best["val_pair_recall@1"], best["val_pair_recall@10"], best["val_strict_map@10"])
    return select(table), table


# ---------------------------------------------------------------- IO
def heads_outputs(settings, run_id: str):
    from app.training.data import load_feature_set
    from app.training.runs import embed_all, load_run

    model, cfg = load_run(settings, run_id)
    fs = load_feature_set(settings, cfg["encoder"])
    emb, probs = embed_all(model, fs)
    return fs, emb, probs, cfg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-a", nargs="+", required=True, help="heads run(s) of system A (alpha weight), e.g. frozen CROMA heads")
    ap.add_argument("--run-b", nargs="+", default=None, help="heads run(s) of system B (1-alpha), paired with --run-a by position")
    ap.add_argument("--eval-id", default=None, help="default fusion_<run-a[0]>")
    ap.add_argument("--alphas", type=float, nargs="+", default=list(ALPHA_GRID))
    ap.add_argument("--weights", type=float, nargs="+", default=list(WEIGHT_GRID))
    ap.add_argument("--probs", choices=PROB_MODES, default="mix", help="label probabilities for verification")
    ap.add_argument("--coef-map", type=float, default=DEFAULT_COEFS["strict_map@10"])
    ap.add_argument("--coef-r1", type=float, default=DEFAULT_COEFS["pair_recall@1"])
    ap.add_argument("--coef-r10", type=float, default=DEFAULT_COEFS["pair_recall@10"])
    ap.add_argument("--strict-jaccard", type=float, default=P.STRICT_JACCARD)
    ap.add_argument("--eval-test", action="store_true", help="score the selected (alpha, w) on TEST (build_report)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None, help="smoke: at most N patches per split (outputs go to *_smoke)")
    ap.add_argument("--save-embeddings", action="store_true")
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--threads", type=int, default=2)
    args = ap.parse_args()

    import torch

    torch.set_num_threads(max(1, args.threads))
    settings, log = _common.init("tune_fusion")
    if args.run_b is not None and len(args.run_b) != len(args.run_a):
        raise SystemExit("--run-b must list as many runs as --run-a (paired by position)")
    coefs = {"strict_map@10": args.coef_map, "pair_recall@1": args.coef_r1, "pair_recall@10": args.coef_r10}
    eval_id = args.eval_id or f"fusion_{args.run_a[0]}"
    if args.limit:
        eval_id += "_smoke"
    fusion_dir = settings.artifacts_dir / "fusion" / eval_id
    out_dir = settings.artifacts_dir / "eval" / eval_id
    for d in (fusion_dir, out_dir) if args.eval_test else (fusion_dir,):
        if d.exists() and any(d.iterdir()) and not args.overwrite:
            raise SystemExit(f"{d} exists; pass --overwrite or another --eval-id")

    reports, primary, seeds_out = [], None, []
    for i, ra in enumerate(args.run_a):
        rb = args.run_b[i] if args.run_b else None
        t0 = time.perf_counter()
        fs_a, emb_a, probs_a, cfg_a = heads_outputs(settings, ra)
        fs_b = emb_b = probs_b = cfg_b = None
        if rb:
            fs_b, emb_b, probs_b, cfg_b = heads_outputs(settings, rb)
        fs = intersect_feature_sets(fs_a, fs_b)
        rows = subset_rows(fs, args.limit, args.seed)
        if args.limit:
            fs = take_rows(fs, rows)
            fs_b = take_rows(fs_b, rows) if fs_b is not None else None
            emb_a = {m: v[rows] for m, v in emb_a.items()}
            probs_a = {m: v[rows] for m, v in probs_a.items()}
            if emb_b is not None:
                emb_b = {m: v[rows] for m, v in emb_b.items()}
                probs_b = {m: v[rows] for m, v in probs_b.items()}
        log.info("seed pair %d: A=%s B=%s, N=%d (val %d, test %d), heads embedded in %.1fs", i, ra, rb, fs.n,
                 int((fs.split == "val").sum()), int((fs.split == "test").sum()), time.perf_counter() - t0)
        t1 = time.perf_counter()
        best, table = tune(fs, emb_a, probs_a, emb_b, probs_b, tuple(args.alphas), tuple(args.weights), coefs, args.probs,
                           args.strict_jaccard, log=log)
        tune_s = time.perf_counter() - t1
        log.info("selected on VAL: alpha %.2f w %.2f objective %.4f (%.1fs)", best["alpha"], best["weight"], best["objective"], tune_s)
        seed_rec = {"run_a": ra, "run_b": rb, "selected": best, "grid": table, "tune_seconds": round(tune_s, 1),
                    "n_rows": fs.n}
        seeds_out.append(seed_rec)
        alpha, w = best["alpha"], best["weight"]
        emb = fuse_embeddings(emb_a, emb_b, alpha)
        probs = fuse_probs(probs_a, probs_b, alpha, args.probs)
        if args.save_embeddings and i == 0:
            fusion_dir.mkdir(parents=True, exist_ok=True)
            for m in ("s1", "s2"):
                np.save(fusion_dir / f"{m}.npy", emb[m].astype(np.float32))
                np.save(fusion_dir / f"probs_{m}.npy", np.asarray(probs[m], np.float32))
        if args.eval_test:
            from app.training.runs import frozen_embeddings

            raw_a = frozen_embeddings(fs)
            raw_b = frozen_embeddings(fs_b) if fs_b is not None else None
            frozen = fuse_embeddings(raw_a, raw_b, alpha)
            first = i == 0
            out = R.build_report(fs=fs, run_id=f"fusion[{ra}|{rb}]@a={alpha}" if rb else ra, frozen_emb=frozen,
                                 heads=(emb, probs), n_boot=args.n_boot if first else 0, seed=args.seed,
                                 fixed_weight=w, strict_jaccard=args.strict_jaccard)
            out[0]["fusion"] = {"alpha": alpha, "weight": w, "run_a": ra, "run_b": rb, "probs": args.probs,
                                "objective": coefs, "tuned_on": "val", "selected_val": best}
            out[0]["notes"].append(
                f"Score fusion: sim = {alpha} * cos(heads A) + {round(1 - alpha, 4)} * cos(heads B) (= inner product of "
                f"[sqrt(alpha) zA, sqrt(1-alpha) zB]); alpha and the verification weight {w} were selected jointly on VAL "
                f"only with objective {coefs} (strict_map@10 over 4 modes, pair recalls over the 2 cross modes). "
                f"Config A = the same alpha-fusion of the raw frozen features.")
            if args.limit:
                out[0]["notes"].append(f"SMOKE RUN: at most {args.limit} patches per split; not a headline result.")
            reports.append(out[0])
            if first:
                primary = out
    record = {"eval_id": eval_id, "objective": coefs, "tuned_on": "val", "probs": args.probs, "alphas": args.alphas,
              "weights": args.weights, "limit": args.limit, "seeds": seeds_out}
    _common.write_json(fusion_dir / "tuning.json", record)
    summary: dict[str, Any] = {"eval_id": eval_id, "tuning": str(fusion_dir / "tuning.json"),
                               "selected": [{"alpha": s["selected"]["alpha"], "weight": s["selected"]["weight"],
                                             "val_objective": round(s["selected"]["objective"], 4)} for s in seeds_out]}
    if args.eval_test and primary is not None:
        report, bundle, verifier = primary
        if len(reports) > 1:
            report["seeds"] = R.aggregate_seeds(reports)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        (out_dir / "report.md").write_text(R.render_markdown(report), encoding="utf-8")
        bundle.save(out_dir / "confidence.json")
        (out_dir / "verifier.json").write_text(json.dumps({"weight": verifier["weight"], "tuned_on": "val",
                                                           "objective": "fusion_r1"}), encoding="utf-8")
        (out_dir / "fusion.json").write_text(json.dumps(report["fusion"], indent=2), encoding="utf-8")
        summary["eval_dir"] = str(out_dir)
        for m in report["ablation"]:
            if m["id"] == "C":
                summary["test_C"] = {k: round(m["metrics"][k]["value"], 4) for k in (
                    "s1->s2/pair_recall@1", "s2->s1/pair_recall@1", "s1->s2/pair_recall@10",
                    "s1->s2/strict_precision@10", "s1->s2/strict_map@10", "s1->s1/strict_map@10")
                    if m["metrics"].get(k) and m["metrics"][k]["value"] is not None}
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
