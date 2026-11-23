"""Evaluate retrieval on the grouped_v1 TEST split (SPEC section 7.4) and write the report.

Usage (from backend/):
    python scripts/evaluate.py --frozen croma_base                      # ablation A only
    python scripts/evaluate.py --run-id <run_id> [<run_id2> <run_id3>]  # A, B, C; first run id is primary,
                                                                        # extra ids only add mean/std over seeds
    python scripts/evaluate.py --run-id <ids...> --verify-labels predicted --eval-id <new_id>
        # also config C': verifier uses the label head's PREDICTED candidate labels (no candidate ground truth)
    --limit N  keeps N random patches per split (smoke tests only)
Writes artifacts/eval/<id>/{report.json, report.md, confidence.json, verifier.json}
(<id> = first run id, or frozen_<encoder>; override with --eval-id).
The verification weight is tuned on VAL and the confidence model is fitted on VAL; TEST is only scored.
"""

from __future__ import annotations

import argparse
import json
import time

import _common  # noqa: F401
import numpy as np

from app.evaluation import protocol as P
from app.evaluation import report as R
from app.retrieval.index import VectorIndex
from app.training.data import FeatureSet, eval_dir, load_feature_set
from app.training.heads import AlignmentModel
from app.training.runs import embed_all, frozen_embeddings, load_run


def measure_latency(fs: FeatureSet, model: AlignmentModel | None, emb: dict[str, np.ndarray], n_queries: int = 100) -> dict:
    """Wall-clock per-query latency over TEST S1 queries against the TEST S2 gallery (CPU, single query at a time).

    ``search_only``: index search of an already-embedded query (top-20).
    ``cached_feature_to_results``: cached encoder feature -> projection head -> index search (what the API does).
    Query encoding by the CROMA encoder itself is NOT included (needs the ViT forward; not measured here)."""
    gal = np.flatnonzero((fs.split == "test") & fs.has_s2)
    qs = np.flatnonzero((fs.split == "test") & fs.has_s1)[:n_queries]
    if len(gal) == 0 or len(qs) == 0:
        return {}
    idx = VectorIndex(emb["s2"][gal])

    def stats(xs: list[float]) -> dict:
        a = np.array(xs)
        return {"mean_ms": float(a.mean()), "p50_ms": float(np.percentile(a, 50)), "p95_ms": float(np.percentile(a, 95)),
                "n_queries": int(a.size)}

    t_search, t_full = [], []
    idx.search(emb["s1"][qs[:1]], 20)  # warm-up
    for r in qs:
        t0 = time.perf_counter()
        idx.search(emb["s1"][r][None], 20)
        t_search.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        z = model.embed_numpy("s1", fs.s1[r][None]) if model is not None else emb["s1"][r][None]
        idx.search(z, 20)
        t_full.append((time.perf_counter() - t0) * 1000)
    return {
        "search_only": stats(t_search), "cached_feature_to_results": stats(t_full),
        "with_encoder_forward": None,
        "note": f"direction s1->s2, gallery {len(gal)} test patches, backend {idx.backend}; encoder forward pass not measured",
    }


def limit_splits(fs: FeatureSet, limit: int | None, seed: int = 0) -> FeatureSet:
    """SMOKE TESTS ONLY: keep a random ``limit`` patches per split (train/val/test); the others get split ''
    so they leave every gallery and query set. Returns ``fs`` unchanged when ``limit`` is falsy."""
    if not limit:
        return fs
    import dataclasses

    rng = np.random.default_rng(seed)
    split = fs.split.copy()
    for s in ("train", "val", "test"):
        rows = np.flatnonzero(fs.split == s)
        if len(rows) > limit:
            drop = rng.permutation(rows)[limit:]
            split[drop] = ""
    return dataclasses.replace(fs, split=split)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--run-id", nargs="+")
    g.add_argument("--frozen", metavar="ENCODER")
    ap.add_argument("--eval-id", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0, help="bootstrap seed")
    ap.add_argument("--strict-jaccard", type=float, default=P.STRICT_JACCARD,
                    help="threshold of the strict relevance definition: Jaccard(label sets) >= this (default 0.5)")
    ap.add_argument("--weight-objective", choices=R.WEIGHT_OBJECTIVES, default="balanced",
                    help="VAL-only criterion for the verification weight: balanced = 0.5*strict mAP@10 (4 modes) + "
                         "0.5*pair recall@10 (cross modes); loose_map = old behaviour (val mAP@10, any shared label)")
    ap.add_argument("--verify-labels", choices=P.VERIFY_LABEL_SOURCES, default="catalog",
                    help="catalog (default) = A/B/C exactly as before; predicted = also compute config C': verification "
                         "with the label head's PREDICTED candidate labels instead of the catalogue labels (no candidate "
                         "ground truth in the ranking), weight tuned on VAL like C. Headline stays C.")
    ap.add_argument("--no-latency", action="store_true")
    ap.add_argument("--limit", type=int, default=None,
                    help="SMOKE ONLY: keep this many random patches per split (numbers are not comparable to full runs)")
    args = ap.parse_args()

    settings, log = _common.init("evaluate")
    reports = []
    primary = None
    if args.frozen:
        fs = limit_splits(load_feature_set(settings, args.frozen), args.limit)
        frozen = frozen_embeddings(fs)
        lat = None if args.no_latency else measure_latency(fs, None, frozen)
        report, bundle, verifier = R.build_report(
            fs=fs, run_id=f"frozen_{args.frozen}", frozen_emb=frozen, heads=None, n_boot=args.n_boot, seed=args.seed, latency=lat,
            strict_jaccard=args.strict_jaccard, weight_objective=args.weight_objective, verify_labels=args.verify_labels)
        primary = (report, bundle, verifier)
        reports.append(report)
    else:
        fs = None
        for i, rid in enumerate(args.run_id):
            model, cfg = load_run(settings, rid)
            if fs is None:
                fs = limit_splits(load_feature_set(settings, cfg["encoder"]), args.limit)
                frozen = frozen_embeddings(fs)
            elif cfg["encoder"] != fs.encoder:
                raise SystemExit(f"run {rid} uses encoder {cfg['encoder']}, expected {fs.encoder}")
            heads = embed_all(model, fs)
            first = i == 0
            lat = measure_latency(fs, model, heads[0]) if first and not args.no_latency else None
            log.info("evaluating %s (%s)", rid, "primary" if first else "seed only, no bootstrap")
            out = R.build_report(fs=fs, run_id=rid, frozen_emb=frozen, heads=heads,
                                 n_boot=args.n_boot if first else 0, seed=args.seed, latency=lat,
                                 strict_jaccard=args.strict_jaccard, weight_objective=args.weight_objective,
                                 verify_labels=args.verify_labels)
            reports.append(out[0])
            if first:
                primary = out
    report, bundle, verifier = primary
    if args.limit:
        report["notes"].insert(0, f"SMOKE RUN: --limit {args.limit} patches per split; numbers are NOT comparable to full runs.")
        report["protocol"]["smoke_limit_per_split"] = args.limit
    if len(reports) > 1:
        report["seeds"] = R.aggregate_seeds(reports)
    eval_id = args.eval_id or report["run_id"]
    out_dir = eval_dir(settings) / eval_id
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out_dir / "report.md").write_text(R.render_markdown(report), encoding="utf-8")
    bundle.save(out_dir / "confidence.json")
    if verifier is not None:
        vj = {"weight": verifier["weight"], "tuned_on": "val", "objective": verifier.get("objective_name")}
        if report.get("verifier_predicted"):
            # extra key only; build_index reads "weight" (config C, catalogue labels, what the live engine does)
            vj["weight_predicted_labels"] = report["verifier_predicted"]["weight"]
        (out_dir / "verifier.json").write_text(json.dumps(vj), encoding="utf-8")
    log.info("wrote %s", out_dir)
    summary = {"eval_id": eval_id, "dir": str(out_dir), "headline_config": report["headline_config"]}
    if report.get("verifier_predicted"):
        summary["weight_C"] = verifier["weight"]
        summary["weight_C_pred"] = report["verifier_predicted"]["weight"]
    print(json.dumps(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
