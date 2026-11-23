"""Results analysis on the grouped_v1 TEST split, parameterised by model (eval id) -- v4 setup.

For each model (name=eval_id; run id + verification weight are read from that eval dir, config C = heads + verification
as served) it computes
  (1) per-class strict P@10 (and any P@10, pair R@10) for the 4 modes,
  (2) paired bootstrap between models (cross-modal pair R@10, strict mAP@10, strict P@10, also any mAP@10) with shared
      query resamples; queries are aligned across models by patch_id,
  (3) a reproduction check against each stored eval report.json (config C numbers).
Reuses app.evaluation.protocol / metrics and app.training.runs exactly as scripts/evaluate.py does.
Read-only on dataset and all other artifacts; writes only under --out (default artifacts/reports/results_analysis_v4).

Example (full run):
  python scripts/investigate_results_analysis.py
  python scripts/investigate_results_analysis.py --models frozen=croma_base_heads_ben19fix_v4 ft=croma_reben_ft_ep8_heads_v1 \
      concat=croma_concat_frozen_ft_v1 --contrasts ft:frozen concat:frozen concat:ft --n-boot 1000
(contrast "b:a" reports delta = mean(b) - mean(a).)  The old v3 failure-analysis part was removed; the old report
artifacts/reports/results_analysis.* is left untouched.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("EDI_DATASET_ROOT", r"D:\edi-retrieval\data\ben-ge-8k")  # local read-only copy, never G:

import _common  # noqa: E402,F401
import numpy as np  # noqa: E402

from app.data.labels import BEN19  # noqa: E402
from app.evaluation import metrics as M  # noqa: E402
from app.evaluation import protocol as P  # noqa: E402
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH, soft_jaccard  # noqa: E402
from app.training.data import load_feature_set  # noqa: E402
from app.training.runs import embed_all, load_run  # noqa: E402

DEFAULT_MODELS = ["frozen=croma_base_heads_ben19fix_v4", "ft=croma_reben_ft_ep8_heads_v1", "concat=croma_concat_frozen_ft_v1"]
DEFAULT_CONTRASTS = ["ft:frozen", "concat:frozen", "concat:ft"]
MIN_N = 20
BOOT_METRICS = (("pair_recall@10", "pair"), ("strict_map@10", "sem"), ("strict_precision@10", "sem"), ("map@10", "sem"))
MODE_NAMES = [f"{q}->{t}" for q, t in P.MODES]


def nz(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


def paired(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    """delta = mean(b - a) over queries (NaN-pairs ignored inside each resample); percentile CI + two-sided p."""
    d = b - a
    obs = M.nanmean(d)
    s = d[idx]
    cnt = (~np.isnan(s)).sum(axis=1)
    bm = np.where(cnt > 0, np.nansum(s, axis=1) / np.maximum(cnt, 1), np.nan)
    lo, hi = np.nanpercentile(bm, [2.5, 97.5])
    n_le, n_ge = (bm <= 0).sum(), (bm >= 0).sum()
    p = min(1.0, 2 * (min(n_le, n_ge) + 1) / (len(bm) + 1))
    return {"mean_from": M.nanmean(a), "mean_to": M.nanmean(b), "delta": obs, "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(p), "p_resolution": 2.0 / (len(bm) + 1), "n_queries": int(d.size), "n_defined": int((~np.isnan(d)).sum())}


def mode_arrays(fs, emb, probs, w, q: str, t: str, limit_rows=None) -> dict:
    """Per-query vectors for config C (probs/w given) mirroring protocol.evaluate_mode."""
    out: dict = {"pair": None, "pair_rows": None, "sem": None, "sem_rows": None}
    if q != t:
        md1 = P.build_mode(fs, q, t, "test", require_labels=False)
        sim1 = P.similarity(emb, md1)
        sem1 = soft_jaccard(probs[q][md1.query_rows], fs.y19[md1.gallery_rows])
        rk1 = P.rank_candidates(sim1, md1.exclude, sem1, w, DEFAULT_RERANK_DEPTH)
        out.update(pair=P.pair_metrics(P.pair_ranks(sim1, md1, rk1)), pair_rows=md1.query_rows)
    md2 = P.build_mode(fs, q, t, "test", require_labels=True)
    sim2 = P.similarity(emb, md2)
    yq, yg = fs.y19[md2.query_rows], fs.y19[md2.gallery_rows]
    sem2 = soft_jaccard(probs[q][md2.query_rows], yg)
    ranking = P.rank_candidates(sim2, md2.exclude, sem2, float(w), DEFAULT_RERANK_DEPTH)
    out.update(sem=P.semantic_metrics(ranking, md2, yq, yg), sem_rows=md2.query_rows)
    return out


def load_model(settings, name: str, eval_id: str, modes: list[tuple[str, str]]) -> dict:
    ed = settings.artifacts_dir / "eval" / eval_id
    stored = json.loads((ed / "report.json").read_text(encoding="utf-8"))
    weight = float(json.loads((ed / "verifier.json").read_text(encoding="utf-8"))["weight"])
    run_id = stored["run_id"]
    model, cfg = load_run(settings, run_id)
    fs = load_feature_set(settings, cfg["encoder"])
    emb, probs = embed_all(model, fs)
    R = {f"{q}->{t}": mode_arrays(fs, emb, probs, weight, q, t) for q, t in modes}
    repro = []
    for m in stored["modes"]:
        mk = f"{m['query']}->{m['target']}"
        if mk not in R:
            continue
        for metric in ("strict_precision@10", "precision@10", "map@10", "strict_map@10", "pair_recall@10"):
            sv = m["metrics"].get(metric)
            if sv is None or sv["value"] is None:
                continue
            grp = R[mk]["pair"] if metric.startswith("pair") else R[mk]["sem"]
            if grp is None:
                continue
            mine = M.nanmean(grp[metric])
            repro.append({"mode": mk, "metric": metric, "stored": sv["value"], "recomputed": mine, "abs_diff": abs(mine - sv["value"])})
    return {"name": name, "eval_id": eval_id, "run_id": run_id, "encoder": cfg["encoder"], "weight": weight, "fs": fs, "R": R,
            "repro": repro, "max_repro_diff": max((r["abs_diff"] for r in repro), default=None)}


def per_class(m: dict, mk: str) -> dict:
    fs, r = m["fs"], m["R"][mk]
    sem_rows, sem = r["sem_rows"], r["sem"]
    rows = []
    for ci, cname in enumerate(BEN19):
        in_sem = fs.y19[sem_rows, ci] > 0
        n = int(in_sem.sum())
        row = {"class": cname, "n_queries_semantic": n,
               "strict_p10": nz(M.nanmean(sem["strict_precision@10"][in_sem])) if n else None,
               "any_p10": nz(M.nanmean(sem["precision@10"][in_sem])) if n else None,
               "strict_base_rate": nz(M.nanmean(sem["strict_base_rate"][in_sem])) if n else None}
        if r["pair"] is not None:
            in_pair = fs.y19[r["pair_rows"], ci] > 0
            npair = int(in_pair.sum())
            row["n_queries_pair"] = npair
            row["pair_r10"] = nz(r["pair"]["pair_recall@10"][in_pair].mean()) if npair else None
        rows.append(row)
    return {"n_sem_queries": int(len(sem_rows)), "classes": rows,
            "overall": {"strict_p10": nz(M.nanmean(sem["strict_precision@10"])), "any_p10": nz(M.nanmean(sem["precision@10"])),
                        "strict_map10": nz(M.nanmean(sem["strict_map@10"])),
                        "pair_r10": nz(r["pair"]["pair_recall@10"].mean()) if r["pair"] is not None else None}}


def aligned(models: list[dict], mk: str, grp: str, metric: str) -> tuple[dict, int]:
    """metric vectors of every model restricted to the patch_ids common to all models (sorted by patch_id)."""
    key = "pair_rows" if grp == "pair" else "sem_rows"
    ids = []
    for m in models:
        ids.append(np.asarray(m["fs"].patch_ids)[m["R"][mk][key]])
    common = ids[0]
    for x in ids[1:]:
        common = np.intersect1d(common, x)
    out = {}
    for m, x in zip(models, ids):
        order = np.argsort(x)
        pos = np.searchsorted(x[order], common)
        out[m["name"]] = np.asarray(m["R"][mk][grp][metric], dtype=float)[order[pos]]
    return out, len(common)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=DEFAULT_MODELS, help="name=eval_id (run id and weight are read from the eval dir)")
    ap.add_argument("--contrasts", nargs="+", default=DEFAULT_CONTRASTS, help="b:a  -> delta = b - a (model names)")
    ap.add_argument("--out", default=None, help="output dir (default artifacts/reports/results_analysis_v4)")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--modes", nargs="+", default=None, help="subset of modes, e.g. s1->s2 (smoke test)")
    args = ap.parse_args()

    settings, log = _common.init("investigate_results_analysis")
    assert str(settings.dataset_root).startswith("D:"), settings.dataset_root
    out_dir = Path(args.out) if args.out else settings.artifacts_dir / "reports" / "results_analysis_v4"
    out_dir.mkdir(parents=True, exist_ok=True)
    modes = [(q, t) for q, t in P.MODES if args.modes is None or f"{q}->{t}" in args.modes]
    mnames = [f"{q}->{t}" for q, t in modes]

    specs = [s.split("=", 1) for s in args.models]
    models = []
    for name, eid in specs:
        m = load_model(settings, name, eid, modes)
        log.info("%s: eval=%s run=%s weight=%s max|repro diff|=%s", name, eid, m["run_id"], m["weight"], m["max_repro_diff"])
        models.append(m)
    by_name = {m["name"]: m for m in models}

    live = None
    try:
        lm = json.loads((settings.artifacts_dir / "index" / "croma_concat_v1" / "manifest.json").read_text(encoding="utf-8"))
        live = {"index": "croma_concat_v1", "run_id": lm["run_id"], "eval_id": lm.get("eval_id"),
                "weight": lm.get("verification_weight"), "matches_models": [m["name"] for m in models if m["run_id"] == lm["run_id"]]}
    except Exception as e:  # noqa: BLE001
        log.warning("live index manifest unreadable: %s", e)

    pc = {m["name"]: {mk: per_class(m, mk) for mk in mnames} for m in models}

    boot: dict = {}
    for mk in mnames:
        boot[mk] = {}
        for metric, grp in BOOT_METRICS:
            if models[0]["R"][mk][grp] is None:
                continue
            vecs, n = aligned(models, mk, grp, metric)
            idx = M.bootstrap_indices(n, args.n_boot, args.seed)  # same resamples for every contrast of this metric
            res = {}
            for c in args.contrasts:
                b, a = c.split(":")
                res[f"{b}-{a}"] = paired(vecs[a], vecs[b], idx)
            boot[mk][metric] = {"n_common_queries": n, "contrasts": res}

    result = {"setup": {"models": [{k: m[k] for k in ("name", "eval_id", "run_id", "encoder", "weight", "max_repro_diff")} for m in models],
                        "live_index": live, "split": "grouped_v1:test", "rerank_depth": DEFAULT_RERANK_DEPTH, "min_n": MIN_N,
                        "n_boot": args.n_boot, "bootstrap_seed": args.seed, "modes": mnames, "contrasts": args.contrasts,
                        "note": "config C (heads + verification with eval-dir weight, catalogue labels as served)"},
              "reproduction_check": {m["name"]: {"max_abs_diff": m["max_repro_diff"], "n_values": len(m["repro"])} for m in models},
              "per_class": pc, "paired_bootstrap": boot}
    (out_dir / "results_analysis_v4.json").write_text(json.dumps(result, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")

    fm = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    names = [m["name"] for m in models]
    L = ["# Results analysis v4 (grouped_v1 TEST, config C)", "",
         "Models: " + "; ".join(f"`{m['name']}` = eval `{m['eval_id']}`, run `{m['run_id']}`, weight {m['weight']}" for m in models) + ".", ""]
    if live:
        L += [f"Live index `{live['index']}` run `{live['run_id']}` matches model(s): {live['matches_models']}.", ""]
    L.append("Max |recomputed - stored report|: " + ", ".join(f"{m['name']} {m['max_repro_diff']:.1e} (n={len(m['repro'])})" for m in models if m["max_repro_diff"] is not None) + ".")
    L += ["", "## 1. Per-class strict P@10 (config C)"]
    for mk in mnames:
        L += ["", f"### {mk}", "", "| class | n sem | " + " | ".join(f"strict P@10 {n}" for n in names) + " | " + " | ".join(f"pair R@10 {n}" for n in names) + " |",
              "|---|---|" + "---|" * (2 * len(names))]
        base = {x["class"]: x for x in pc[names[0]][mk]["classes"]}
        order = sorted(BEN19, key=lambda c: -(base[c]["strict_p10"] or -1))
        for c in order:
            xs = [{x["class"]: x for x in pc[n][mk]["classes"]}[c] for n in names]
            L.append(f"| {c} | {xs[0]['n_queries_semantic']} | " + " | ".join(fm(x["strict_p10"]) for x in xs) + " | "
                     + " | ".join(fm(x.get("pair_r10")) for x in xs) + " |")
        L.append("| **overall** | " + str(pc[names[0]][mk]["n_sem_queries"]) + " | " + " | ".join(fm(pc[n][mk]["overall"]["strict_p10"]) for n in names)
                 + " | " + " | ".join(fm(pc[n][mk]["overall"]["pair_r10"]) for n in names) + " |")
    L += ["", "## 2. Paired bootstrap (delta = to - from)", "",
          "| mode | metric | contrast | from | to | delta | 95% CI | p | n |", "|---|---|---|---|---|---|---|---|---|"]
    for mk, d in boot.items():
        for metric, blk in d.items():
            for c, v in blk["contrasts"].items():
                L.append(f"| {mk} | {metric} | {c} | {v['mean_from']:.4f} | {v['mean_to']:.4f} | {v['delta']:+.4f} | "
                         f"[{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | {v['p_value']:.4f} | {blk['n_common_queries']} |")
    L += ["", f"p = two-sided bootstrap p over {args.n_boot} paired query resamples (min resolution {2 / (args.n_boot + 1):.4f})."]
    (out_dir / "results_analysis_v4.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("done ->", out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
