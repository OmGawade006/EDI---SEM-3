"""Results analysis on the grouped_v1 TEST split for the ACTIVE retrieval setup.

(1) per-class breakdown (config C = heads + verification, as served) for the 4 modes,
(2) paired bootstrap (A vs B vs C) with shared query resamples,
(3) failure analysis of the worst cross-modal pairs (+ preview PNGs).

Reuses app.evaluation.protocol / metrics and app.training.runs exactly as scripts/evaluate.py does.
Outputs ONLY under artifacts/reports/results_analysis.{json,md} and artifacts/reports/failures/.
Read-only on dataset and all other artifacts.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

os.environ["EDI_DATASET_ROOT"] = r"D:\edi-retrieval\data\ben-ge-8k"  # local read-only copy, never G:

import _common  # noqa: E402,F401
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from app.data.labels import BEN19  # noqa: E402
from app.evaluation import metrics as M  # noqa: E402
from app.evaluation import protocol as P  # noqa: E402
from app.preprocessing.quicklook import render_preview  # noqa: E402
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH, rerank_order, soft_jaccard  # noqa: E402
from app.training.data import index_root, load_feature_set  # noqa: E402
from app.training.runs import embed_all, frozen_embeddings, load_run  # noqa: E402

INDEX = "croma_base_heads_v3"
EVAL_ID = "croma_base_heads_balanced_v3"
N_BOOT = 1000
SEED = 0
MIN_N = 20          # minimum queries for a class to be ranked best/worst
N_FAIL = 15

settings, log = _common.init("investigate_results_analysis")
assert str(settings.dataset_root).startswith("D:"), settings.dataset_root
OUT = settings.artifacts_dir / "reports"
OUT.mkdir(parents=True, exist_ok=True)
FAIL_DIR = OUT / "failures"
FAIL_DIR.mkdir(parents=True, exist_ok=True)

# ------------------------------------------------------------------ setup (same as evaluate.py)
idx_dir = index_root(settings) / INDEX
manifest = json.loads((idx_dir / "manifest.json").read_text(encoding="utf-8"))
weight = float(json.loads((idx_dir / "verifier.json").read_text(encoding="utf-8"))["weight"])
model, cfg = load_run(settings, manifest["run_id"])
run_heads_sha = hashlib.sha256((settings.artifacts_dir / "runs" / manifest["run_id"] / "heads.pt").read_bytes()).hexdigest()
fs = load_feature_set(settings, cfg["encoder"])
frozen = frozen_embeddings(fs)
emb_h, probs_h = embed_all(model, fs)
log.info("run=%s weight=%s n=%d", manifest["run_id"], weight, fs.n)

CONFIGS = {"A": (frozen, None, None), "B": (emb_h, None, None), "C": (emb_h, probs_h, weight)}
MODE_NAMES = [f"{q}->{t}" for q, t in P.MODES]


def mode_arrays(q: str, t: str, cfg_id: str) -> dict:
    """Per-query vectors + their global row indices, mirroring protocol.evaluate_mode (keeps rankings)."""
    emb, probs, w = CONFIGS[cfg_id]
    use_sem = probs is not None
    out: dict = {"pair": None, "pair_rows": None, "sem": None, "sem_rows": None, "rk1": None, "md1": None,
                 "ranks": None, "sim1": None}
    if q != t:
        md1 = P.build_mode(fs, q, t, "test", require_labels=False)
        sim1 = P.similarity(emb, md1)
        rk1 = None
        if use_sem:
            sem1 = soft_jaccard(probs[q][md1.query_rows], fs.y19[md1.gallery_rows])
            rk1 = P.rank_candidates(sim1, md1.exclude, sem1, w, DEFAULT_RERANK_DEPTH)
        ranks = P.pair_ranks(sim1, md1, rk1)
        out.update(pair=P.pair_metrics(ranks), pair_rows=md1.query_rows, rk1=rk1, md1=md1, ranks=ranks, sim1=sim1)
    md2 = P.build_mode(fs, q, t, "test", require_labels=True)
    sim2 = P.similarity(emb, md2)
    yq, yg = fs.y19[md2.query_rows], fs.y19[md2.gallery_rows]
    sem2 = soft_jaccard(probs[q][md2.query_rows], yg) if use_sem else None
    ranking = P.rank_candidates(sim2, md2.exclude, sem2, float(w or 0.0), DEFAULT_RERANK_DEPTH)
    out.update(sem=P.semantic_metrics(ranking, md2, yq, yg), sem_rows=md2.query_rows)
    return out


R = {c: {f"{q}->{t}": mode_arrays(q, t, c) for q, t in P.MODES} for c in CONFIGS}

# sanity: reproduce the stored report numbers for config C
stored = json.loads((settings.artifacts_dir / "eval" / EVAL_ID / "report.json").read_text(encoding="utf-8"))
repro = []
for m in stored["modes"]:
    mk = f"{m['query']}->{m['target']}"
    for name in ("strict_precision@10", "precision@10", "map@10", "strict_map@10", "pair_recall@10"):
        sv = m["metrics"].get(name)
        if sv is None or sv["value"] is None:
            continue
        grp = R["C"][mk]["pair"] if name.startswith("pair") else R["C"][mk]["sem"]
        mine = M.nanmean(grp[name])
        repro.append({"mode": mk, "metric": name, "stored": sv["value"], "recomputed": mine, "abs_diff": abs(mine - sv["value"])})
max_repro_diff = max(r["abs_diff"] for r in repro)
log.info("max |recomputed - stored report| = %.2e over %d values", max_repro_diff, len(repro))

# ------------------------------------------------------------------ (1) per class
def f(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else float(x)


per_class: dict = {}
for mk in MODE_NAMES:
    r = R["C"][mk]
    sem_rows, sem = r["sem_rows"], r["sem"]
    rows_out = []
    for ci, cname in enumerate(BEN19):
        in_sem = fs.y19[sem_rows, ci] > 0
        n_sem = int(in_sem.sum())
        row = {"class": cname, "n_queries_semantic": n_sem,
               "strict_p10": f(M.nanmean(sem["strict_precision@10"][in_sem])) if n_sem else None,
               "any_p10": f(M.nanmean(sem["precision@10"][in_sem])) if n_sem else None,
               "strict_base_rate": f(M.nanmean(sem["strict_base_rate"][in_sem])) if n_sem else None,
               "any_base_rate": f(M.nanmean(sem["base_rate"][in_sem])) if n_sem else None}
        if row["strict_p10"] is not None and row["strict_base_rate"]:
            row["strict_p10_lift"] = row["strict_p10"] / row["strict_base_rate"]
        if r["pair"] is not None:
            pr = r["pair_rows"]
            in_pair = fs.y19[pr, ci] > 0
            n_pair = int(in_pair.sum())
            row["n_queries_pair"] = n_pair
            row["pair_r10"] = f(r["pair"]["pair_recall@10"][in_pair].mean()) if n_pair else None
            row["pair_r1"] = f(r["pair"]["pair_recall@1"][in_pair].mean()) if n_pair else None
        rows_out.append(row)
    ranked = [x for x in rows_out if x["n_queries_semantic"] >= MIN_N and x["strict_p10"] is not None]
    ranked.sort(key=lambda x: -x["strict_p10"])
    summary = {"best5_strict_p10": [(x["class"], round(x["strict_p10"], 3), x["n_queries_semantic"]) for x in ranked[:5]],
               "worst5_strict_p10": [(x["class"], round(x["strict_p10"], 3), x["n_queries_semantic"]) for x in ranked[-5:][::-1]],
               "classes_below_min_n": [(x["class"], x["n_queries_semantic"]) for x in rows_out if x["n_queries_semantic"] < MIN_N]}
    if r["pair"] is not None:
        rp = [x for x in rows_out if x.get("n_queries_pair", 0) >= MIN_N and x.get("pair_r10") is not None]
        rp.sort(key=lambda x: -x["pair_r10"])
        summary["best5_pair_r10"] = [(x["class"], round(x["pair_r10"], 3), x["n_queries_pair"]) for x in rp[:5]]
        summary["worst5_pair_r10"] = [(x["class"], round(x["pair_r10"], 3), x["n_queries_pair"]) for x in rp[-5:][::-1]]
    per_class[mk] = {"n_sem_queries": int(len(sem_rows)), "n_pair_queries": (int(len(r["pair_rows"])) if r["pair"] is not None else None),
                     "overall": {"strict_p10": f(M.nanmean(sem["strict_precision@10"])), "any_p10": f(M.nanmean(sem["precision@10"])),
                                 "pair_r10": f(r["pair"]["pair_recall@10"].mean()) if r["pair"] is not None else None},
                     "classes": rows_out, "summary": summary}

# ------------------------------------------------------------------ (2) paired bootstrap
def paired(a: np.ndarray, b: np.ndarray, idx: np.ndarray) -> dict:
    """delta = mean(b - a) over queries (NaN-pairs ignored inside each resample); percentile CI + two-sided p."""
    d = b - a
    obs = M.nanmean(d)
    s = d[idx]
    cnt = (~np.isnan(s)).sum(axis=1)
    bm = np.where(cnt > 0, np.nansum(s, axis=1) / np.maximum(cnt, 1), np.nan)
    lo, hi = np.nanpercentile(bm, [2.5, 97.5])
    n_le = (bm <= 0).sum()
    n_ge = (bm >= 0).sum()
    p = min(1.0, 2 * (min(n_le, n_ge) + 1) / (len(bm) + 1))
    return {"mean_from": M.nanmean(a), "mean_to": M.nanmean(b), "delta": obs, "ci_low": float(lo), "ci_high": float(hi),
            "p_value": float(p), "p_resolution": 2.0 / (len(bm) + 1), "n_queries": int(d.size), "n_defined": int((~np.isnan(d)).sum())}


bootstrap: dict = {}
PAIRS = [("A", "B"), ("B", "C"), ("A", "C")]
for mk in MODE_NAMES:
    bootstrap[mk] = {}
    for metric, grp, nq_key in (("pair_recall@10", "pair", "pair_rows"), ("strict_map@10", "sem", "sem_rows"), ("map@10", "sem", "sem_rows")):
        if R["A"][mk][grp] is None:
            continue
        n = len(R["A"][mk][nq_key])
        idx = M.bootstrap_indices(n, N_BOOT, SEED)  # SAME resamples for every config pair of this metric group
        res = {}
        for a, b in PAIRS:
            res[f"{b}-{a}"] = paired(R[a][mk][grp][metric], R[b][mk][grp][metric], idx)
        bootstrap[mk][metric] = res

# ------------------------------------------------------------------ (3) failure analysis
cat = pd.read_parquet(settings.artifacts_dir / "catalog" / "catalog_v1.parquet").set_index("patch_id")
SEASON = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring", 6: "summer", 7: "summer", 8: "summer",
          9: "autumn", 10: "autumn", 11: "autumn"}


def meta_of(row_idx: int) -> dict:
    pid = fs.patch_ids[row_idx]
    c = cat.loc[pid]
    t2, t1 = pd.Timestamp(c["timestamp_s2"]), pd.Timestamp(c["timestamp_s1"])
    gap = (t1 - t2).total_seconds() / 86400.0
    return {"patch_id": pid, "patch_id_s1": c["patch_id_s1"], "labels_19": list(c["labels_19"]) if c["labels_19"] is not None else None,
            "labels_43": list(c["labels_43"]) if c["labels_43"] is not None else None,
            "flags": list(c["quality_flags"]), "lat": float(c["lat"]), "lon": float(c["lon"]), "climatezone": int(c["climatezone"]),
            "timestamp_s1": str(t1), "timestamp_s2": str(t2), "gap_days_s1_minus_s2": gap, "abs_gap_days": abs(gap),
            "season_s1": SEASON[t1.month], "season_s2": SEASON[t2.month]}


def jac(a, b):
    a, b = set(a or []), set(b or [])
    return len(a & b) / len(a | b) if (a | b) else 0.0


failure_out: dict = {}
for (q, t) in (("s1", "s2"), ("s2", "s1")):
    mk = f"{q}->{t}"
    r = R["C"][mk]
    ranks = r["ranks"]
    rows = r["pair_rows"]
    md1 = r["md1"]
    rk1 = r["rk1"]
    order = np.lexsort((rows, -ranks))  # worst rank first, ties by row
    n_q = len(rows)
    ra = R["A"][mk]["ranks"]
    rb = R["B"][mk]["ranks"]
    worst = order[:N_FAIL]
    items = []
    for qi in worst:
        grow = int(rows[qi])
        top1_col = int(rk1.cand[qi, 0])
        top1_row = int(md1.gallery_rows[top1_col])
        qm, tm, om = meta_of(grow), meta_of(grow), meta_of(top1_row)
        item = {"query_row": grow, "rank_C": int(ranks[qi]), "rank_B": int(rb[qi]), "rank_A": int(ra[qi]),
                "gallery_size": int(len(md1.gallery_rows)),
                "query_patch_id": qm["patch_id"], "labels_19": qm["labels_19"], "flags": qm["flags"],
                "climatezone": qm["climatezone"], "season_s1": qm["season_s1"], "season_s2": qm["season_s2"],
                "timestamp_s1": qm["timestamp_s1"], "timestamp_s2": qm["timestamp_s2"], "gap_days_s1_minus_s2": qm["gap_days_s1_minus_s2"],
                "top1_patch_id": om["patch_id"], "top1_labels_19": om["labels_19"], "top1_jaccard_with_query": jac(qm["labels_19"], om["labels_19"]),
                "top1_shares_any_label": bool(set(qm["labels_19"] or []) & set(om["labels_19"] or [])),
                "top1_distance_km": None}
        from app.data.geo import haversine_km
        item["top1_distance_km"] = float(haversine_km(fs.lat[grow], fs.lon[grow], fs.lat[top1_row], fs.lon[top1_row]))
        if (q, t) == ("s1", "s2"):
            qrow = {"patch_id": qm["patch_id"], "patch_id_s1": qm["patch_id_s1"]}
            orow = {"patch_id": om["patch_id"], "patch_id_s1": om["patch_id_s1"]}
            from PIL import Image
            ims = [render_preview(qrow, settings, "s1", "composite", 256),
                   render_preview(qrow, settings, "s2", "rgb", 256),
                   render_preview(orow, settings, "s2", "rgb", 256)]
            canvas = Image.new("RGB", (256 * 3 + 20, 256), (255, 255, 255))
            for i, im in enumerate(ims):
                canvas.paste(im.convert("RGB"), (i * (256 + 10), 0))
            fn = f"fail_{len(items) + 1:02d}_rankC{int(ranks[qi])}_{qm['patch_id']}.png"
            canvas.save(FAIL_DIR / fn, optimize=True)
            item["png"] = f"failures/{fn}"
            item["png_panels"] = ["query S1 composite (VV,VH,VV-VH)", "true pair S2 rgb", "top-1 retrieved S2 rgb"]
        items.append(item)

    # population comparison: all queries vs worst 15 vs worst decile
    dec = order[: max(1, n_q // 10)]
    all_meta = [meta_of(int(x)) for x in rows]
    dec_idx = set(int(x) for x in dec)
    f15_idx = set(int(x) for x in worst)

    def pop_stats(sel):
        ms = [all_meta[i] for i in sel]
        gaps = np.array([m["abs_gap_days"] for m in ms])
        labs = Counter(l for m in ms for l in (m["labels_19"] or []))
        n = len(ms)
        return {"n": n, "median_abs_gap_days": float(np.median(gaps)), "mean_abs_gap_days": float(gaps.mean()),
                "frac_gap_gt_30d": float((gaps > 30).mean()),
                "frac_season_s1_ne_s2": float(np.mean([m["season_s1"] != m["season_s2"] for m in ms])),
                "season_s2": dict(Counter(m["season_s2"] for m in ms)), "season_s1": dict(Counter(m["season_s1"] for m in ms)),
                "mean_n_labels": float(np.mean([len(m["labels_19"] or []) for m in ms])),
                "frac_with_flags": float(np.mean([len(m["flags"]) > 0 for m in ms])),
                "label_share": {k: v / n for k, v in labs.items()}}

    st_all = pop_stats(range(n_q))
    st_f15 = pop_stats(sorted(int(i) for i in worst))
    st_dec = pop_stats(sorted(int(i) for i in dec))
    enrich = []
    for cname in BEN19:
        a_ = st_all["label_share"].get(cname, 0.0)
        d_ = st_dec["label_share"].get(cname, 0.0)
        f_ = st_f15["label_share"].get(cname, 0.0)
        enrich.append({"class": cname, "share_all": a_, "share_worst15": f_, "share_worst_decile": d_,
                       "ratio_decile": (d_ / a_) if a_ > 0 else None,
                       "n_all": int(round(a_ * n_q)), "n_worst_decile": int(round(d_ * len(dec)))})
    # correlation of rank with abs time gap (Spearman via ranks)
    absgap = np.array([m["abs_gap_days"] for m in all_meta])
    rr = pd.Series(ranks).rank().to_numpy()
    sp_gap = float(np.corrcoef(rr, pd.Series(absgap).rank().to_numpy())[0, 1])
    failure_out[mk] = {
        "n_queries": n_q, "gallery_size": int(len(md1.gallery_rows)), "rank_distribution_C": {
            "median": float(np.median(ranks)), "p90": float(np.percentile(ranks, 90)), "max": float(ranks.max()),
            "frac_rank_gt_50": float((ranks > 50).mean()), "frac_rank_gt_100": float((ranks > 100).mean()),
            "n_rank_gt_10": int((ranks > 10).sum())},
        "worst_items": items, "stats_all": {k: v for k, v in st_all.items() if k != "label_share"},
        "stats_worst15": {k: v for k, v in st_f15.items() if k != "label_share"},
        "stats_worst_decile": {k: v for k, v in st_dec.items() if k != "label_share"},
        "label_enrichment": sorted(enrich, key=lambda x: -(x["ratio_decile"] or 0)),
        "spearman_rank_vs_abs_gap_days": sp_gap,
        "top1_of_worst15": {"mean_jaccard": float(np.mean([i["top1_jaccard_with_query"] for i in items])),
                            "frac_shares_any_label": float(np.mean([i["top1_shares_any_label"] for i in items])),
                            "median_distance_km": float(np.median([i["top1_distance_km"] for i in items]))},
    }

# ------------------------------------------------------------------ write
result = {"setup": {"index": INDEX, "eval_id": EVAL_ID, "run_id": manifest["run_id"], "verification_weight": weight,
                    "rerank_depth": DEFAULT_RERANK_DEPTH, "split": "grouped_v1:test",
                    "index_heads_sha_matches_run": run_heads_sha == manifest["files"]["heads.pt"],
                    "n_test_patches": int((fs.split == "test").sum()), "min_n_for_ranking": MIN_N,
                    "n_boot": N_BOOT, "bootstrap_seed": SEED},
          "reproduction_check": {"max_abs_diff_vs_stored_report": max_repro_diff, "n_values": len(repro)},
          "per_class": per_class, "paired_bootstrap": bootstrap, "failure_analysis": failure_out}
(OUT / "results_analysis.json").write_text(json.dumps(result, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")

L = ["# Results analysis (grouped_v1 TEST, active setup)", "",
     f"Index `{INDEX}`, eval `{EVAL_ID}`, run `{manifest['run_id']}`, verification weight {weight}, rerank depth {DEFAULT_RERANK_DEPTH}. "
     f"Max |recomputed - stored report| = {max_repro_diff:.2e} over {len(repro)} values.", ""]
L.append("## 1. Per-class (config C)")
for mk in MODE_NAMES:
    pc = per_class[mk]
    L += ["", f"### {mk}  (sem queries {pc['n_sem_queries']}, pair queries {pc['n_pair_queries']})", "",
          "| class | n sem | strict P@10 | any P@10 | strict base | any base | n pair | pair R@10 |", "|---|---|---|---|---|---|---|---|"]
    fm = lambda v: "n/a" if v is None else f"{v:.3f}"  # noqa: E731
    for x in sorted(pc["classes"], key=lambda x: -(x["strict_p10"] or -1)):
        L.append(f"| {x['class']} | {x['n_queries_semantic']} | {fm(x['strict_p10'])} | {fm(x['any_p10'])} | {fm(x['strict_base_rate'])} | "
                 f"{fm(x['any_base_rate'])} | {x.get('n_queries_pair', '')} | {fm(x.get('pair_r10'))} |")
L += ["", "## 2. Paired bootstrap deltas", "", "| mode | metric | contrast | from | to | delta | 95% CI | p |", "|---|---|---|---|---|---|---|---|"]
for mk, d in bootstrap.items():
    for metric, res in d.items():
        for c, v in res.items():
            L.append(f"| {mk} | {metric} | {c} | {v['mean_from']:.4f} | {v['mean_to']:.4f} | {v['delta']:+.4f} | [{v['ci_low']:+.4f}, {v['ci_high']:+.4f}] | {v['p_value']:.4f} |")
L += ["", f"p = two-sided bootstrap p (min resolution {2 / (N_BOOT + 1):.4f}).", "", "## 3. Failures"]
for mk, fo in failure_out.items():
    L += ["", f"### {mk}", "", f"rank dist (C): {fo['rank_distribution_C']}", "", "| # | patch | rank C/B/A | labels | flags | gap d (S1-S2) | seasons S1/S2 | top1 labels | top1 Jacc |", "|---|---|---|---|---|---|---|---|---|"]
    for i, it in enumerate(fo["worst_items"], 1):
        L.append(f"| {i} | {it['query_patch_id']} | {it['rank_C']}/{it['rank_B']}/{it['rank_A']} | {'; '.join(it['labels_19'] or [])} | {','.join(it['flags'])} | "
                 f"{it['gap_days_s1_minus_s2']:+.1f} | {it['season_s1']}/{it['season_s2']} | {'; '.join(it['top1_labels_19'] or [])} | {it['top1_jaccard_with_query']:.2f} |")
(OUT / "results_analysis.md").write_text("\n".join(L) + "\n", encoding="utf-8")
print("done")
