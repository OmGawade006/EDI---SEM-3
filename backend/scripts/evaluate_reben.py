"""Second benchmark: evaluate on the BigEarthNet v2.0 (reBEN) OFFICIAL TEST subset embedded by kaggle/reben_test_embed.py.

The alignment heads are the ones trained locally on BEN-GE-8K (never on reBEN): heads trained on FROZEN CROMA features are
applied to the frozen-encoder embeddings, heads trained on FINE-TUNED-encoder features to the fine-tuned embeddings. Nothing is
tuned on reBEN; the verification weight (config C) is read from the existing BEN-GE VAL-tuned ``verifier.json``.

Usage (from backend/):
    python scripts/evaluate_reben.py --data-dir <kernel output dir> \\
        --frozen-run-id croma_base_heads_s0_20261122T024911 --ft-run-id <heads run on croma_base_reben_ft_ep8 features> \\
        --concat-run-id <heads run on croma_concat_frozen_ft features>   (concat = per-encoder L2-normalised [frozen | ft], built on the fly)
Writes artifacts/eval/reben_test_<id>/{report.json, report.md}   (<id> = --eval-id, default the fine-tuned (else frozen) run id).

Protocol (all on the same code as scripts/evaluate.py: app.evaluation.protocol / metrics / report.summarize)
    * gallery = the WHOLE embedded subset (all valid S1+S2 pairs with labels); queries = every gallery patch;
    * cross-modal: exact-pair R@1/5/10 + MRR, nothing excluded; same-modal: the query and everything <= 1.3 km removed;
    * semantic (any shared label) and strict (Jaccard >= 0.5) P/R/F1/mAP@{5,10,20}, NDCG@10, base rates, 95% bootstrap CIs;
    * configs per encoder: A raw embeddings, B + heads, C + semantic verification (weight tuned on BEN-GE VAL);
    * slices by contains_cloud_or_shadow / contains_seasonal_snow, per-class strict P@10.
The (Q x G) matrices of a 20k x 20k gallery do not fit in RAM, so queries are processed in chunks (``evaluate_mode_chunked``,
tested to be identical to ``protocol.evaluate_mode``).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import _common  # noqa: F401
import numpy as np
import pandas as pd

from app.data.labels import BEN19
from app.evaluation import metrics as M
from app.evaluation import protocol as P
from app.evaluation import report as R
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH, soft_jaccard
from app.training.data import FeatureSet, eval_dir
from app.training.heads import SAME_LOCATION_KM

DEFAULT_FROZEN_ENCODER = "croma_base"
DEFAULT_FT_ENCODER = "croma_base_reben_ft_ep8"
DEFAULT_CONCAT_ENCODER = "croma_concat_frozen_ft"
MODEL_KEYS = ("frozen", "ft", "concat")
MODEL_TITLES = {"frozen": "frozen", "ft": "fine-tuned", "concat": "combined (frozen|ft)"}
SLICE_FLAGS = ("contains_cloud_or_shadow", "contains_seasonal_snow")
CHUNK = 256


# ------------------------------------------------------------------------------------------ data
def labels_to_y19(labels_col) -> np.ndarray:
    idx = {c: i for i, c in enumerate(BEN19)}
    y = np.zeros((len(labels_col), len(BEN19)), dtype=np.float32)
    for r, ls in enumerate(labels_col):
        for lab in ls:
            if lab not in idx:
                raise ValueError(f"unknown BEN-19 label {lab!r} in reBEN meta")
            y[r, idx[lab]] = 1.0
    return y


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(1 << 22):
            h.update(block)
    return h.hexdigest()


@dataclass
class RebenData:
    meta: pd.DataFrame            # rows of the evaluated subset (all labeled, encoded)
    emb: dict[str, dict[str, np.ndarray]]   # {"frozen"|"ft"|"concat": {"s1","s2": (N, D) float32}}
    run_info: dict[str, Any]
    n_dropped: int                # rows of the kernel output not evaluated (not encoded / unlabeled)
    data_dir: Path


def l2_normalize32(x: np.ndarray) -> np.ndarray:
    """Row-wise L2 normalisation computed in float32 (zero rows stay zero)."""
    x = np.asarray(x, dtype=np.float32)
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(n, np.float32(1e-12))).astype(np.float32)


def build_concat_embeddings(frozen: dict[str, np.ndarray], ft: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """Exactly features/croma_concat_frozen_ft: per-encoder L2-normalise (float32) the frozen and fine-tuned embeddings, then
    hstack [frozen | ft] (768 + 768 = 1536-d)."""
    out = {}
    for m in ("s1", "s2"):
        if frozen[m].shape[0] != ft[m].shape[0]:
            raise ValueError(f"{m}: frozen has {frozen[m].shape[0]} rows, ft {ft[m].shape[0]}")
        out[m] = np.hstack([l2_normalize32(frozen[m]), l2_normalize32(ft[m])])
    return out


def load_reben_data(data_dir: Path, limit: int | None = None, concat: bool = False) -> RebenData:
    """Load meta.parquet + embeddings_{frozen,ft}_{s1,s2}.npy; keep encoded, labeled, positioned rows only."""
    data_dir = Path(data_dir)
    meta = pd.read_parquet(data_dir / "meta.parquet")
    n = len(meta)
    arrs: dict[str, dict[str, np.ndarray]] = {}
    for e in ("frozen", "ft"):
        arrs[e] = {}
        for m in ("s1", "s2"):
            f = data_dir / f"embeddings_{e}_{m}.npy"
            if not f.is_file():
                raise SystemExit(f"missing {f}")
            a = np.load(f, mmap_mode="r")
            if a.shape[0] != n:
                raise SystemExit(f"{f.name}: {a.shape[0]} rows but meta.parquet has {n} (outputs must be row-aligned)")
            arrs[e][m] = a
    enc = meta["encoded"].to_numpy(dtype=bool) if "encoded" in meta else np.ones(n, dtype=bool)
    has_lab = meta["labels_19"].map(len).to_numpy() > 0
    pos = np.isfinite(meta["lat"].to_numpy(dtype=float)) & np.isfinite(meta["lon"].to_numpy(dtype=float))
    keep = enc & has_lab & pos
    for e in arrs:
        for m in arrs[e]:  # rows flagged encoded must hold finite, non-zero embeddings
            a = np.asarray(arrs[e][m][np.flatnonzero(keep)], dtype=np.float32)
            bad = ~np.isfinite(a).all(1) | (np.abs(a).sum(1) == 0)
            keep[np.flatnonzero(keep)[bad]] = False
    rows = np.flatnonzero(keep)
    if limit:
        rows = rows[:limit]
    run_info_p = data_dir / "run_info.json"
    run_info = json.loads(run_info_p.read_text(encoding="utf-8")) if run_info_p.is_file() else {}
    emb = {e: {m: np.asarray(arrs[e][m][rows], dtype=np.float32) for m in ("s1", "s2")} for e in arrs}
    if concat:
        emb["concat"] = build_concat_embeddings(emb["frozen"], emb["ft"])
    return RebenData(meta=meta.iloc[rows].reset_index(drop=True), emb=emb, run_info=run_info, n_dropped=int(n - len(rows)), data_dir=data_dir)


def make_featureset(encoder: str, meta: pd.DataFrame, s1: np.ndarray, s2: np.ndarray) -> FeatureSet:
    n = len(meta)
    return FeatureSet(
        encoder=encoder, patch_ids=[str(p) for p in meta["patch_id"]], s1=s1, s2=s2,
        has_s1=np.ones(n, bool), has_s2=np.ones(n, bool),
        lat=meta["lat"].to_numpy(dtype=np.float64), lon=meta["lon"].to_numpy(dtype=np.float64),
        y19=labels_to_y19(meta["labels_19"]), has_labels=np.ones(n, bool), split=np.full(n, "test", dtype="<U5"),
    )


# ------------------------------------------------------------------------------ chunked evaluation
@dataclass
class ChunkedResult:
    res: P.ModeResult
    queries: np.ndarray   # (Q,) global row of every per-query value (same order as the metric arrays)


def evaluate_mode_chunked(
    fs: FeatureSet, query_mod: str, target_mod: str, emb: dict[str, np.ndarray],
    probs: dict[str, np.ndarray] | None = None, weight: float | None = None, chunk: int = CHUNK,
    depth: int = DEFAULT_RERANK_DEPTH, strict_jaccard: float = P.STRICT_JACCARD, same_location_km: float = SAME_LOCATION_KM,
) -> ChunkedResult:
    """Same result as ``protocol.evaluate_mode`` on a fully labeled set, with gallery = ALL rows and queries processed in
    chunks (never materialising the (Q, G) matrices of the whole subset). Uses protocol.rank_candidates / pair_ranks /
    pair_metrics / semantic_metrics unchanged."""
    use_sem = probs is not None and weight is not None
    cross = query_mod != target_mod
    gallery = np.flatnonzero(fs.has(target_mod) & fs.has_labels)
    qmask = fs.has(query_mod) & fs.has_labels
    if cross:
        qmask &= fs.has(target_mod)
    queries = np.flatnonzero(qmask)
    pos = {int(r): i for i, r in enumerate(gallery)}
    pair_acc: dict[str, list[np.ndarray]] = {}
    sem_acc: dict[str, list[np.ndarray]] = {}
    yg_all = fs.y19[gallery]
    for s in range(0, len(queries), chunk):
        q = queries[s: s + chunk]
        if cross:
            exclude = np.zeros((len(q), len(gallery)), dtype=bool)
            pair_col = np.array([pos[int(r)] for r in q], dtype=np.int64)
        else:
            dist = P.haversine_matrix(fs.lat[q], fs.lon[q], fs.lat[gallery], fs.lon[gallery])
            exclude = (dist <= same_location_km) | (q[:, None] == gallery[None, :])
            pair_col = np.full(len(q), -1, dtype=np.int64)
        md = P.ModeData(query_mod, target_mod, q, gallery, exclude, pair_col)
        sim = P.similarity(emb, md)
        sem = soft_jaccard(probs[query_mod][q], yg_all) if use_sem else None
        ranking = P.rank_candidates(sim, exclude, sem, float(weight or 0.0), depth)
        if cross:
            for k, v in P.pair_metrics(P.pair_ranks(sim, md, ranking if use_sem else None)).items():
                pair_acc.setdefault(k, []).append(v)
        for k, v in P.semantic_metrics(ranking, md, fs.y19[q], yg_all, strict_jaccard).items():
            sem_acc.setdefault(k, []).append(v)
    cat = lambda d: {k: np.concatenate(v) for k, v in d.items()}  # noqa: E731
    res = P.ModeResult(query_mod, target_mod, len(queries) if cross else 0, len(queries), len(gallery),
                       cat(pair_acc) if cross else {}, cat(sem_acc), None, None)
    return ChunkedResult(res, queries)


def parse_modes(modes) -> list[tuple[str, str]]:
    """None -> all four modes; else an iterable of 's1->s2' / 's1-s2' / 's1:s2' style strings (or (q, t) tuples) -> ordered subset of P.MODES."""
    if not modes:
        return list(P.MODES)
    want = set()
    for m in modes:
        if isinstance(m, tuple):
            want.add(m)
            continue
        parts = re.findall(r"s\d+", str(m).strip().lower())
        if len(parts) != 2 or (parts[0], parts[1]) not in P.MODES:
            raise SystemExit(f"unknown mode {m!r}; choose from {', '.join(R.mode_key(q, t) for q, t in P.MODES)}")
        want.add((parts[0], parts[1]))
    return [m for m in P.MODES if m in want]


def run_config(fs, emb, probs=None, weight=None, chunk=CHUNK, strict_jaccard=P.STRICT_JACCARD, log=None, modes=None) -> dict[tuple[str, str], ChunkedResult]:
    out = {}
    for q, t in parse_modes(modes):
        t0 = time.time()
        out[(q, t)] = evaluate_mode_chunked(fs, q, t, emb, probs, weight, chunk, strict_jaccard=strict_jaccard)
        if log:
            log(f"    {q}->{t}: {len(out[(q, t)].queries)} queries x {out[(q, t)].res.gallery_size} gallery in {time.time() - t0:.0f}s")
    return out


def subset_result(cr: ChunkedResult, mask: np.ndarray) -> P.ModeResult:
    """ModeResult restricted to the queries where ``mask`` (per query, aligned with cr.queries) is True."""
    r = cr.res
    n = int(mask.sum())
    return P.ModeResult(r.query_mod, r.target_mod, n if r.pair else 0, n, r.gallery_size,
                        {k: v[mask] for k, v in r.pair.items()}, {k: v[mask] for k, v in r.semantic.items()}, None, None)


# ------------------------------------------------------------------------------------------- report
def flat_metrics(results: dict[tuple[str, str], ChunkedResult], n_boot: int, seed: int) -> dict[str, Any]:
    flat = {}
    for (q, t), cr in results.items():
        for name, v in R.summarize(cr.res, n_boot, seed).items():
            flat[f"{R.mode_key(q, t)}/{name}"] = v
    return flat


def modes_block(results: dict[tuple[str, str], ChunkedResult], n_boot: int, seed: int) -> list[dict[str, Any]]:
    return [{"query": q, "target": t, "kind": P.mode_kind(q, t), "n_queries_pair": cr.res.n_pair_queries,
             "n_queries_semantic": cr.res.n_sem_queries, "gallery_size": cr.res.gallery_size,
             "metrics": R.summarize(cr.res, n_boot, seed)} for (q, t), cr in results.items()]


SLICE_KEYS = ("pair_recall@10", "pair_mrr", "precision@10", "map@10", "strict_precision@10", "strict_map@10", "strict_base_rate")


def slices_block(results, meta: pd.DataFrame, n_boot: int, seed: int) -> list[dict[str, Any]]:
    """Per-query metrics restricted to queries with flag == True / False (gallery stays the whole subset)."""
    out = []
    for flag in SLICE_FLAGS:
        vals = meta[flag].to_numpy(dtype=bool) if flag in meta else np.zeros(len(meta), dtype=bool)
        for value in (True, False):
            entry: dict[str, Any] = {"flag": flag, "value": value, "n_patches": int((vals == value).sum()), "modes": []}
            for (q, t), cr in results.items():
                m = vals[cr.queries] == value
                if m.sum() < 2:
                    entry["modes"].append({"query": q, "target": t, "n_queries": int(m.sum()), "metrics": {}})
                    continue
                summ = R.summarize(subset_result(cr, m), n_boot, seed)
                entry["modes"].append({"query": q, "target": t, "n_queries": int(m.sum()),
                                       "metrics": {k: summ[k] for k in SLICE_KEYS if k in summ}})
            out.append(entry)
    return out


def per_class_block(results, y19: np.ndarray, n_boot: int, seed: int) -> dict[str, Any]:
    """Strict P@10 (and its chance level) per class: mean over queries whose label set contains the class."""
    out: dict[str, Any] = {}
    for ci, cname in enumerate(BEN19):
        row: dict[str, Any] = {}
        for (q, t), cr in results.items():
            m = y19[cr.queries, ci] > 0
            if m.sum() < 1:
                row[R.mode_key(q, t)] = {"n_queries": 0, "strict_precision@10": None, "strict_base_rate": None}
                continue
            a = cr.res.semantic["strict_precision@10"][m]
            b = cr.res.semantic["strict_base_rate"][m]
            row[R.mode_key(q, t)] = {"n_queries": int(m.sum()),
                                     "strict_precision@10": M.bootstrap_mean_ci(a, n_boot=n_boot, seed=seed),
                                     "strict_base_rate": M.nanmean(b)}
        out[cname] = row
    return out


def encoder_report(
    *, label: str, fs: FeatureSet, run_id: str, model, verifier_weight: float | None, verifier_src: str | None,
    n_boot: int, seed: int, chunk: int, strict_jaccard: float, meta: pd.DataFrame, log=None,
    configs_wanted=None, modes=None, with_details: bool = True,
) -> dict[str, Any]:
    """Configs A (raw L2-normalised embeddings), B (+heads), C (+verification, only with a VAL-tuned weight).
    ``configs_wanted`` (e.g. ("B", "C")) restricts which configs are computed; ``modes`` restricts the retrieval modes;
    ``with_details=False`` skips the slice / per-class blocks (used for the extra seeds of a multi-seed run)."""
    from app.training.runs import embed_all, frozen_embeddings

    want = set(configs_wanted) if configs_wanted else {"A", "B", "C"}
    emb_b, probs_b = embed_all(model, fs)
    configs: list[tuple[str, dict, dict | None, float | None]] = []
    if "A" in want:
        configs.append(("A", frozen_embeddings(fs), None, None))
    if "B" in want:
        configs.append(("B", emb_b, None, None))
    if verifier_weight is not None and "C" in want:
        configs.append(("C", emb_b, probs_b, verifier_weight))
    if not configs:
        raise SystemExit(f"[{label}] no config to run (wanted {sorted(want)}; C needs a verifier weight)")
    ablation, results_by_cfg = [], {}
    for cid, e, p, w in configs:
        if log:
            log(f"  [{label}] config {cid}")
        res = run_config(fs, e, p, w, chunk, strict_jaccard, log, modes)
        results_by_cfg[cid] = res
        ablation.append({"id": cid, "label": R.CONFIG_LABELS[cid], "metrics": flat_metrics(res, n_boot, seed)})
    head_cfg = "C" if "C" in results_by_cfg else ("B" if "B" in results_by_cfg else "A")
    head = results_by_cfg[head_cfg]
    detail_cfgs = ("A", head_cfg) if with_details else ()
    return {
        "label": label, "run_id": run_id, "encoder": fs.encoder, "headline_config": head_cfg,
        "modes": modes_block(head, n_boot, seed), "ablation": ablation,
        "slices": {cid: slices_block(r, meta, n_boot, seed) for cid, r in results_by_cfg.items() if cid in detail_cfgs},
        "per_class_strict_precision@10": {cid: per_class_block(r, fs.y19, n_boot, seed) for cid, r in results_by_cfg.items() if cid in detail_cfgs},
        "verifier": ({"weight": verifier_weight, "tuned_on": "BEN-GE-8K val (never on reBEN)", "source": verifier_src}
                     if verifier_weight is not None else None),
    }


def _mean_std(vals: list[float | None]) -> tuple[float | None, float | None]:
    """Mean and sample std (ddof=1; 0.0 for a single value) of the non-None values."""
    v = np.array([x for x in vals if x is not None and np.isfinite(x)], dtype=np.float64)
    if v.size == 0:
        return None, None
    return float(v.mean()), (float(v.std(ddof=1)) if v.size > 1 else 0.0)


def aggregate_seeds(seed_reports: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Across-seed mean / std of every point value, per config. Config A (raw embeddings) does not depend on the heads, so it is computed
    once (first seed) and reported with std 0 and ``seed_independent``."""
    cfg_ids = list(dict.fromkeys(a["id"] for r in seed_reports for a in r["ablation"]))
    out = []
    for cid in cfg_ids:
        per_seed = [next(a for a in r["ablation"] if a["id"] == cid) for r in seed_reports if any(a["id"] == cid for a in r["ablation"])]
        ids = [r["run_id"] for r in seed_reports if any(a["id"] == cid for a in r["ablation"])]
        metrics = {}
        for k in per_seed[0]["metrics"]:
            vals = [a["metrics"][k]["value"] if a["metrics"].get(k) else None for a in per_seed]
            mean, std = _mean_std(vals)
            metrics[k] = {"mean": mean, "std": std, "values": vals}
        out.append({"id": cid, "label": per_seed[0]["label"], "n_seeds": len(per_seed), "run_ids": ids,
                    "seed_independent": cid == "A", "std_ddof": 1, "metrics": metrics})
    return out


def build_reben_report(
    *, data: RebenData, heads: dict[str, Any], eval_id: str, n_boot: int = 1000, seed: int = 0, chunk: int = CHUNK,
    strict_jaccard: float = P.STRICT_JACCARD, log=None, configs=None, modes=None,
) -> dict[str, Any]:
    """``heads``: {"frozen"|"ft"|"concat": H} with H = {"model": AlignmentModel, "encoder": str, "run_id": str, "weight": float|None,
    "verifier_src": str|None} (one training run) or a LIST of such dicts (several seeds -> mean +/- std across seeds, plus every
    seed's bootstrap CIs). ``configs`` (e.g. ("B", "C")) and ``modes`` (e.g. ("s1->s2", "s2->s1")) restrict what is computed."""
    t0 = time.time()
    encoders: dict[str, Any] = {}
    mode_list = parse_modes(modes)
    for key in MODEL_KEYS:
        if key not in heads:
            continue
        hs = heads[key] if isinstance(heads[key], (list, tuple)) else [heads[key]]
        if key not in data.emb:
            raise SystemExit(f"{key}: embeddings not loaded (for concat pass concat=True to load_reben_data)")
        reps = []
        for si, h in enumerate(hs):
            fs = make_featureset(h["encoder"], data.meta, data.emb[key]["s1"], data.emb[key]["s2"])
            if fs.dim != h["model"].cfg.in_dim:
                raise SystemExit(f"{key}: embeddings have dim {fs.dim} but heads expect {h['model'].cfg.in_dim}")
            if log:
                log(f"evaluating {key} encoder with heads {h['run_id']} on {fs.n} patches (seed {si + 1}/{len(hs)})")
            wanted = configs
            if si > 0 and (configs is None or "A" in configs):   # A does not depend on the heads: computed once
                wanted = tuple(c for c in (configs or ("A", "B", "C")) if c != "A")
                if not wanted:
                    continue
            reps.append(encoder_report(label=key, fs=fs, run_id=h["run_id"], model=h["model"], verifier_weight=h.get("weight"),
                                       verifier_src=h.get("verifier_src"), n_boot=n_boot, seed=seed, chunk=chunk,
                                       strict_jaccard=strict_jaccard, meta=data.meta, log=log,
                                       configs_wanted=wanted, modes=modes, with_details=(si == 0)))
        enc = reps[0]
        if len(reps) > 1:
            enc["run_ids"] = [r["run_id"] for r in reps]
            enc["multi_seed"] = {"n_seeds": len(reps), "std_ddof": 1, "ablation": aggregate_seeds(reps),
                                 "per_seed": [{"run_id": r["run_id"], "headline_config": r["headline_config"], "ablation": r["ablation"],
                                               "verifier": r["verifier"]} for r in reps]}
        encoders[key] = enc
    if not encoders:
        raise SystemExit("nothing to evaluate: pass --frozen-run-id, --ft-run-id and/or --concat-run-id")
    primary = encoders.get("concat") or encoders.get("ft") or encoders["frozen"]
    meta = data.meta
    ri = data.run_info
    sel = ri.get("selection", {})
    protocol = {
        "benchmark": "reBEN (BigEarthNet v2.0) official test split, leakage-guarded subset",
        "n_gallery": int(len(meta)), "n_dropped_from_kernel_output": data.n_dropped, "same_location_km": SAME_LOCATION_KM,
        "same_location_applies_to": "same-modal modes only (cross-modal: nothing excluded; exact pair is the target)",
        "gallery": "whole evaluated subset (all valid S1+S2 pairs with BEN-19 labels); queries = every gallery patch",
        "k_values": list(P.K_VALUES), "ndcg_k": P.NDCG_K, "pair_ks": list(P.PAIR_KS), "strict_jaccard": strict_jaccard,
        "n_boot": n_boot, "bootstrap_seed": seed, "rerank_depth": DEFAULT_RERANK_DEPTH, "query_chunk": chunk,
        "rank_ties": "rank = 1 + number of strictly higher scores",
        "nothing_tuned_on_reben": True,
        "modes": [R.mode_key(q, t) for q, t in mode_list], "configs_requested": list(configs) if configs else ["A", "B", "C"],
        "n_seeds": {k: len(e.get("run_ids", [e["run_id"]])) for k, e in encoders.items()},
    }
    multi = any("multi_seed" in e for e in encoders.values())
    dataset = {
        "selection": {k: v for k, v in sel.items() if k != "countries"}, "countries": sel.get("countries"),
        "run_info": {k: ri.get(k) for k in ("started_utc", "device", "torch_version", "n_selected", "n_encoded", "n_missing",
                                            "extract_seconds", "extract_stopped_for_time", "seconds_total", "croma_weights",
                                            "finetuned_model", "norm_stats", "encode")},
        "meta_sha256": sha256_file(data.data_dir / "meta.parquet"),
        "embedding_sha256": {f"{e}_{m}": sha256_file(data.data_dir / f"embeddings_{e}_{m}.npy") for e in ("frozen", "ft") for m in ("s1", "s2")},
        "label_counts_evaluated": {c: int(v) for c, v in zip(BEN19, labels_to_y19(meta["labels_19"]).sum(0))},
        "flag_counts_evaluated": {f: int(meta[f].astype(bool).sum()) if f in meta else None for f in SLICE_FLAGS},
    }
    notes = [
        "All numbers are computed from the kernel's embeddings with the code in app/evaluation (chunked over queries); nothing is estimated.",
        "Heads were trained on BEN-GE-8K only (train split), early-stopped on BEN-GE val; reBEN is used for scoring only. The verification "
        "weight comes from the existing BEN-GE VAL tuning (verifier.json); it was not re-tuned.",
        "Leakage guard: the subset excludes every reBEN patch that is a BigEarthNet-v1 name match of any BEN-GE-8K patch or lies within 1.3 km "
        "of any BEN-GE-8K patch (train, val and test). The fine-tuned encoder additionally never saw reBEN test patches (train/val subsets only).",
        "Domain shift to keep in mind: BEN-GE-8K is BigEarthNet v1 (Sentinel-2 L2A, 43->19 mapping); reBEN is re-processed (cleaner masks, new labels). "
        "The frozen encoder is normalised with BEN-GE-8K train stats, the fine-tuned one with reBEN train-subset stats (as trained).",
        "The cloud/snow slices are only informative if the kernel's meta.parquet carries patches with those flags; the main reBEN metadata.parquet "
        "contains none (flagged patches are in a separate parquet), in which case the True slice is empty.",
        "Gallery size is ~20k, so chance levels (base_rate / strict_base_rate) and precision values are not comparable with the 800-patch BEN-GE test gallery.",
        R.RELEVANCE_SENTENCE.format(thr=strict_jaccard),
    ]
    if multi:
        notes.append(
            "Heads: SEVERAL training runs per model (" + "; ".join(f"{k}: {', '.join(e.get('run_ids', [e['run_id']]))}" for k, e in encoders.items())
            + "). Multi-seed tables give mean +/- sample std (ddof=1) over the seeds' point values; the [CI] columns of each seed's own "
            "tables (and the first seed's headline / slice / per-class blocks) only cover query resampling. Config A has no heads, "
            "so it is computed once (std 0). A verification weight shared by several seeds is the one tuned for the first seed on BEN-GE VAL "
            "unless overridden on the command line (see the 'verifier' block of each model).")
    else:
        notes.append(
            "Heads: ONE training run per model (" + "; ".join(f"{k}: {e['run_id']}" for k, e in encoders.items())
            + "), seed 0 where the run id says _s0_; no seed-to-seed spread is reflected in the CIs (they only cover query resampling).")
    if configs or modes:
        notes.append(f"Subset run: configs {protocol['configs_requested']}, modes {protocol['modes']} (not the full A/B/C x 4-mode protocol).")
    if "concat" in encoders:
        notes.append("Combined model: per-encoder L2-normalised (float32) frozen and fine-tuned reBEN embeddings, hstacked [frozen | ft] to 1536-d on the fly, "
                     "built exactly as features/croma_concat_frozen_ft; scored with the heads trained on that BEN-GE feature set.")
    report = {
        "schema_version": R.SCHEMA_VERSION, "kind": "reben_test", "available": True, "run_id": eval_id, "encoder": primary["encoder"],
        "hardware": R.hardware_string(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": "reben_v2:test_subset", "headline_config": primary["headline_config"],
        "modes": primary["modes"], "ablation": primary["ablation"],
        "encoders": encoders, "protocol": protocol, "dataset": dataset, "notes": notes,
        "seconds": round(time.time() - t0, 1),
    }
    return report


# ------------------------------------------------------------------------------------------ markdown
def render_markdown(report: dict[str, Any]) -> str:
    L: list[str] = [f"# reBEN test benchmark: {report['run_id']}", ""]
    p, d = report["protocol"], report["dataset"]
    sel = d["selection"]
    L.append(f"- Split: reBEN v2.0 official TEST, subset of {p['n_gallery']} patches (requested {sel.get('subset_requested')}, seed {sel.get('seed')}); "
             f"gallery = whole subset; same-modal exclusion {p['same_location_km']} km; bootstrap {p['n_boot']} (95% CI)")
    L.append(f"- Pool: {sel.get('n_test_split')} test patches, {sel.get('n_test_excluded_leakage_guard')} removed by the BEN-GE leakage guard, "
             f"{sel.get('n_test_unlabeled_dropped')} unlabeled; exclusion list sha256 `{str(sel.get('exclusion_sha256'))[:16]}`, guard {sel.get('exclusion_guard_splits')}")
    L.append(f"- Hardware: {report['hardware']}  |  created {report['created']}")
    L.append("")
    names = ["pair_recall@1", "pair_recall@5", "pair_recall@10", "pair_mrr", "precision@10", "recall@10", "f1@10", "map@10", "ndcg@10"]
    modes = report_modes(report)
    if any("multi_seed" in e for e in report["encoders"].values()):
        L.extend(multi_seed_section(report, names, modes))
    if len(report["encoders"]) > 1:
        L.extend(side_by_side(report, names))
    skeys = ["base_rate", "strict_base_rate", "strict_precision@10", "strict_recall@10", "strict_f1@10", "strict_map@10"]
    for key, enc in report["encoders"].items():
        heads_txt = ", ".join(f"`{r}`" for r in enc["run_ids"]) if "run_ids" in enc else f"`{enc['run_id']}`"
        L.append(f"## Encoder `{enc['label']}` ({enc['encoder']}), heads {heads_txt}, headline config {enc['headline_config']}"
                 + (" (blocks below: first seed only)" if "run_ids" in enc else ""))
        L.append("")
        if enc["verifier"]:
            L.append(f"Verification weight {enc['verifier']['weight']} ({enc['verifier']['tuned_on']}; {enc['verifier']['source']}).")
            L.append("")
        for row in enc["ablation"]:
            L.append(f"### {row['id']}: {row['label']}")
            L.append("")
            L.append("| mode | " + " | ".join(names) + " |")
            L.append("|---|" + "---|" * len(names))
            for q, t in modes:
                L.append(f"| {q}->{t} | " + " | ".join(R._fmt(row["metrics"].get(f"{R.mode_key(q, t)}/{n}")) for n in names) + " |")
            L.append("")
            L.append("Strict relevance and chance levels:")
            L.append("")
            L.append("| mode | " + " | ".join(skeys) + " |")
            L.append("|---|" + "---|" * len(skeys))
            for q, t in modes:
                L.append(f"| {q}->{t} | " + " | ".join(R._fmt(row["metrics"].get(f"{R.mode_key(q, t)}/{n}")) for n in skeys) + " |")
            L.append("")
        for cid, sl in enc["slices"].items():
            L.append(f"### Slices (config {cid}): queries by flag, gallery = whole subset")
            L.append("")
            L.append("| flag | value | patches | mode | queries | " + " | ".join(SLICE_KEYS) + " |")
            L.append("|---|---|---|---|---|" + "---|" * len(SLICE_KEYS))
            for e in sl:
                for m in e["modes"]:
                    cells = [R._fmt(m["metrics"].get(k)) for k in SLICE_KEYS]
                    L.append(f"| {e['flag']} | {e['value']} | {e['n_patches']} | {m['query']}->{m['target']} | {m['n_queries']} | " + " | ".join(cells) + " |")
            L.append("")
        for cid, pc in enc["per_class_strict_precision@10"].items():
            L.append(f"### Per-class strict P@10 (config {cid}): queries whose label set contains the class (value [CI] / chance, n queries of the first mode)")
            L.append("")
            mk = [R.mode_key(q, t) for q, t in modes]
            L.append("| class | n | " + " | ".join(mk) + " |")
            L.append("|---|---|" + "---|" * len(mk))
            for cname, row in pc.items():
                n0 = row[mk[0]]["n_queries"]
                cells = []
                for k in mk:
                    c = row[k]
                    base = "n/a" if c["strict_base_rate"] is None else f"{c['strict_base_rate']:.3f}"
                    cells.append(f"{R._fmt(c['strict_precision@10'])} / {base}")
                L.append(f"| {cname} | {n0} | " + " | ".join(cells) + " |")
            L.append("")
    L.append("## Notes")
    L.append("")
    for n in report["notes"]:
        L.append(f"- {n}")
    return "\n".join(L) + "\n"


def report_modes(report: dict[str, Any]) -> list[tuple[str, str]]:
    return parse_modes(report.get("protocol", {}).get("modes"))


def _fmt_ms(v: dict[str, Any] | None) -> str:
    if not v or v.get("mean") is None:
        return "n/a"
    return f"{v['mean']:.3f} ± {v['std']:.3f}"


def multi_seed_section(report: dict[str, Any], names: list[str], modes: list[tuple[str, str]]) -> list[str]:
    """Mean ± std across seeds (sample std, ddof=1) per mode, for every multi-seed model at every config it ran."""
    L = ["## Multi-seed summary (mean ± std over the heads' training seeds)", ""]
    for key, enc in report["encoders"].items():
        ms = enc.get("multi_seed")
        if not ms:
            continue
        L.append(f"### `{key}`: {ms['n_seeds']} seeds ({', '.join(enc['run_ids'])})")
        L.append("")
        for row in ms["ablation"]:
            L.append(f"Config {row['id']}: {row['label']} ({row['n_seeds']} seed(s)" + ("; no heads involved, std 0" if row["seed_independent"] else "") + ")")
            L.append("")
            L.append("| mode | " + " | ".join(names) + " |")
            L.append("|---|" + "---|" * len(names))
            for q, t in modes:
                L.append(f"| {q}->{t} | " + " | ".join(_fmt_ms(row["metrics"].get(f"{R.mode_key(q, t)}/{n}")) for n in names) + " |")
            L.append("")
        v = enc.get("verifier")
        if v:
            L.append(f"Verification weight used for every seed: {v['weight']} ({v['source']}).")
            L.append("")
    return L


def side_by_side(report: dict[str, Any], names: list[str]) -> list[str]:
    """One table per mode: every model (frozen / fine-tuned / combined) at its headline config, plus config A.
    Multi-seed models show mean ± std over seeds, single-seed ones the point value with its bootstrap CI."""
    encs = report["encoders"]
    L = ["## Side by side: " + " / ".join(MODEL_TITLES.get(k, k) for k in encs), ""]
    for q, t in report_modes(report):
        L.append(f"### {q}->{t}")
        L.append("")
        L.append("| model | config | " + " | ".join(names) + " |")
        L.append("|---|---|" + "---|" * len(names))
        for key, enc in encs.items():
            by_id = {a["id"]: a for a in enc["ablation"]}
            ms = {a["id"]: a for a in enc["multi_seed"]["ablation"]} if "multi_seed" in enc else {}
            for cid in dict.fromkeys(["A", enc["headline_config"]]):
                if cid not in by_id:
                    continue
                if cid in ms:
                    cells = [_fmt_ms(ms[cid]["metrics"].get(f"{R.mode_key(q, t)}/{n}")) for n in names]
                else:
                    cells = [R._fmt(by_id[cid]["metrics"].get(f"{R.mode_key(q, t)}/{n}")) for n in names]
                L.append(f"| {MODEL_TITLES.get(key, key)} | {cid} | " + " | ".join(cells) + " |")
        L.append("")
    return L


# --------------------------------------------------------------------------------------------- cli
def find_verifier_json(settings, run_id: str) -> Path | None:
    """eval/<id>/verifier.json of an existing BEN-GE evaluation whose report.json run_id == run_id (VAL-tuned weight)."""
    root = eval_dir(settings)
    cands = []
    for d in sorted(root.glob("*")):
        rj, vj = d / "report.json", d / "verifier.json"
        if d.name.startswith("reben_test_") or not (rj.is_file() and vj.is_file()):
            continue
        try:
            if json.loads(rj.read_text(encoding="utf-8")).get("run_id") == run_id:
                obj = json.loads(vj.read_text(encoding="utf-8")).get("objective")
                # the original balanced tuning wins over later re-tunings (e.g. objective fusion_r1) so a default lookup stays
                # reproducible; a re-tuned weight is chosen explicitly with --verifier-weight-<model> / --verifier-json-<model>
                cands.append((obj in (None, "balanced"), vj.stat().st_mtime, vj))
        except (OSError, ValueError):
            continue
    return max(cands)[2] if cands else None


def load_heads(settings, key: str, run_id: str, expected_encoder: str, verifier_json: str | None, no_verify: bool, log,
               weight_override: float | None = None, quiet_missing: bool = False) -> dict[str, Any]:
    """``weight_override`` (--verifier-weight-<model>) replaces the verifier.json weight (e.g. a re-tuned one); ``quiet_missing`` suppresses
    the 'no verifier.json' warning (the caller fills in a shared weight)."""
    from app.training.runs import load_run

    model, cfg = load_run(settings, run_id)
    if cfg["encoder"] != expected_encoder:
        raise SystemExit(f"{key}: run {run_id} was trained on encoder {cfg['encoder']!r}, expected {expected_encoder!r}. Heads must match the "
                         f"encoder that produced the embeddings (frozen heads <-> frozen embeddings, fine-tuned heads <-> fine-tuned embeddings).")
    weight, src = None, None
    if not no_verify:
        if weight_override is not None:
            weight, src = float(weight_override), "command-line override (--verifier-weight-" + key + ")"
            return {"model": model, "encoder": cfg["encoder"], "run_id": run_id, "weight": weight, "verifier_src": src}
        vj = Path(verifier_json) if verifier_json else find_verifier_json(settings, run_id)
        if vj is not None and vj.is_file():
            v = json.loads(vj.read_text(encoding="utf-8"))
            if v.get("tuned_on") != "val":
                raise SystemExit(f"{vj}: weight was not tuned on val")
            weight, src = float(v["weight"]), str(vj)
        elif not quiet_missing:
            log(f"WARNING [{key}]: no VAL-tuned verifier.json found for run {run_id}; config C is skipped (never tuned on reBEN). "
                f"Run scripts/evaluate.py --run-id {run_id} first or pass --{key}-verifier-json / --verifier-weight-{key}.")
    return {"model": model, "encoder": cfg["encoder"], "run_id": run_id, "weight": weight, "verifier_src": src}


def load_head_runs(settings, key: str, run_ids: list[str], expected_encoder: str, verifier_json: str | None, no_verify: bool, log,
                   weight_override: float | None = None) -> list[dict[str, Any]]:
    """One heads dict per run id. A seed without its own VAL-tuned verifier.json reuses the weight of the first seed that has one."""
    out = [load_heads(settings, key, r, expected_encoder, verifier_json, no_verify, log, weight_override, quiet_missing=(i > 0))
           for i, r in enumerate(run_ids)]
    donor = next((h for h in out if h["weight"] is not None), None)
    for h in out:
        if h["weight"] is None and donor is not None and not no_verify:
            log(f"[{key}] run {h['run_id']} has no verifier.json of its own; reusing weight {donor['weight']} from {donor['run_id']}")
            h["weight"], h["verifier_src"] = donor["weight"], f"{donor['verifier_src']} (weight of {donor['run_id']}, reused)"
    return out


def _run_ids(values: list[str] | None) -> list[str]:
    """--x-run-id accepts several ids, space or comma separated."""
    return [r for v in (values or []) for r in v.split(",") if r]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", required=True, help="kernel output dir (meta.parquet, embeddings_*.npy, run_info.json)")
    ap.add_argument("--frozen-run-id", nargs="+", default=None, help="heads trained on FROZEN croma_base features (BEN-GE-8K); several ids (seeds) -> mean +/- std")
    ap.add_argument("--ft-run-id", nargs="+", default=None, help="heads trained on FINE-TUNED encoder features (BEN-GE-8K); several ids allowed")
    ap.add_argument("--concat-run-id", nargs="+", default=None, help="heads trained on the CONCATENATED [frozen|ft] features (built on the fly); several ids allowed")
    ap.add_argument("--frozen-encoder", default=DEFAULT_FROZEN_ENCODER)
    ap.add_argument("--ft-encoder", default=DEFAULT_FT_ENCODER)
    ap.add_argument("--concat-encoder", default=DEFAULT_CONCAT_ENCODER)
    for k in MODEL_KEYS:
        ap.add_argument(f"--{k}-verifier-json", f"--verifier-json-{k}", dest=f"{k}_verifier_json", default=None,
                        help=f"verifier.json (tuned_on=val) to take the {k} model's config-C weight from")
        ap.add_argument(f"--verifier-weight-{k}", dest=f"verifier_weight_{k}", type=float, default=None,
                        help=f"override the {k} model's config-C weight (e.g. a re-tuned one); used for every seed")
    ap.add_argument("--configs", nargs="+", default=None, choices=["A", "B", "C"], help="only compute these configs (default A B C); C needs a verifier weight")
    ap.add_argument("--modes", nargs="+", default=None, help="only these modes, e.g. s1->s2 s2->s1 (default all four)")
    ap.add_argument("--no-verify", action="store_true", help="skip config C")
    ap.add_argument("--eval-id", default=None)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=CHUNK, help="queries per chunk (memory ~ chunk x gallery x 24 B)")
    ap.add_argument("--strict-jaccard", type=float, default=P.STRICT_JACCARD)
    ap.add_argument("--limit", type=int, default=None, help="debug: evaluate only the first N valid rows")
    a = ap.parse_args(argv)
    runs = {"frozen": _run_ids(a.frozen_run_id), "ft": _run_ids(a.ft_run_id), "concat": _run_ids(a.concat_run_id)}
    if not any(runs.values()):
        ap.error("give --frozen-run-id, --ft-run-id and/or --concat-run-id")
    modes = parse_modes(a.modes) if a.modes else None   # validates early
    configs = tuple(dict.fromkeys(a.configs)) if a.configs else None
    settings, logger = _common.init("evaluate_reben")
    log = logger.info
    data = load_reben_data(Path(a.data_dir), a.limit, concat=bool(runs["concat"]))
    log("loaded %d evaluable patches (%d rows of the kernel output not usable)", len(data.meta), data.n_dropped)
    heads: dict[str, Any] = {}
    for k in MODEL_KEYS:
        if not runs[k]:
            continue
        hs = load_head_runs(settings, k, runs[k], getattr(a, f"{k}_encoder"), getattr(a, f"{k}_verifier_json"), a.no_verify, log,
                            getattr(a, f"verifier_weight_{k}"))
        heads[k] = hs if len(hs) > 1 else hs[0]     # a single run keeps the single-seed report format
    first = next(runs[k][0] for k in ("concat", "ft", "frozen") if runs[k])
    n_seeds = max(len(v) for v in runs.values())
    eval_id = a.eval_id or f"reben_test_{first}" + (f"_{n_seeds}seeds" if n_seeds > 1 else "")
    if not eval_id.startswith("reben_test_"):
        eval_id = "reben_test_" + eval_id
    report = build_reben_report(data=data, heads=heads, eval_id=eval_id, n_boot=a.n_boot, seed=a.seed, chunk=a.chunk,
                                strict_jaccard=a.strict_jaccard, log=lambda m: log(m), configs=configs, modes=modes)
    out = eval_dir(settings) / eval_id
    out.mkdir(parents=True, exist_ok=True)
    (out / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    (out / "report.md").write_text(render_markdown(report), encoding="utf-8")
    log("wrote %s", out)
    print(json.dumps({"eval_id": eval_id, "dir": str(out), "n_gallery": len(data.meta), "seconds": report["seconds"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
