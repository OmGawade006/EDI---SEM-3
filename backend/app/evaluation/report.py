"""Build the evaluation report (report.json / report.md) from feature sets, embeddings and heads.

report.json schema (``schema_version`` 1) -- directly usable for ``GET /api/v1/evaluation``::

    {
      "schema_version": 1,
      "available": true,
      "run_id": str,                     # run id, or "frozen_<encoder>" for a frozen-only report
      "encoder": str,
      "hardware": str,
      "created": iso8601,
      "split": "grouped_v1:test",
      "headline_config": "A"|"C",        # config whose numbers are in ``modes`` (C when heads exist, else A)
      "modes": [ {"query","target","kind","n_queries_pair","n_queries_semantic","gallery_size",
                  "metrics": {name: {"value","ci_low","ci_high"}}} x4 ],
      "ablation": [ {"id":"A"|"B"|"C","label":str,"metrics": {"<q>-><t>/<name>": {"value","ci_low","ci_high"}}} ],
      "confidence": {"ece": float, "n": int, "model": str, "bins": [{"lo","hi","n","mean_confidence",
                     "empirical_accuracy"}], "variants": {...}} | null,
      "seeds": {"run_ids": [...], "headline_metrics": {"<q>-><t>/<name>": {"mean","std","n"}}} | null,
      "latency": {...} | null,
      "verifier": {"weight","tuned_on":"val","grid":[{"weight","val_map@10"}]} | null,
      "verifier_predicted": {...same keys as verifier, "config":"C'","candidate_labels":"predicted"}  # optional
      "protocol": {..., "verify_labels": "catalog"|"catalog+predicted"|null}, "notes": [str]
    }

Optional config ``C'`` (``verify_labels="predicted"``, appended to ``ablation``): semantic verification where the
candidate labels are the label head's predictions instead of the catalogue labels (C is circular because the
catalogue labels are also the relevance labels). ``seeds.ablation_metrics`` (only with C') holds per-config
mean/std over seeds. All additions are optional keys; existing keys are unchanged.

Metric names: ``pair_recall@{1,5,10}``, ``pair_mrr`` (cross-modal exact pair) and, for every mode,
``precision@{5,10,20}``, ``recall@{5,10,20}``, ``f1@{5,10,20}``, ``map@{5,10,20}``, ``ndcg@10``, the same
four families prefixed ``strict_`` (relevant iff label Jaccard >= protocol.strict_jaccard), and the chance
levels ``base_rate`` / ``strict_base_rate``.
CIs are 95% percentile bootstraps over queries (None when n_boot = 0). A metric whose value is None is
undefined (no relevant item for any query) and the UI must show "not yet measured".
"""

from __future__ import annotations

import os
import platform
from datetime import datetime, timezone
from typing import Any

import numpy as np

from app.evaluation import metrics as M
from app.evaluation import protocol as P
from app.retrieval.confidence import ConfidenceBundle, feature_matrix, fit_bundle
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH
from app.training.data import FeatureSet

SCHEMA_VERSION = 1
WEIGHT_GRID: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0)
CONFIG_LABELS = {
    "A": "Frozen encoder embeddings (no heads)",
    "B": "A + trained alignment heads",
    "C": "B + semantic verification (label head, weight tuned on VAL)",
    "C'": "B + semantic verification with PREDICTED candidate labels (label head on query AND candidate; "
          "no candidate ground truth; weight tuned on VAL)",
}
PRED_CONFIG_ID = "C'"
SUMMARY_KEYS = ("pair_recall@10", "pair_mrr", "precision@10", "recall@10", "map@10", "ndcg@10")
STRICT_KEYS = ("base_rate", "strict_base_rate", "strict_precision@10", "strict_recall@10", "strict_f1@10", "strict_map@10")
RELEVANCE_SENTENCE = (
    "Two relevance definitions are reported: \"any shared label\" (a candidate is relevant if it shares at least one "
    "BigEarthNet-19 label with the query; unprefixed metrics, `base_rate`) and \"strict\" (relevant only if the label-set "
    "Jaccard similarity is >= {thr}; `strict_` metrics, `strict_base_rate`). The base rates are the chance level: the mean "
    "fraction of the gallery that is relevant for a query."
)


def total_ram_bytes() -> int | None:
    """Total physical RAM in bytes (GlobalMemoryStatusEx on Windows, os.sysconf elsewhere); None if unknown."""
    if os.name == "nt":
        try:
            import ctypes

            class MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            ms = MEMORYSTATUSEX()
            ms.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
                return int(ms.ullTotalPhys) or None
        except Exception:  # noqa: BLE001
            return None
        return None
    try:
        return int(os.sysconf("SC_PAGE_SIZE")) * int(os.sysconf("SC_PHYS_PAGES"))
    except (ValueError, OSError, AttributeError):
        return None


def hardware_string() -> str:
    cpu = platform.processor() or platform.machine()
    parts = [cpu, f"{os.cpu_count()} logical cores"]
    ram = total_ram_bytes()
    if ram:
        parts.append(f"{ram / 2**30:.1f} GB RAM")
    parts.append(f"{platform.system()} {platform.release()}")
    try:
        import torch

        parts.append(f"torch {torch.__version__} (CUDA {'available' if torch.cuda.is_available() else 'not available'})")
    except Exception:  # noqa: BLE001
        pass
    return ", ".join(parts)


def mode_key(q: str, t: str) -> str:
    return f"{q}->{t}"


def summarize(res: P.ModeResult, n_boot: int, seed: int) -> dict[str, dict[str, float | None]]:
    """{metric: {value, ci_low, ci_high}} for one mode (bootstrap over queries, shared indices per group)."""
    out: dict[str, dict[str, float | None]] = {}
    for group, n in ((res.pair, res.n_pair_queries), (res.semantic, res.n_sem_queries)):
        if not group:
            continue
        idx = M.bootstrap_indices(n, n_boot, seed) if n_boot > 0 and n > 1 else None
        for name, vec in group.items():
            out[name] = M.bootstrap_mean_ci(vec, n_boot=n_boot, seed=seed, boot_idx=idx)
    return out


def run_modes(
    fs: FeatureSet, split: str, emb: dict[str, np.ndarray], probs: dict[str, np.ndarray] | None = None,
    weight: float | None = None, strict_jaccard: float = P.STRICT_JACCARD, verify_labels: str = "catalog",
) -> dict[tuple[str, str], P.ModeResult]:
    return {(q, t): P.evaluate_mode(fs, q, t, split, emb, probs, weight, strict_jaccard=strict_jaccard,
                                    verify_labels=verify_labels)
            for q, t in P.MODES}


def _label_kw(verify_labels: str) -> dict[str, str]:
    """Only pass ``verify_labels`` when it differs from the default (keeps run_modes call shape unchanged)."""
    return {} if verify_labels == "catalog" else {"verify_labels": verify_labels}


def grid_edge_warning(weight: float, grid: tuple[float, ...] | list[float]) -> str | None:
    """Warning text if the selected weight is the largest grid value (optimum may lie beyond the grid)."""
    if len(grid) > 1 and weight >= max(grid) and weight > min(grid):
        return (f"WARNING: selected verification weight {weight} is the largest value of the VAL grid; "
                "the optimum may lie beyond it. Extend WEIGHT_GRID and re-run.")
    return None


WEIGHT_OBJECTIVES = ("balanced", "loose_map")
OBJECTIVE_FORMULAS = {
    "balanced": "0.5 * mean_over_4_modes(val strict_map@10) + 0.5 * mean_over_cross_modes(val pair_recall@10)",
    "loose_map": "mean_over_4_modes(val map@10) (any shared label)",
}


def balanced_objective(strict_map: float, pair_recall: float) -> float:
    """0.5 * strict mAP@10 (mean of 4 modes) + 0.5 * exact-pair recall@10 (mean of the cross-modal modes)."""
    return 0.5 * float(strict_map) + 0.5 * float(pair_recall)


def _pair_mean(results: list[P.ModeResult], key: str) -> float:
    vals = [M.nanmean(r.pair[key]) for r in results if r.pair]
    vals = [v for v in vals if not np.isnan(v)]
    return float(np.mean(vals)) if vals else float("nan")


def select_weight(table: list[dict[str, float]], objective: str = "balanced") -> float:
    """Selected weight from a tuning table: max of the row's ``objective`` (``val_map@10`` for loose_map),
    ties -> smaller weight; 0.0 if none valid."""
    if objective not in WEIGHT_OBJECTIVES:
        raise ValueError(f"unknown weight objective {objective!r}; choose from {WEIGHT_OBJECTIVES}")
    col = "objective" if objective == "balanced" else "val_map@10"
    valid = [r for r in table if not np.isnan(r[col])]
    if not valid:
        return 0.0
    return max(valid, key=lambda r: (round(r[col], 12), -r["weight"]))["weight"]


def tune_weight(
    fs: FeatureSet, emb: dict[str, np.ndarray], probs: dict[str, np.ndarray], grid: tuple[float, ...] = WEIGHT_GRID,
    objective: str = "balanced", strict_jaccard: float = P.STRICT_JACCARD, verify_labels: str = "catalog",
) -> tuple[float, list[dict[str, float]]]:
    """Pick the verification weight on VAL only (TEST is never touched); ties -> smaller weight.

    objective "balanced": 0.5 * strict mAP@10 (mean of 4 modes) + 0.5 * pair recall@10 (mean of 2 cross modes);
    objective "loose_map": mean over modes of val mAP@10 (any shared label; previous behaviour).
    Every table row carries all columns: val_strict_map@10, val_pair_recall@10, val_map@10, objective."""
    if objective not in WEIGHT_OBJECTIVES:
        raise ValueError(f"unknown weight objective {objective!r}; choose from {WEIGHT_OBJECTIVES}")
    table = []
    for w in grid:
        res = list(run_modes(fs, "val", emb, probs, w, strict_jaccard, **_label_kw(verify_labels)).values())
        smap = P.semantic_mean_for_tuning(res, "strict_map@10")
        prec = _pair_mean(res, "pair_recall@10")
        lmap = P.semantic_mean_for_tuning(res, "map@10")
        obj = balanced_objective(smap, prec) if objective == "balanced" else lmap
        table.append({"weight": float(w), "val_strict_map@10": smap, "val_pair_recall@10": prec,
                      "val_map@10": lmap, "objective": obj})
    return select_weight(table, objective), table


def pooled_confidence_rows(results: dict[tuple[str, str], P.ModeResult]) -> dict[str, np.ndarray]:
    rows = [P.collect_confidence_rows(r) for r in results.values() if r.sem_ranking is not None]
    keys = ("similarity", "semantic", "rank", "margin", "y")
    return {k: np.concatenate([r[k] for r in rows]) if rows else np.zeros(0) for k in keys}


def confidence_eval(bundle: ConfidenceBundle, rows: dict[str, np.ndarray], with_semantic: bool) -> dict[str, Any] | None:
    model = bundle.with_semantic if with_semantic else bundle.no_semantic
    if model is None or rows["y"].size == 0:
        return None
    X = feature_matrix(rows["similarity"], rows["semantic"], rows["rank"], rows["margin"], with_semantic)
    p = model.predict_proba(X)
    ece, bins = M.expected_calibration_error(p, rows["y"], 15)
    return {"ece": ece, "n": int(rows["y"].size), "model": "with_semantic" if with_semantic else "no_semantic",
            "base_rate": float(rows["y"].mean()), "bins": bins}


def build_report(
    *,
    fs: FeatureSet,
    run_id: str,
    frozen_emb: dict[str, np.ndarray],
    heads: tuple[dict[str, np.ndarray], dict[str, np.ndarray]] | None,
    n_boot: int = 1000,
    seed: int = 0,
    test_split: str = "test",
    val_split: str = "val",
    latency: dict[str, Any] | None = None,
    fixed_weight: float | None = None,
    strict_jaccard: float = P.STRICT_JACCARD,
    weight_objective: str = "balanced",
    verify_labels: str = "catalog",
) -> tuple[dict[str, Any], ConfidenceBundle, dict[str, Any] | None]:
    """Compute ablations A/B/C on the test split, tune/fit on val, and return (report, confidence, verifier).

    ``verify_labels="predicted"`` additionally computes config C' (verification with the label head's
    predictions for the candidates instead of their catalogue labels; its own weight is tuned on VAL with the
    same objective/grid as C). A, B, C, the headline (C), the confidence model and ``verifier`` are unchanged;
    C' is appended to ``ablation`` and its tuning is in ``report["verifier_predicted"]``."""
    if verify_labels not in P.VERIFY_LABEL_SOURCES:
        raise ValueError(f"unknown verify_labels {verify_labels!r}; choose from {P.VERIFY_LABEL_SOURCES}")
    notes: list[str] = [
        "All numbers are computed on the held-out test split with the code in app/evaluation; nothing is estimated.",
        "Semantic relevance (any shared label) = shares >= 1 BigEarthNet-19 label (labels are the catalog's; the 43->19 mapping is unverified).",
        f"Strict semantic relevance = Jaccard(query labels, candidate labels) >= {strict_jaccard}; metrics prefixed strict_. "
        "base_rate / strict_base_rate = chance level (mean fraction of the gallery that is relevant per query).",
    ]
    res_a = run_modes(fs, test_split, frozen_emb, strict_jaccard=strict_jaccard)
    ablation = [{"id": "A", "label": CONFIG_LABELS["A"], "results": res_a}]
    verifier: dict[str, Any] | None = None
    verifier_pred: dict[str, Any] | None = None
    if heads is None and verify_labels == "predicted":
        notes.append(f"verify_labels=predicted requested but this is a frozen-only report (no label head): "
                     f"config {PRED_CONFIG_ID} not computed.")
    if heads is not None:
        emb_h, probs_h = heads
        res_b = run_modes(fs, test_split, emb_h, strict_jaccard=strict_jaccard)
        ablation.append({"id": "B", "label": CONFIG_LABELS["B"], "results": res_b})
        if fixed_weight is None:
            w, grid = tune_weight(fs, emb_h, probs_h, objective=weight_objective, strict_jaccard=strict_jaccard)
            warn = grid_edge_warning(w, [g["weight"] for g in grid])
            if warn:
                notes.append(warn)
        else:
            w, grid = fixed_weight, []
        res_c = run_modes(fs, test_split, emb_h, probs_h, w, strict_jaccard)
        ablation.append({"id": "C", "label": CONFIG_LABELS["C"], "results": res_c})
        verifier = {"weight": w, "tuned_on": "val", "grid": grid, "rerank_depth": DEFAULT_RERANK_DEPTH,
                    "objective": OBJECTIVE_FORMULAS[weight_objective], "objective_name": weight_objective}
        if verify_labels == "predicted":
            if fixed_weight is None:
                w_p, grid_p = tune_weight(fs, emb_h, probs_h, objective=weight_objective, strict_jaccard=strict_jaccard,
                                          verify_labels="predicted")
                warn = grid_edge_warning(w_p, [g["weight"] for g in grid_p])
                if warn:
                    notes.append(f"[config {PRED_CONFIG_ID}] {warn}")
            else:
                w_p, grid_p = fixed_weight, []
            res_cp = run_modes(fs, test_split, emb_h, probs_h, w_p, strict_jaccard, verify_labels="predicted")
            ablation.append({"id": PRED_CONFIG_ID, "label": CONFIG_LABELS[PRED_CONFIG_ID], "results": res_cp})
            verifier_pred = {
                "config": PRED_CONFIG_ID, "weight": w_p, "tuned_on": "val", "grid": grid_p,
                "rerank_depth": DEFAULT_RERANK_DEPTH, "objective": OBJECTIVE_FORMULAS[weight_objective],
                "objective_name": weight_objective, "candidate_labels": "predicted",
                "pred_label_threshold": P.PRED_LABEL_THRESHOLD,
            }
            notes.append(
                f"Config C uses the candidates' catalogue labels in the verifier; these are also the relevance labels, so C's "
                f"semantic metrics are optimistic (circular). Config {PRED_CONFIG_ID} replaces them with the label head's "
                f"prediction for each candidate in its own modality (p >= {P.PRED_LABEL_THRESHOLD}, top-1 kept if none), so no "
                f"candidate ground truth enters the ranking. Its weight ({w_p}) is tuned on VAL with the same objective and grid.")
        val_plain = run_modes(fs, val_split, emb_h)
        val_sem = run_modes(fs, val_split, emb_h, probs_h, w)
        bundle = fit_bundle(pooled_confidence_rows(val_plain), pooled_confidence_rows(val_sem))
        head_cfg, head_results = "C", res_c
        conf = confidence_eval(bundle, pooled_confidence_rows(res_c), True)
        if conf is not None:
            conf["variants"] = {"no_semantic_on_B": {k: v for k, v in (confidence_eval(bundle, pooled_confidence_rows(res_b), False) or {}).items() if k != "bins"}}
    else:
        val_plain = run_modes(fs, val_split, frozen_emb)
        bundle = fit_bundle(pooled_confidence_rows(val_plain), None)
        head_cfg, head_results = "A", res_a
        conf = confidence_eval(bundle, pooled_confidence_rows(res_a), False)
        notes.append("Frozen-only report: no heads, so no semantic verification (config C) and no label predictions.")

    modes = []
    for (q, t), res in head_results.items():
        modes.append({
            "query": q, "target": t, "kind": P.mode_kind(q, t),
            "n_queries_pair": res.n_pair_queries, "n_queries_semantic": res.n_sem_queries,
            "gallery_size": res.gallery_size, "metrics": summarize(res, n_boot, seed),
        })
    abl_out = []
    for row in ablation:
        flat: dict[str, Any] = {}
        for (q, t), res in row["results"].items():
            for name, v in summarize(res, n_boot, seed).items():
                flat[f"{mode_key(q, t)}/{name}"] = v
        abl_out.append({"id": row["id"], "label": row["label"], "metrics": flat})

    n_test = int((fs.split == test_split).sum())
    protocol = {
        "split": f"grouped_v1:{test_split}", "n_split_patches": n_test,
        "n_with_s1": int(((fs.split == test_split) & fs.has_s1).sum()),
        "n_with_s2": int(((fs.split == test_split) & fs.has_s2).sum()),
        "n_unlabeled": int(((fs.split == test_split) & ~fs.has_labels).sum()),
        "k_values": list(P.K_VALUES), "ndcg_k": P.NDCG_K, "pair_ks": list(P.PAIR_KS),
        "same_location_km": 1.3, "n_boot": n_boot, "bootstrap_seed": seed, "rerank_depth": DEFAULT_RERANK_DEPTH,
        "relevance": "shares >= 1 BEN-19 label; NDCG gain = Jaccard of label sets",
        "strict_relevance": f"Jaccard(label sets) >= {strict_jaccard}", "strict_jaccard": strict_jaccard,
        "weight_objective": ({"name": weight_objective, "formula": OBJECTIVE_FORMULAS[weight_objective], "split": val_split,
                              "strict_jaccard": strict_jaccard}
                             if heads is not None and fixed_weight is None else None),
        "verify_labels": ("catalog+predicted" if verifier_pred is not None else "catalog") if heads is not None else None,
        "rank_ties": "rank = 1 + number of strictly higher scores",
        "confidence_fit": f"logistic regression on {val_split}, top-{P.CONFIDENCE_TOP_K} candidates pooled over the 4 modes; ECE on {test_split}, 15 bins",
    }
    report = {
        "schema_version": SCHEMA_VERSION, "available": True, "run_id": run_id, "encoder": fs.encoder,
        "hardware": hardware_string(), "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "split": f"grouped_v1:{test_split}", "headline_config": head_cfg, "modes": modes, "ablation": abl_out,
        "confidence": conf, "seeds": None, "latency": latency, "verifier": verifier, "protocol": protocol,
        "notes": notes,
    }
    if verifier_pred is not None:
        report["verifier_predicted"] = verifier_pred
    return report, bundle, verifier


def headline_values(report: dict[str, Any]) -> dict[str, float]:
    """{"<q>-><t>/<metric>": value} of the headline config (for seed aggregation)."""
    out = {}
    for m in report["modes"]:
        for name, v in m["metrics"].items():
            if v["value"] is not None:
                out[f"{mode_key(m['query'], m['target'])}/{name}"] = float(v["value"])
    return out


def aggregate_seeds(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """mean/std over the headline metrics of several reports (one per seed)."""
    keys = sorted({k for r in reports for k in headline_values(r)})
    vals = [headline_values(r) for r in reports]
    out: dict[str, Any] = {
        "run_ids": [r["run_id"] for r in reports],
        "headline_metrics": {k: M.mean_std([v.get(k) for v in vals if k in v]) for k in keys},
    }
    if any(row["id"] == PRED_CONFIG_ID for r in reports for row in r.get("ablation", [])):
        out["ablation_metrics"] = ablation_seed_metrics(reports)
    return out


def ablation_seed_metrics(reports: list[dict[str, Any]], keys: tuple[str, ...] = SUMMARY_KEYS + STRICT_KEYS) -> dict[str, Any]:
    """{config_id: {"<q>-><t>/<metric>": {mean, std, n}}} over seeds for the summary/strict metrics of every
    ablation config (added only when config C' is present, so C vs C' can be compared across seeds)."""
    ids: list[str] = []
    for r in reports:
        for row in r.get("ablation", []):
            if row["id"] not in ids:
                ids.append(row["id"])
    out: dict[str, Any] = {}
    for cid in ids:
        per: dict[str, list[float]] = {}
        for r in reports:
            row = next((x for x in r.get("ablation", []) if x["id"] == cid), None)
            if row is None:
                continue
            for q, t in P.MODES:
                for k in keys:
                    v = row["metrics"].get(f"{mode_key(q, t)}/{k}")
                    if v and v.get("value") is not None:
                        per.setdefault(f"{mode_key(q, t)}/{k}", []).append(float(v["value"]))
        out[cid] = {k: M.mean_std(v) for k, v in per.items()}
    return out


def _fmt(v: dict[str, float | None] | None) -> str:
    if not v or v.get("value") is None:
        return "n/a"
    s = f"{v['value']:.3f}"
    if v.get("ci_low") is not None:
        s += f" [{v['ci_low']:.3f}, {v['ci_high']:.3f}]"
    return s


def render_markdown(report: dict[str, Any]) -> str:
    L: list[str] = []
    L.append(f"# Evaluation report: {report['run_id']}")
    L.append("")
    L.append(f"- Encoder: `{report['encoder']}`  |  split: `{report['split']}`  |  headline config: **{report['headline_config']}**")
    L.append(f"- Hardware: {report['hardware']}")
    L.append(f"- Created: {report['created']}")
    p = report["protocol"]
    L.append(f"- Test patches: {p['n_split_patches']} (S1 {p['n_with_s1']}, S2 {p['n_with_s2']}, unlabeled {p['n_unlabeled']}); "
             f"bootstrap {p['n_boot']} resamples (95% CI); same-location exclusion {p['same_location_km']} km")
    L.append("")
    names = [n for n in ("pair_recall@1", "pair_recall@5", "pair_recall@10", "pair_mrr", "precision@5", "precision@10",
                         "precision@20", "recall@10", "f1@10", "map@10", "ndcg@10")]
    L.append("## Per-mode metrics (headline config)")
    L.append("")
    L.append("| mode | queries (pair/sem) | gallery | " + " | ".join(names) + " |")
    L.append("|---|---|---|" + "---|" * len(names))
    for m in report["modes"]:
        cells = [_fmt(m["metrics"].get(n)) for n in names]
        L.append(f"| {m['query']}->{m['target']} ({m['kind']}) | {m['n_queries_pair']}/{m['n_queries_semantic']} | {m['gallery_size']} | "
                 + " | ".join(cells) + " |")
    L.append("")
    L.append("## Strict relevance (headline config)")
    L.append("")
    L.append(RELEVANCE_SENTENCE.format(thr=p.get("strict_jaccard", P.STRICT_JACCARD)))
    L.append("")
    L.append("| mode | " + " | ".join(STRICT_KEYS) + " |")
    L.append("|---|" + "---|" * len(STRICT_KEYS))
    for m in report["modes"]:
        L.append(f"| {m['query']}->{m['target']} | " + " | ".join(_fmt(m["metrics"].get(k)) for k in STRICT_KEYS) + " |")
    L.append("")
    L.append("## Ablation")
    L.append("")
    L.append(RELEVANCE_SENTENCE.format(thr=p.get("strict_jaccard", P.STRICT_JACCARD)))
    L.append("")
    for row in report["ablation"]:
        L.append(f"### {row['id']}: {row['label']}")
        L.append("")
        L.append("| mode | " + " | ".join(SUMMARY_KEYS) + " |")
        L.append("|---|" + "---|" * len(SUMMARY_KEYS))
        for q, t in P.MODES:
            cells = [_fmt(row["metrics"].get(f"{mode_key(q, t)}/{k}")) for k in SUMMARY_KEYS]
            L.append(f"| {q}->{t} | " + " | ".join(cells) + " |")
        L.append("")
        L.append("Strict relevance:")
        L.append("")
        L.append("| mode | " + " | ".join(STRICT_KEYS) + " |")
        L.append("|---|" + "---|" * len(STRICT_KEYS))
        for q, t in P.MODES:
            cells = [_fmt(row["metrics"].get(f"{mode_key(q, t)}/{k}")) for k in STRICT_KEYS]
            L.append(f"| {q}->{t} | " + " | ".join(cells) + " |")
        L.append("")
    c = report.get("confidence")
    L.append("## Confidence calibration")
    L.append("")
    if c:
        L.append(f"Model `{c['model']}`, n={c['n']}, base rate {c['base_rate']:.3f}, **ECE = {c['ece']:.4f}** (15 bins).")
        L.append("")
        L.append("| bin | n | mean confidence | empirical accuracy |")
        L.append("|---|---|---|---|")
        for b in c["bins"]:
            if b["n"]:
                L.append(f"| {b['lo']:.2f}-{b['hi']:.2f} | {b['n']} | {b['mean_confidence']:.3f} | {b['empirical_accuracy']:.3f} |")
    else:
        L.append("Not available.")
    L.append("")
    def f4(x: Any) -> str:
        return "n/a" if x is None or x != x else f"{x:.4f}"

    def grid_table(v: dict[str, Any], title: str) -> None:
        L.append(title)
        L.append("")
        L.append(f"Selected weight: **{v['weight']}**")
        L.append("")
        L.append(f"Objective (`{v.get('objective_name', 'loose_map')}`): {v.get('objective', '')}")
        L.append("")
        L.append("| weight | val strict mAP@10 (4 modes) | val pair recall@10 (2 cross modes) | val loose mAP@10 | objective | |")
        L.append("|---|---|---|---|---|---|")
        for g in v["grid"]:
            mark = "**selected**" if g["weight"] == v["weight"] else ""
            L.append(f"| {g['weight']} | {f4(g.get('val_strict_map@10'))} | {f4(g.get('val_pair_recall@10'))} | "
                     f"{f4(g.get('val_map@10'))} | {f4(g.get('objective'))} | {mark} |")
        L.append("")

    v = report.get("verifier")
    if v:
        grid_table(v, "## Semantic verification weight (tuned on VAL)")
    vp = report.get("verifier_predicted")
    if vp:
        grid_table(vp, f"## Semantic verification weight, config {vp.get('config', PRED_CONFIG_ID)} "
                       "(predicted candidate labels, tuned on VAL)")
    s = report.get("seeds")
    if s:
        L.append(f"## Seeds ({len(s['run_ids'])}): " + ", ".join(s["run_ids"]))
        L.append("")
        L.append("| metric | mean | std | n |")
        L.append("|---|---|---|---|")
        for k, d in s["headline_metrics"].items():
            if d["mean"] is not None:
                L.append(f"| {k} | {d['mean']:.4f} | {d['std']:.4f} | {d['n']} |")
        L.append("")
        am = s.get("ablation_metrics")
        if am:
            L.append("### Ablation configs over seeds (mean +- std)")
            L.append("")
            cids = list(am)
            L.append("| metric | " + " | ".join(cids) + " |")
            L.append("|---|" + "---|" * len(cids))
            for q, t in P.MODES:
                for k in ("pair_recall@10", "map@10", "strict_map@10"):
                    key = f"{mode_key(q, t)}/{k}"
                    if not any(key in am[c] for c in cids):
                        continue
                    cells = []
                    for c in cids:
                        d = am[c].get(key)
                        cells.append("n/a" if not d or d["mean"] is None else f"{d['mean']:.4f} +- {d['std']:.4f} (n={d['n']})")
                    L.append(f"| {key} | " + " | ".join(cells) + " |")
            L.append("")
    lat = report.get("latency")
    if lat:
        L.append("## Latency (CPU)")
        L.append("")
        for k, d in lat.items():
            L.append(f"- {k}: {d}")
        L.append("")
    L.append("## Notes")
    L.append("")
    for n in report["notes"]:
        L.append(f"- {n}")
    return "\n".join(L) + "\n"
