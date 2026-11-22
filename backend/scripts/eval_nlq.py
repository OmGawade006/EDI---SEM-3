"""Evaluate the natural-language query parsers (SPEC 7.9).

Usage (from backend/):
    python scripts/eval_nlq.py [--cases tests/data/nlq_cases.json] [--out artifacts/reports/nlq_eval]

1. Parse accuracy on the 30 hand-written cases: per-field exact match and all-core-fields exact match, for the
   offline keyword parser and (only if ANTHROPIC_API_KEY is configured and the LLM is enabled) the LLM parser.
   Without a key the LLM part is reported as "not run" (no API call is ever made).
2. Label-search precision@10 (keyword plans): for cases whose plan has include classes (and no patch id), run the
   real search on the live index restricted to the grouped TEST split, then measure the share of the returned
   patches whose CATALOG labels contain ALL include classes and NONE of the exclude classes. Reported next to the
   base rate (same candidate pool, same criterion), which is what random ranking would give.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import _common  # noqa: F401
import numpy as np

from app.nlq.execute import execute_plan
from app.nlq.keyword import parse_keywords
from app.nlq.llm import LLMFailure, parse_llm
from app.nlq.schema import QueryPlan

CORE = ("target_modality", "include_classes", "exclude_classes", "season", "region")
OPTIONAL = ("top_k", "similar_to_patch_id", "unmatched_terms")
BACKEND_DIR = Path(__file__).resolve().parents[1]


def _view(plan: QueryPlan) -> dict[str, Any]:
    return {
        "target_modality": plan.target_modality,
        "include_classes": set(plan.include_classes),
        "exclude_classes": set(plan.exclude_classes),
        "season": set(plan.season),
        "region": plan.region.name if plan.region else None,
        "top_k": plan.top_k,
        "similar_to_patch_id": plan.similar_to_patch_id,
        "unmatched_terms": [t.lower() for t in plan.unmatched_terms],
    }


def _expected(e: dict[str, Any]) -> dict[str, Any]:
    out = dict(e)
    for k in ("include_classes", "exclude_classes", "season"):
        out[k] = set(e.get(k, []))
    if "unmatched_terms" in e:
        out["unmatched_terms"] = [t.lower() for t in e["unmatched_terms"]]
    return out


def score_parser(cases: list[dict[str, Any]], parse) -> dict[str, Any]:
    field_hits = {k: 0 for k in CORE + OPTIONAL}
    field_n = {k: 0 for k in CORE + OPTIONAL}
    exact = 0
    failures: list[dict[str, Any]] = []
    errors = 0
    for c in cases:
        try:
            plan = parse(c["text"])
        except Exception as exc:  # noqa: BLE001 - counted, never hidden
            errors += 1
            failures.append({"id": c["id"], "text": c["text"], "error": str(exc)[:200]})
            for k in CORE:
                field_n[k] += 1
            for k in OPTIONAL:
                if k in c["expected"]:
                    field_n[k] += 1
            continue
        got, exp = _view(plan), _expected(c["expected"])
        bad = []
        for k in CORE + OPTIONAL:
            if k in OPTIONAL and k not in exp:
                continue
            field_n[k] += 1
            if got[k] == exp.get(k):
                field_hits[k] += 1
            else:
                bad.append(k)
        if not any(k in bad for k in CORE):
            exact += 1
        if bad:
            failures.append({"id": c["id"], "text": c["text"], "wrong_fields": bad,
                             "got": {k: sorted(got[k]) if isinstance(got[k], set) else got[k] for k in bad},
                             "expected": {k: sorted(exp.get(k)) if isinstance(exp.get(k), set) else exp.get(k) for k in bad}})
    n = len(cases)
    return {
        "n_cases": n, "parse_errors": errors,
        "all_core_fields_exact": {"correct": exact, "n": n, "accuracy": exact / n},
        "per_field": {k: {"correct": field_hits[k], "n": field_n[k], "accuracy": (field_hits[k] / field_n[k]) if field_n[k] else None}
                      for k in CORE + OPTIONAL},
        "failures": failures,
    }


def _matches(labels: list[str] | None, plan: QueryPlan, any_of: bool = False) -> bool:
    """Spec criterion: ALL include classes present, NONE of exclude. ``any_of`` (supplementary) needs just one include
    class, which is the fairer reading of a generic word like "forest" that expands to three classes."""
    s = set(labels or [])
    has = any(c in s for c in plan.include_classes) if any_of else all(c in s for c in plan.include_classes)
    return has and not any(c in s for c in plan.exclude_classes)


def search_precision(cases: list[dict[str, Any]], engine, split: str = "test") -> dict[str, Any]:
    per_case: list[dict[str, Any]] = []
    for c in cases:
        plan = parse_keywords(c["text"])
        if plan.similar_to_patch_id or not plan.include_classes:
            continue
        res = execute_plan(engine, plan, split=split)
        got = res["results"]
        mod = plan.target_modality or "s2"
        gm = engine.meta[mod]
        pool_rows = [r for r in gm["rows"] if r.get("split") == split]
        # base rate over the same filtered pool (season/region only; exclusions are part of the label criterion)
        keep = []
        for r in pool_rows:
            if plan.season and r.get("season") not in plan.season:
                continue
            if plan.region is not None and not (plan.region.lat_min <= r["lat"] <= plan.region.lat_max
                                                and plan.region.lon_min <= r["lon"] <= plan.region.lon_max):
                continue
            keep.append(r)
        base = float(np.mean([_matches(r.get("labels_19"), plan) for r in keep])) if keep else None
        p10 = float(np.mean([_matches(r["labels_19"], plan) for r in got])) if got else None
        p10_any = float(np.mean([_matches(r["labels_19"], plan, any_of=True) for r in got])) if got else None
        per_case.append({"id": c["id"], "text": c["text"], "target": mod, "n_filtered_pool": len(keep),
                         "n_candidates_after_exclusions": res["n_candidates"], "n_returned": len(got),
                         "precision@10": p10, "base_rate": base,
                         "precision@10_any_include": p10_any})
    scored = [p for p in per_case if p["precision@10"] is not None]
    based = [p for p in scored if p["base_rate"] is not None]
    return {
        "split": split, "k": 10, "n_cases": len(per_case), "n_with_results": len(scored),
        "mean_precision@10": float(np.mean([p["precision@10"] for p in scored])) if scored else None,
        "mean_base_rate": float(np.mean([p["base_rate"] for p in based])) if based else None,
        "mean_precision@10_any_include": float(np.mean([p["precision@10_any_include"] for p in scored])) if scored else None,
        "per_case": per_case,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cases", default=str(BACKEND_DIR / "tests" / "data" / "nlq_cases.json"))
    ap.add_argument("--out", default=None, help="output stem (writes .json and .md); default artifacts/reports/nlq_eval")
    args = ap.parse_args()
    settings, log = _common.init("eval_nlq")

    cases = json.loads(Path(args.cases).read_text(encoding="utf-8"))["cases"]
    report: dict[str, Any] = {"n_cases": len(cases), "keyword": score_parser(cases, parse_keywords)}

    if settings.llm_configured:
        report["llm"] = {"status": "run", "model": settings.llm_model,
                         **score_parser(cases, lambda t: parse_llm(t, settings))}
    else:
        report["llm"] = {"status": "not run",
                         "reason": "no ANTHROPIC_API_KEY configured" if settings.llm_enabled else "EDI_LLM_ENABLED=false"}

    from app.retrieval.engine import RetrievalEngine

    engine = RetrievalEngine.load(settings)
    if engine is None or engine.label_probs is None:
        report["search_precision"] = {"status": "not run", "reason": "no active index with a label head"}
    else:
        report["search_precision"] = {"status": "run", "index": engine.version, **search_precision(cases, engine)}

    stem = Path(args.out) if args.out else settings.reports_dir / "nlq_eval"
    stem.parent.mkdir(parents=True, exist_ok=True)
    stem.with_suffix(".json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    kw = report["keyword"]
    lines = ["# NLQ evaluation", "", f"{len(cases)} hand-written cases (tests/data/nlq_cases.json).", "",
             "## Keyword parser", "",
             f"- all five core fields exact: {kw['all_core_fields_exact']['correct']}/{kw['all_core_fields_exact']['n']}"
             f" = {kw['all_core_fields_exact']['accuracy']:.3f}"]
    for k, v in kw["per_field"].items():
        if v["n"]:
            lines.append(f"- {k}: {v['correct']}/{v['n']} = {v['accuracy']:.3f}")
    lines += ["", "## LLM parser", "", f"- {report['llm']['status']}" + (f" ({report['llm'].get('reason')})" if report['llm']['status'] != 'run' else "")]
    sp = report["search_precision"]
    lines += ["", "## Label-search precision@10 (grouped TEST split, keyword plans)", ""]
    if sp["status"] == "run":
        lines += [f"- index {sp['index']}, {sp['n_with_results']} cases with results of {sp['n_cases']} searchable",
                  f"- mean precision@10 (catalog labels contain ALL include and NONE of exclude): {sp['mean_precision@10']:.3f}",
                  f"- mean base rate on the same filtered pools: {sp['mean_base_rate']:.3f}",
                  f"- supplementary, any include class instead of all: {sp['mean_precision@10_any_include']:.3f}"]
    else:
        lines.append(f"- not run ({sp['reason']})")
    stem.with_suffix(".md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({k: (v if k != "keyword" else {kk: vv for kk, vv in v.items() if kk != "failures"})
                      for k, v in report.items() if k != "search_precision"}, indent=2))
    print(json.dumps({k: v for k, v in sp.items() if k != "per_case"}, indent=2))
    for f in kw["failures"]:
        print("KEYWORD MISS:", json.dumps(f))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

