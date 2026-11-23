"""Faithfulness evaluation of the visual explanations (SPEC 7.8): deletion / insertion AUC per method.

* Pairs: N cross-modal TEST queries (default 60 = 30 s1->s2 + 30 s2->s1, disjoint patches, seeded). Each query gives
  its TRUE counterpart pair and, when different, the top-1 pair retrieved from the live gallery.
* Methods: gradxinput, integrated_gradients (16 steps), occlusion (20 px / stride 20) and ``random`` (noise map,
  baseline only). Deletion / insertion curves in 20 steps of 5 % of the pixels, one side perturbed at a time
  (the other side's embedding is fixed); candidate side is the headline, query side is reported too.
* Statistics: mean over pairs with 95 % cluster-bootstrap CI (resampling QUERIES), paired comparison with ``random``.
* Resumable: every finished pair is stored as ``pairs/pair_XXXX.json``; re-running continues. The run directory is
  ``artifacts/eval/explanations_<id>/`` (report.json/md only when every pair is done).
* CPU cost is real: on the 2-core laptop one pair with all four methods on both sides takes minutes (see the
  report's runtime section). ``--time-budget-min`` stops cleanly and a later run resumes.

    python scripts/eval_explanations.py --n-pairs 2
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

import _common
from app.data.catalog import FLAG_MISSING_B03, Catalog
from app.evaluation.report import hardware_string
from app.explainability import faithfulness as faith
from app.explainability import render, saliency
from app.explainability.model import ExplainerPaths, LiveModel, PatchStore
from app.explainability.pipeline import evaluate_pair, select_pairs
from app.explainability.service import cache_preview
from app.explainability.stats import aggregate
from app.retrieval.index import VectorIndex
from app.training.data import eval_dir, index_root

SHOWN_METHODS = ("gradxinput", "integrated_gradients", "occlusion")


def _fmt(v: dict | None) -> str:
    if not v or v.get("value") is None:
        return "n/a"
    if v.get("ci_low") is None:
        return f"{v['value']:.3f}"
    return f"{v['value']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]"


def _fmt_p(d: dict | None) -> str:
    if not d or d.get("value") is None:
        return "n/a"
    p = d.get("p_value")
    return f"{d['value']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}], p={p:.3g}" if p is not None and d.get("ci_low") is not None else f"{d['value']:+.3f}"


def write_markdown(rep: dict, path: Path) -> None:
    L = [f"# Explanation faithfulness: {rep['run_id']}", ""]
    L += [f"- Created: {rep['created']}", f"- Hardware: {rep['hardware']}",
          f"- Live model: {rep['encoder']} (index {rep['index_version']}, heads run {rep['heads_run']})",
          f"- Pairs: {rep['n_pairs']} from {rep['n_queries']} test queries "
          f"({rep['n_pairs_by_kind']}), directions {rep['n_queries_by_direction']}",
          f"- Runtime: {rep['runtime']['total_s']:.0f} s total across {rep['runtime']['sessions']} session(s), "
          f"{rep['runtime']['per_pair_s_mean']:.0f} s per pair (all methods, all sides)", ""]
    p = rep["protocol"]
    L += ["## Protocol", "", f"- {p['deletion_insertion']}", f"- Baseline: {p['baseline']}",
          f"- Saliency: {p['methods']}", f"- Statistics: {p['statistics']}", ""]
    for side, title in (("candidate", "Candidate side (headline)"), ("query", "Query side")):
        L += [f"## {title}", "", "Deletion AUC: lower = more faithful. Insertion AUC: higher = more faithful. "
              "Mean over pairs [95 % cluster-bootstrap CI]. Paired columns: method minus random.", "",
              "| method | deletion AUC | insertion AUC | del. vs random | ins. vs random | saliency s | faithfulness s |",
              "|---|---|---|---|---|---|---|"]
        for m in rep["methods"]:
            blk = m if side == "candidate" else m.get("query_side")
            if not blk:
                continue
            pv = blk.get("paired_vs_random") or {}
            L.append(f"| {m['method']} | {_fmt(blk['deletion_auc'])} | {_fmt(blk['insertion_auc'])} | "
                     f"{_fmt_p(pv.get('deletion_auc')) if pv else '-'} | {_fmt_p(pv.get('insertion_auc')) if pv else '-'} | "
                     f"{(blk.get('saliency_s_mean') or 0):.1f} | {(blk.get('faithfulness_s_mean') or 0):.1f} |")
        L.append("")
    L += ["## Candidate side by pair kind (means, no CI)", "", "| method | kind | deletion AUC | insertion AUC |", "|---|---|---|---|"]
    for m in rep["methods"]:
        for kind, v in (m.get("by_kind") or {}).items():
            L.append(f"| {m['method']} | {kind} | {_fmt(v['deletion_auc'])} | {_fmt(v['insertion_auc'])} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in rep["notes"]]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


def save_example(path: Path, pair: dict, maps: dict, raws: dict) -> None:
    """Grid: one row per shown method, columns = query overlay | candidate overlay."""
    size = render.OUT_SIZE
    rows = [m for m in SHOWN_METHODS if m in maps.get("candidate", {})]
    if not rows:
        return
    canvas = Image.new("RGB", (2 * size, len(rows) * size + 18), (0, 0, 0))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 3), f"query {pair['query'][-24:]} ({pair['q_mod']})   |   candidate {pair['candidate'][-24:]} "
                      f"({pair['c_mod']})   [{pair['kind']}]", fill=(255, 255, 255))
    for r, m in enumerate(rows):
        for c, (side, mod, key) in enumerate((("query", pair["q_mod"], "q"), ("candidate", pair["c_mod"], "c"))):
            if side not in maps or m not in maps[side]:
                continue
            tile = render.overlay_image(maps[side][m], cache_preview(raws[key], mod, size))
            ImageDraw.Draw(tile).text((4, 3), f"{m} / {side}", fill=(255, 255, 255))
            canvas.paste(tile, (c * size, 18 + r * size))
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-pairs", type=int, default=60, help="number of test QUERIES (half per direction)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None, help="folder name under artifacts/eval (default explanations_<index>)")
    ap.add_argument("--methods", default=",".join(saliency.ALL_METHODS))
    ap.add_argument("--sides", default="candidate,query", help="comma list of candidate,query")
    ap.add_argument("--ig-steps", type=int, default=saliency.IG_STEPS)
    ap.add_argument("--faith-steps", type=int, default=faith.STEPS)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--examples", type=int, default=3, help="example PNG grids for the first N true pairs")
    ap.add_argument("--time-budget-min", type=float, default=None, help="stop after this many minutes (resume later)")
    ap.add_argument("--force", action="store_true", help="discard an existing run directory with a different config")
    ap.add_argument("--partial-report", action="store_true",
                    help="when the run is not finished, still write report_partial.json/md from the pairs done so far")
    args = ap.parse_args()

    settings, log = _common.init("eval_explanations")
    torch.set_num_threads(max(1, args.threads))
    methods = [m.strip() for m in args.methods.split(",") if m.strip()]
    sides = [s.strip() for s in args.sides.split(",") if s.strip()]
    paths = ExplainerPaths.resolve(settings)
    reason = paths.unavailable_reason()
    if reason:
        sys.exit(f"eval_explanations: explainer unavailable: {reason}")

    idir = index_root(settings) / paths.index_version
    ids = json.loads((idir / "ids.json").read_text(encoding="utf-8"))
    vecs = {m: VectorIndex.load(idir / m).vectors() for m in ("s1", "s2")}
    catalog = Catalog.load(settings)
    test_ids = [r["patch_id"] for r in catalog.iter_rows()
                if r.get("split") == "test" and FLAG_MISSING_B03 not in (r.get("quality_flags") or [])]
    pairs = select_pairs(test_ids, vecs["s1"], vecs["s2"], ids["s1"], ids["s2"], args.n_pairs, seed=args.seed)

    run_id = args.run_id or f"explanations_{paths.index_version}"
    if not run_id.startswith("explanations_"):
        run_id = "explanations_" + run_id
    out = eval_dir(settings) / run_id
    config = {"n_queries": args.n_pairs, "seed": args.seed, "methods": methods, "sides": sides,
              "ig_steps": args.ig_steps, "faith_steps": args.faith_steps, "index_version": paths.index_version,
              "heads_run": paths.run_id, "pairs": [{k: p[k] for k in ("query", "q_mod", "candidate", "c_mod", "kind")} for p in pairs]}
    (out / "pairs").mkdir(parents=True, exist_ok=True)
    cfg_path = out / "config.json"
    if cfg_path.is_file() and json.loads(cfg_path.read_text(encoding="utf-8")) != config:
        if not args.force:
            sys.exit(f"{out} holds a run with a different configuration; use another --run-id or --force")
        for f in (out / "pairs").glob("pair_*.json"):
            f.unlink()
    _common.write_json(cfg_path, config)
    log.info("pairs: %d from %d queries", len(pairs), args.n_pairs)

    store = PatchStore(settings.cache_dir)
    model = LiveModel.load(paths, threads=args.threads)
    t_start = time.perf_counter()
    sess_pairs = 0
    # Process the two directions alternately (by rank within direction) so that a budget-limited, partial run
    # is balanced; pair indices (and file names) are unchanged.
    rank: dict[str, int] = {}
    for p in pairs:
        rank[p["q_mod"]] = rank.get(p["q_mod"], -1) if p["kind"] != "true" else rank.get(p["q_mod"], -1) + 1
        p["_rank"] = rank[p["q_mod"]]
    todo = sorted(pairs, key=lambda p: (p["_rank"], p["q_mod"], p["index"]))
    for p in todo:
        pf = out / "pairs" / f"pair_{p['index']:04d}.json"
        ex = out / "examples" / f"example_{p['index']:04d}.png"
        need_example = p["kind"] == "true" and p["index"] < 2 * args.examples and not ex.is_file()
        if pf.is_file() and not need_example:
            continue
        if args.time_budget_min is not None and (time.perf_counter() - t_start) > args.time_budget_min * 60:
            log.info("time budget reached; resume later")
            break
        t0 = time.perf_counter()
        raws = {"q": store.raw(p["query"], p["q_mod"]), "c": store.raw(p["candidate"], p["c_mod"])}
        res = evaluate_pair(model, p["q_mod"], raws["q"], p["c_mod"], raws["c"], methods=methods, sides=sides,
                            ig_steps=args.ig_steps, faith_steps=args.faith_steps, seed=args.seed * 100003 + p["index"],
                            keep_maps=need_example)
        if need_example:
            save_example(ex, p, res.get("maps", {}), raws)
        res.pop("maps", None)
        res["seconds"] = time.perf_counter() - t0
        _common.write_json(pf, {**{k: p[k] for k in ("index", "query", "q_mod", "candidate", "c_mod", "kind")}, **res})
        sess_pairs += 1
        log.info("pair %d/%d (%s %s->%s, score %.3f) %.0fs", p["index"] + 1, len(pairs), p["kind"], p["q_mod"], p["c_mod"],
                 res["score"], res["seconds"])
    sess_s = time.perf_counter() - t_start

    done = [json.loads(f.read_text(encoding="utf-8")) for f in sorted((out / "pairs").glob("pair_*.json"))]
    done = [d for d in done if d["index"] < len(pairs)]
    prog = out / "progress.json"
    prev = json.loads(prog.read_text(encoding="utf-8")) if prog.is_file() else {"total_s": 0.0, "sessions": 0}
    _common.write_json(prog, {"total_s": prev["total_s"] + sess_s, "sessions": prev["sessions"] + 1,
                              "pairs_done": len(done), "pairs_total": len(pairs)})
    prev = json.loads(prog.read_text(encoding="utf-8"))
    complete = len(done) >= len(pairs)
    if not complete:
        print(f"progress: {len(done)}/{len(pairs)} pairs done in {out}; re-run to resume (no report.json yet)")
        if not args.partial_report or len(done) < 2:
            return

    rows = aggregate(done, methods, n_boot=args.n_boot, seed=args.seed)
    n_by_kind = {k: sum(1 for d in done if d["kind"] == k) for k in ("true", "top1")}
    dirs = {}
    for d in done:
        dirs.setdefault(f"{d['q_mod']}->{d['c_mod']}", set()).add(d["query"])
    sec = [d["seconds"] for d in done]
    notes = [
        "Faithfulness is measured on the live model itself (frozen + fine-tuned CROMA-base, concatenated, heads): "
        "the pair score is the cosine of the two head outputs, verified equal to the index cosine (see tests).",
        "x is the BEN-GE-train standardised image; the baseline is its per-band mean image (zeros in that space).",
        "Deletion/insertion replace all bands of a pixel at once; the other side of the pair is fixed. AUC is "
        "normalised by the unperturbed score, so values are only comparable between methods on the same pairs.",
        "Pairs of the same query share a cluster in the bootstrap. A query's true counterpart and its top-1 retrieved "
        "candidate are different kinds of pair (by_kind); the headline pools them.",
        "`random` is the noise baseline: a method is only faithful if it beats it in the paired comparison.",
    ]
    report = {
        "run_id": run_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_string() + f", torch threads {args.threads}", "encoder": "croma_concat_frozen_ft",
        "index_version": paths.index_version, "heads_run": paths.run_id, "complete": complete,
        "n_pairs": len(done), "n_queries": len({(d["query"], d["q_mod"]) for d in done}),
        "n_pairs_by_kind": n_by_kind, "n_queries_by_direction": {k: len(v) for k, v in dirs.items()},
        "runtime": {"total_s": prev["total_s"], "sessions": prev["sessions"], "per_pair_s_mean": float(np.mean(sec)),
                    "per_pair_s_median": float(np.median(sec))},
        "protocol": {
            "deletion_insertion": f"{args.faith_steps} steps of {100 / args.faith_steps:g} % of the 14,400 pixels, "
                                  "pixels ordered by saliency (largest first), one side perturbed at a time",
            "baseline": "per-band train-mean image",
            "methods": "; ".join({"gradxinput": "gradxinput",
                                   "integrated_gradients": f"integrated_gradients ({args.ig_steps} midpoint steps)",
                                   "occlusion": "occlusion (20 px, stride 20)",
                                   "occlusion10": "occlusion10 (10 px, stride 10; evaluation-only finer variant)",
                                   "random": "random"}.get(m, m) for m in methods),
            "statistics": f"mean over pairs, {args.n_boot}-resample percentile bootstrap over queries (95 % CI), seed {args.seed}",
            "sides": sides, "seed": args.seed,
        },
        "methods": rows, "notes": notes,
    }
    stem = "report" if complete else "report_partial"
    if not complete:
        report["notes"].insert(0, f"PARTIAL: {len(done)} of {len(pairs)} planned pairs finished; not the final report.")
    _common.write_json(out / f"{stem}.json", report)
    write_markdown(report, out / f"{stem}.md")
    print(f"wrote {out / (stem + '.json')}")


if __name__ == "__main__":
    main()
