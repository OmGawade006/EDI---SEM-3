"""Retrieval quality of the UPLOAD path (POST /api/v1/retrieval/search/upload, SPEC 7.10).

For N seeded TEST-split patches the S1 (VV, VH) and S2 (12 bands) arrays are re-exported from the preprocessing cache
as GeoTIFFs (``artifacts/upload_eval/<run_id>/tiffs/``; local artifacts only, never G:) and sent through the real
route function ``search_upload`` in-process (no HTTP), once as an S1 query (target S2) and once as an S2 query
(target S1). Per upload we record:

* ``cos``: cosine of the live-model embedding of the uploaded image with the INDEX vector of the same patch/modality;
* ``rank_cos``: rank of the true cross-modal counterpart (same patch, other modality) among all gallery items by raw
  cosine (no filters; the protocol of the published R@k) -> R@1 / R@10 / MRR;
* ``rank_pipeline``: rank of the counterpart in the route's own top-50 (default verification on, same-location
  exclusion switched OFF because it would remove the counterpart), None if not in the top 50;
* latency (route call wall time, encoder forward ms from the trace) and the duplicate-detection match.

Variants (robustness): ``clean_multi`` (one multi-band file; the reference), ``clean_perband`` (one file per band,
``*_VV.tif`` / ``*_B01.tif``), ``shift4`` (content shifted 4 px, edge replicated), ``gain1.1`` (S2 reflectance x 1.1),
``noise0.5db`` (S1 additive Gaussian noise, sigma 0.5 dB). The patch-id query (cached vector, ``engine.search``) is
the baseline for the same patches. ``clean_multi`` runs on all N patches, the other variants on the first
``--n-robust`` of them (cost control). Resumable: every record is appended to ``records.jsonl``.

    python scripts/evaluate_upload.py --n 5 --n-robust 5 --threads 2
"""

from __future__ import annotations

import argparse
import io
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import numpy as np

import _common

S1_BANDS = ("VV", "VH")
S2_BANDS = ("B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12")
VARIANTS = ("clean_multi", "clean_perband", "shift4", "gain1.1", "noise0.5db")
VARIANTS_BY_MOD = {
    "s1": ("clean_multi", "clean_perband", "shift4", "noise0.5db"),
    "s2": ("clean_multi", "clean_perband", "shift4", "gain1.1"),
}
CLIP_DB = {"VV": (-25.0, 0.0), "VH": (-32.5, 0.0)}
SHIFT_PX = 4
S2_GAIN = 1.1
SAR_NOISE_DB = 0.5
PIX_M = 10.0


# ---------------------------------------------------------------- pure helpers (unit-tested)
def shift_image(a: np.ndarray, px: int = SHIFT_PX) -> np.ndarray:
    """Shift (C,H,W) content ``px`` pixels to the right (x axis); the vacated columns repeat the edge."""
    out = np.empty_like(a)
    out[..., px:] = a[..., :-px]
    out[..., :px] = a[..., :1]
    return out


def apply_variant(raw: np.ndarray, modality: str, variant: str, seed: int = 0) -> np.ndarray:
    """Cache-unit array -> perturbed array of the same dtype. ``clean_*`` return the input unchanged."""
    if variant in ("clean_multi", "clean_perband"):
        return raw
    if variant == "shift4":
        return shift_image(raw)
    if variant == "gain1.1":
        if modality != "s2":
            raise ValueError("gain1.1 applies to S2 only")
        return np.clip(np.rint(raw.astype(np.float32) * S2_GAIN), 0, 65535).astype(raw.dtype)
    if variant == "noise0.5db":
        if modality != "s1":
            raise ValueError("noise0.5db applies to S1 only")
        rng = np.random.default_rng(seed)
        return (raw.astype(np.float32) + rng.normal(0.0, SAR_NOISE_DB, raw.shape).astype(np.float32)).astype(np.float32)
    raise ValueError(f"unknown variant {variant!r}")


def utm_epsg(lat: float, lon: float) -> int:
    return (32600 if lat >= 0 else 32700) + int((lon + 180.0) // 6.0) % 60 + 1


def geo_tags(lat: float | None, lon: float | None, size_px: int = 120, pix: float = PIX_M):
    """GeoTIFF extratags (ModelPixelScale, ModelTiepoint, GeoKeyDirectory) centred on (lat, lon) in UTM; None if no
    location / pyproj fails (the reader then assumes 10 m and no location)."""
    if lat is None or lon is None:
        return None
    try:
        from pyproj import Transformer

        epsg = utm_epsg(lat, lon)
        cx, cy = Transformer.from_crs("EPSG:4326", f"EPSG:{epsg}", always_xy=True).transform(lon, lat)
    except Exception:  # noqa: BLE001
        return None
    half = size_px * pix / 2.0
    keys = [1, 1, 0, 4, 1024, 0, 1, 1, 1025, 0, 1, 1, 3072, 0, 1, epsg, 3076, 0, 1, 9001]
    return [(33550, "d", 3, (pix, pix, 0.0)), (33922, "d", 6, (0.0, 0.0, 0.0, cx - half, cy + half, 0.0)),
            (34735, "H", len(keys), keys)]


def _tiff_bytes(arr: np.ndarray, tags) -> bytes:
    import tifffile

    buf = io.BytesIO()
    kw = {"photometric": "minisblack", "planarconfig": "separate"} if arr.ndim == 3 else {}
    tifffile.imwrite(buf, arr, extratags=tags, **kw)
    return buf.getvalue()


def export_files(arr: np.ndarray, modality: str, stem: str, perband: bool, lat: float | None = None,
                 lon: float | None = None) -> list[tuple[str, bytes]]:
    """(C,120,120) cache array -> [(filename, tiff bytes)]: one multi-band file or one single-band file per band."""
    tags = geo_tags(lat, lon, arr.shape[-1])
    bands = S1_BANDS if modality == "s1" else S2_BANDS
    if not perband:
        return [(f"{stem}_{modality}.tif", _tiff_bytes(arr, tags))]
    return [(f"{stem}_{b}.tif", _tiff_bytes(arr[i], tags)) for i, b in enumerate(bands)]


def rank_of(vecs: np.ndarray, q: np.ndarray, true_idx: int) -> int:
    """1-based rank of gallery row ``true_idx`` by inner product with ``q`` (ties count against the truth)."""
    s = vecs @ q.astype(vecs.dtype)
    return int(1 + np.sum(s > s[true_idx]) + np.sum((s == s[true_idx]) & (np.arange(len(s)) < true_idx)))


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _stat(vals: Sequence[float]) -> dict[str, float | None]:
    v = [x for x in vals if x is not None]
    if not v:
        return {"mean": None, "median": None, "p95": None}
    return {"mean": float(np.mean(v)), "median": float(np.median(v)), "p95": float(np.percentile(v, 95))}


def summarize(records: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
    """Per (query modality, variant) rows, the ``patch_id`` baseline included; paired columns vs the baseline."""
    base = {(r["patch_id"], r["modality"]): r for r in records if r["variant"] == "patch_id"}
    rows = []
    keys = sorted({(r["modality"], r["variant"]) for r in records},
                  key=lambda k: (k[0], 0 if k[1] == "patch_id" else 1 + VARIANTS.index(k[1]) if k[1] in VARIANTS else 99))
    for mod, var in keys:
        rs = [r for r in records if r["modality"] == mod and r["variant"] == var]
        n = len(rs)
        ranks = [r["rank_cos"] for r in rs]
        row: dict[str, Any] = {"modality": mod, "variant": var, "n": n}
        for k in (1, 10):
            hit = sum(1 for x in ranks if x <= k)
            lo, hi = wilson(hit, n)
            row[f"R@{k}"] = hit / n if n else None
            row[f"R@{k}_ci"] = [lo, hi]
        row["MRR"] = float(np.mean([1.0 / x for x in ranks])) if n else None
        row["median_rank"] = float(np.median(ranks)) if n else None
        pipe = [r.get("rank_pipeline") for r in rs]
        row["pipeline_R@1"] = sum(1 for x in pipe if x is not None and x <= 1) / n if n else None
        row["pipeline_R@10"] = sum(1 for x in pipe if x is not None and x <= 10) / n if n else None
        row["cos_to_index"] = _stat([r.get("cos") for r in rs])
        row["total_ms"] = _stat([r.get("total_ms") for r in rs])
        row["encode_ms"] = _stat([r.get("encode_ms") for r in rs])
        row["dup_match_rate"] = (sum(1 for r in rs if r.get("matched")) / n) if n and var != "patch_id" else None
        if var != "patch_id":
            pairs = [(r, base[(r["patch_id"], mod)]) for r in rs if (r["patch_id"], mod) in base]
            row["n_paired"] = len(pairs)
            row["same_rank_as_patch_id"] = (sum(1 for r, b in pairs if r["rank_cos"] == b["rank_cos"]) / len(pairs)
                                            if pairs else None)
            row["mean_rank_diff_vs_patch_id"] = (float(np.mean([r["rank_cos"] - b["rank_cos"] for r, b in pairs]))
                                                 if pairs else None)
        rows.append(row)
    return rows


def _f(v, nd=3):
    return "n/a" if v is None else f"{v:.{nd}f}"


def write_markdown(rep: dict, path: Path) -> None:
    L = [f"# Upload retrieval evaluation: {rep['run_id']}", ""]
    L += [f"- Created: {rep['created']}", f"- Hardware: {rep['hardware']}",
          f"- Index: {rep['index_version']} (gallery {rep['gallery']}), patches: {rep['n_patches']} TEST (seed {rep['seed']}), "
          f"robustness subset {rep['n_robust']}",
          f"- Model load + warm-up: {rep['model_load_s']:.1f} s", "",
          "Rank = of the true cross-modal counterpart (same patch, other modality) by raw cosine over the whole "
          "gallery, no filters. R@k with Wilson 95 % CI. `pipeline` = same, from the route's top-50 (verification on).", "",
          "| query | variant | n | R@1 | R@10 | MRR | med. rank | pipe R@1 | pipe R@10 | cos to index (mean / median) | "
          "total ms (med/p95) | encode ms (med) | dup match | same rank as patch-id |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rep["rows"]:
        c = r["cos_to_index"]
        L.append(
            f"| {r['modality']} | {r['variant']} | {r['n']} | {_f(r['R@1'])} [{_f(r['R@1_ci'][0], 2)}, {_f(r['R@1_ci'][1], 2)}] | "
            f"{_f(r['R@10'])} [{_f(r['R@10_ci'][0], 2)}, {_f(r['R@10_ci'][1], 2)}] | {_f(r['MRR'])} | "
            f"{_f(r['median_rank'], 1)} | {_f(r['pipeline_R@1'])} | {_f(r['pipeline_R@10'])} | "
            f"{_f(c['mean'], 4)} / {_f(c['median'], 4)} | {_f(r['total_ms']['median'], 0)} / {_f(r['total_ms']['p95'], 0)} | "
            f"{_f(r['encode_ms']['median'], 0)} | {_f(r['dup_match_rate'], 2)} | {_f(r.get('same_rank_as_patch_id'), 2)} |")
    L += ["", "## Notes", ""] + [f"- {n}" for n in rep["notes"]]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")


# ---------------------------------------------------------------- run
def select_patches(test_ids: Sequence[str], n: int, seed: int) -> list[str]:
    ids = sorted(test_ids)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(ids), size=min(n, len(ids)), replace=False)
    return [ids[i] for i in pick]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=200, help="TEST patches (each queried as S1 and as S2)")
    ap.add_argument("--n-robust", type=int, default=50, help="robustness variants on the first N of them")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--keep-tiffs", action="store_true", help="keep the robustness-variant files (clean_multi always kept)")
    ap.add_argument("--time-budget-min", type=float, default=None, help="stop cleanly after this long; re-run resumes")
    args = ap.parse_args()

    settings, log = _common.init("evaluate_upload")
    import torch

    torch.set_num_threads(max(1, args.threads))
    from starlette.datastructures import UploadFile

    from app.api.deps import AppState
    from app.api.routes.retrieval import get_upload_service, search_upload
    from app.data.catalog import FLAG_MISSING_B03, Catalog
    from app.evaluation.report import hardware_string
    from app.explainability.model import PatchStore
    from app.training.data import eval_dir

    catalog = Catalog.load(settings)
    state = AppState(settings=settings, catalog=catalog)
    engine = state.get_engine(force=True)
    if engine is None:
        sys.exit("evaluate_upload: no retrieval index")
    test_ids = [r["patch_id"] for r in catalog.iter_rows()
                if r.get("split") == "test" and FLAG_MISSING_B03 not in (r.get("quality_flags") or [])
                and r["patch_id"] in engine.pos["s1"] and r["patch_id"] in engine.pos["s2"]]
    patches = select_patches(test_ids, args.n, args.seed)
    n_robust = min(args.n_robust, len(patches))
    store = PatchStore(settings.cache_dir)
    patches = [p for p in patches if store.usable["s1"][store.row_of[p]] and store.usable["s2"][store.row_of[p]]]

    run_id = args.run_id or f"upload_eval_n{args.n}_s{args.seed}"
    out = settings.artifacts_dir / "upload_eval" / run_id
    out.mkdir(parents=True, exist_ok=True)
    rec_path = out / "records.jsonl"
    done = {}
    if rec_path.is_file():
        for line in rec_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                done[(r["patch_id"], r["modality"], r["variant"])] = r
    log.info("%d TEST patches (%d robust), %d records already done", len(patches), n_robust, len(done))

    # ---- load the live model through the real service (timed), warm it with one S1 and one S2 upload
    t0 = time.perf_counter()
    svc = get_upload_service(state)
    svc.explainer._ensure()  # noqa: SLF001
    model_load_s = time.perf_counter() - t0
    captured: dict[str, Any] = {}
    orig_encode = svc.encode

    def recording_encode(parsed):
        res = orig_encode(parsed)
        captured["z"], captured["ms"], captured["matched"] = res[0], res[2], res[3]
        return res

    svc.encode = recording_encode  # type: ignore[method-assign]

    def call(files, mod, tgt):
        uf = [UploadFile(file=io.BytesIO(b), filename=n) for n, b in files]
        t = time.perf_counter()
        resp = search_upload(files=uf, target_modality=tgt, top_k=50,
                             filters=json.dumps({"exclude_same_location": False}),
                             options=json.dumps({"explain": False}), state=state)
        return resp, (time.perf_counter() - t) * 1000.0

    def work_items():
        for i, pid in enumerate(patches):
            for mod in ("s1", "s2"):
                for var in (VARIANTS_BY_MOD[mod] if i < n_robust else ("clean_multi",)):
                    yield pid, mod, var

    def run_one(pid: str, mod: str, var: str) -> dict[str, Any]:
        tgt = "s2" if mod == "s1" else "s1"
        row = catalog.get(pid)
        raw = store.raw(pid, mod)
        arr = apply_variant(raw, mod, var, seed=args.seed * 1_000_003 + store.row_of[pid])
        if mod == "s2":
            arr = arr.astype(np.uint16)
        files = export_files(arr, mod, pid, perband=(var == "clean_perband"), lat=row["lat"], lon=row["lon"])
        d = out / "tiffs" / pid / var
        keep = args.keep_tiffs or var.startswith("clean")
        if keep:
            d.mkdir(parents=True, exist_ok=True)
            for n, b in files:
                (d / n).write_bytes(b)
        resp, total_ms = call(files, mod, tgt)
        z = captured["z"]
        true_idx = engine.pos[tgt][pid]
        ids_top = [x["patch_id"] for x in resp["results"]]
        return {
            "patch_id": pid, "modality": mod, "variant": var,
            "cos": cosine(z, engine.vectors[mod][engine.pos[mod][pid]]),
            "rank_cos": rank_of(engine.vectors[tgt], z, true_idx),
            "rank_pipeline": (ids_top.index(pid) + 1) if pid in ids_top else None,
            "matched": resp["upload"]["matched_dataset_patch_id"] == pid,
            "matched_other": resp["upload"]["matched_dataset_patch_id"] not in (None, pid),
            "encode_ms": float(captured["ms"]), "total_ms": total_ms,
        }

    def run_baseline(pid: str, mod: str) -> dict[str, Any]:
        tgt = "s2" if mod == "s1" else "s1"
        t = time.perf_counter()
        resp = engine.search(pid, mod, tgt, top_k=50, filters={"exclude_same_location": False},
                             options={"explain": False})
        ms = (time.perf_counter() - t) * 1000.0
        ids_top = [x["patch_id"] for x in resp["results"]]
        return {"patch_id": pid, "modality": mod, "variant": "patch_id", "cos": 1.0,
                "rank_cos": rank_of(engine.vectors[tgt], engine.vectors[mod][engine.pos[mod][pid]], engine.pos[tgt][pid]),
                "rank_pipeline": (ids_top.index(pid) + 1) if pid in ids_top else None,
                "matched": None, "encode_ms": None, "total_ms": ms}

    t_start = time.perf_counter()
    stopped = False
    with rec_path.open("a", encoding="utf-8") as fh:
        def emit(r):
            fh.write(json.dumps(r) + "\n")
            fh.flush()
            done[(r["patch_id"], r["modality"], r["variant"])] = r

        for pid in patches:
            for mod in ("s1", "s2"):
                if (pid, mod, "patch_id") not in done:
                    emit(run_baseline(pid, mod))
        if "warm" not in captured and patches:                       # warm-up (not recorded): dup index build etc.
            tw = time.perf_counter()
            for mod in ("s1", "s2"):
                files = export_files(store.raw(patches[0], mod).astype(np.uint16 if mod == "s2" else np.float32),
                                     mod, "warm", False)
                call(files, mod, "s2" if mod == "s1" else "s1")
            captured["warm"] = time.perf_counter() - tw
            log.info("warm-up %.1f s", captured["warm"])
        items = list(work_items())
        for k, (pid, mod, var) in enumerate(items):
            if (pid, mod, var) in done:
                continue
            if args.time_budget_min is not None and (time.perf_counter() - t_start) > args.time_budget_min * 60:
                stopped = True
                log.info("time budget reached; re-run resumes")
                break
            r = run_one(pid, mod, var)
            emit(r)
            log.info("%d/%d %s %s %s rank %d cos %.4f %.0f ms", k + 1, len(items), pid[-12:], mod, var, r["rank_cos"],
                     r["cos"], r["total_ms"])

    items = list(work_items())
    n_done = sum(1 for it in items if it in done)
    if stopped or n_done < len(items):
        print(f"progress: {n_done}/{len(items)} uploads done in {out}; re-run to resume (no report yet)")
        return
    recs = [r for r in done.values() if r["patch_id"] in set(patches)]
    rows = summarize(recs)
    notes = [
        "Uploads are the cache arrays of the patches written as 120x120 GeoTIFFs (S1 float32 dB, S2 uint16) with a UTM "
        "geotransform at 10 m centred on the patch; the pixel values equal the cache, so clean uploads differ from the "
        "index only through the service's live model forward (the index vector is the cached forward of the same model).",
        "clean_* uploads are expected to hit the duplicate detector (dup match) because the arrays are identical to the "
        "cache rows; the embedding is nevertheless always recomputed live.",
        "Variants other than clean are applied to the cache array before export: shift4 = 4 px edge-replicated shift, "
        "gain1.1 = S2 x 1.1 (S2 only), noise0.5db = additive N(0, 0.5 dB) on S1 (S1 only; the reader re-clips to the dB range).",
        "Latency is the wall time of the in-process route call (parse + dup check + encode + search, explain off), "
        "measured warm on a 2-core CPU with other processes possibly running; model load and warm-up are reported separately.",
        "Rank by raw cosine ignores filters and verification (published R@k protocol); the pipeline columns include "
        "semantic verification with same-location exclusion turned off.",
    ]
    report = {
        "run_id": run_id, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "hardware": hardware_string() + f", torch threads {args.threads}", "index_version": engine.version,
        "gallery": {m: len(engine.ids[m]) for m in ("s1", "s2")}, "n_patches": len(patches), "n_robust": n_robust,
        "seed": args.seed, "model_load_s": model_load_s, "warmup_s": captured.get("warm"), "rows": rows, "notes": notes,
    }
    _common.write_json(out / "report.json", report)
    write_markdown(report, out / "report.md")
    print(f"wrote {out / 'report.json'}")


if __name__ == "__main__":
    main()
