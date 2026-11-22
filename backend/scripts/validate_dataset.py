"""Phase 1 dataset validation report.

Cheap global checks (meta CSV, original splits) always run on the whole table. File-level checks
(band shapes/dtypes/ranges, label jsons, footprint vs meta coordinates) run on a deterministic,
evenly-spaced sample of ``--limit`` patches because Google Drive reads are slow.

Outputs: <artifacts>/reports/dataset_validation.json and .md
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import tifffile

import _common
from app.data.geo import footprint_centre_lonlat, haversine_km
from app.data.labels import read_label_json
from app.data.metadata import SPLIT_NAMES, load_meta, load_original_splits
from app.data.paths import (
    S1_POLARISATIONS, S2_BANDS_ALL, S2_NATIVE_SIZE, existing_s2_bands, has_nested_s1_duplicate,
    s1_labels_path, s1_pol_path, s2_band_path, s2_labels_path,
)


def check_patch(root: Path, row: dict) -> dict:
    pid, pid1 = row["patch_id"], row["patch_id_s1"]
    issues: list[str] = []
    out: dict = {"patch_id": pid, "patch_id_s1": pid1, "s2": {}, "s1": {}}

    present = existing_s2_bands(root, pid)
    out["s2_bands_present"] = present
    for b in S2_BANDS_ALL:
        if b not in present:
            issues.append(f"missing_band_{b}")
            continue
        a = tifffile.imread(s2_band_path(root, pid, b))
        exp = S2_NATIVE_SIZE[b]
        if a.shape != (exp, exp):
            issues.append(f"bad_shape_{b}:{a.shape}")
        if a.dtype != np.uint16:
            issues.append(f"bad_dtype_{b}:{a.dtype}")
        out["s2"][b] = {"shape": list(a.shape), "dtype": str(a.dtype), "min": int(a.min()), "max": int(a.max())}

    for pol in S1_POLARISATIONS:
        p = s1_pol_path(root, pid1, pol)
        if not p.is_file():
            issues.append(f"missing_s1_{pol}")
            continue
        a = tifffile.imread(p)
        if a.shape != (120, 120):
            issues.append(f"bad_shape_s1_{pol}:{a.shape}")
        out["s1"][pol] = {
            "shape": list(a.shape), "dtype": str(a.dtype),
            "min": float(np.nanmin(a)), "max": float(np.nanmax(a)),
            "nan": int(np.isnan(a).sum()),
        }
    out["s1_nested_duplicate_folder"] = has_nested_s1_duplicate(root, pid1)

    try:
        l2 = read_label_json(s2_labels_path(root, pid))
        l1 = read_label_json(s1_labels_path(root, pid1))
        out["labels_43"] = l2.labels_43
        out["labels_19"] = l2.labels_19
        out["unknown_labels"] = l2.unknown_labels + l1.unknown_labels
        out["s1_s2_labels_identical"] = set(l1.labels_raw) == set(l2.labels_raw)
        if not out["s1_s2_labels_identical"]:
            issues.append("s1_s2_label_mismatch")
        if l2.unknown_labels:
            issues.append(f"unknown_labels:{l2.unknown_labels}")
        if l2.projection and l2.coordinates:
            lon, lat = footprint_centre_lonlat(l2.coordinates, l2.projection)
            off_m = float(haversine_km(lat, lon, row["lat"], row["lon"])) * 1000.0
            out["footprint_centre_offset_m"] = off_m
            if off_m > 100:
                issues.append(f"footprint_vs_meta_offset_{off_m:.0f}m")
    except Exception as exc:  # report, never crash the whole run
        issues.append(f"label_json_error:{type(exc).__name__}:{exc}")
    out["issues"] = issues
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=20, help="patches to inspect at file level (default 20)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    settings, log = _common.init("validate_dataset")
    root = _common.require_dataset(settings)

    t0 = time.time()
    meta = load_meta(root)
    splits = load_original_splits(root)
    split_sizes = {s: sum(1 for v in splits.values() if v == s) for s in SPLIT_NAMES}
    global_checks = {
        "n_patches": int(len(meta)),
        "ids_unique": bool(meta["patch_id"].is_unique),
        "s1_ids_unique": bool(meta["patch_id_s1"].is_unique),
        "null_cells": int(meta.isna().sum().sum()),
        "original_split_sizes": split_sizes,
        "original_split_total": len(splits),
        "all_split_ids_in_meta": set(splits) <= set(meta["patch_id"]),
        "all_meta_ids_in_split": set(meta["patch_id"]) <= set(splits),
        "lat_range": [float(meta["lat"].min()), float(meta["lat"].max())],
        "lon_range": [float(meta["lon"].min()), float(meta["lon"].max())],
        "climatezones": sorted(int(x) for x in meta["climatezone"].unique()),
    }

    n = min(max(args.limit, 0), len(meta))
    idx = np.unique(np.linspace(0, len(meta) - 1, n).round().astype(int)) if n else []
    sample = [meta.iloc[i].to_dict() for i in idx]
    log.info("inspecting %d patches", len(sample))
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        results = list(ex.map(lambda r: check_patch(root, r), sample))

    issue_counts: dict[str, int] = {}
    for r in results:
        for i in r["issues"]:
            key = i.split(":")[0]
            issue_counts[key] = issue_counts.get(key, 0) + 1
    offs = [r["footprint_centre_offset_m"] for r in results if "footprint_centre_offset_m" in r]
    summary = {
        "sampled_patches": len(results),
        "patches_with_issues": sum(1 for r in results if r["issues"]),
        "issue_counts": issue_counts,
        "footprint_vs_meta_offset_m": (
            {"median": float(np.median(offs)), "max": float(np.max(offs))} if offs else None
        ),
        "nested_s1_duplicate_in_sample": sum(1 for r in results if r["s1_nested_duplicate_folder"]),
        "elapsed_s": round(time.time() - t0, 1),
    }
    report = {
        "dataset_root": str(root),
        "note": "File-level checks cover a sample only; they do not prove the other patches are clean.",
        "global_checks": global_checks,
        "summary": summary,
        "patches": results,
    }
    jpath = settings.reports_dir / "dataset_validation.json"
    _common.write_json(jpath, report)

    md = [
        "# Dataset validation (sample)", "",
        f"Dataset root: `{root}`", "",
        "## Global checks (whole meta table and original splits)", "",
        *[f"- {k}: `{v}`" for k, v in global_checks.items()], "",
        f"## File-level checks ({len(results)} sampled patches, evenly spaced)", "",
        f"- patches with issues: {summary['patches_with_issues']}",
        f"- issue counts: `{issue_counts}`",
        f"- footprint centre vs meta lat/lon offset (m): `{summary['footprint_vs_meta_offset_m']}`",
        f"- nested S1 duplicate folders in sample: {summary['nested_s1_duplicate_in_sample']}",
        f"- elapsed: {summary['elapsed_s']} s", "",
        "| patch_id | issues |", "|---|---|",
        *[f"| `{r['patch_id']}` | {', '.join(r['issues']) or 'none'} |" for r in results], "",
        "_Sample only; not a proof for unsampled patches._", "",
    ]
    (settings.reports_dir / "dataset_validation.md").write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {jpath} and .md")
    print("global:", global_checks)
    print("summary:", summary)


if __name__ == "__main__":
    main()
