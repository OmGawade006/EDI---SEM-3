"""Build the location-grouped split (needs only the meta CSV; no raster reads).

Patches whose centres are <= 1.3 km apart (transitively) form a group; whole groups go to
train/val/test ~ 80/10/10 (seed 42). Writes artifacts/splits/grouped_v1/{train,val,test}.csv
(one patch_id per line, no header, like the originals) and manifest.json. Asserts that no
cross-split pair lies within 1.3 km. Original split files are never modified.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter

import numpy as np

import _common
from app.data.metadata import SPLIT_NAMES, load_meta, load_original_splits
from app.data.splits import (
    DEFAULT_RADIUS_KM, DEFAULT_RATIOS, assert_no_leakage, assign_groups, build_groups,
    group_stats, min_cross_split_distance_km,
)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--radius-km", type=float, default=DEFAULT_RADIUS_KM)
    args = ap.parse_args()
    settings, log = _common.init("build_grouped_split")
    root = _common.require_dataset(settings)

    meta = load_meta(root)
    lat, lon = meta["lat"].to_numpy(), meta["lon"].to_numpy()
    ids = meta["patch_id"].tolist()

    gid = build_groups(lat, lon, args.radius_km)
    stats = group_stats(gid)
    split = assign_groups(gid, DEFAULT_RATIOS, seed=args.seed)
    min_cross = assert_no_leakage(lat, lon, split, args.radius_km)  # raises on leakage

    # Context: how leaky were the ORIGINAL splits under the same definition?
    orig = load_original_splits(root)
    orig_split = [orig[p] for p in ids]
    orig_min, orig_pairs = min_cross_split_distance_km(lat, lon, orig_split)
    # patches in original test with a train patch within radius
    tr = np.array([s == "train" for s in orig_split])
    te_idx = [i for i, s in enumerate(orig_split) if s == "test"]
    from app.data.geo import haversine_km

    test_leaky = 0
    for i in te_idx:
        d = haversine_km(lat[i], lon[i], lat[tr], lon[tr])
        test_leaky += int((d <= args.radius_km).any())

    out = settings.grouped_split_dir
    out.mkdir(parents=True, exist_ok=True)
    sizes = {}
    for s in SPLIT_NAMES:
        members = [p for p, sp in zip(ids, split) if sp == s]
        sizes[s] = len(members)
        (out / f"{s}.csv").write_text("\n".join(members) + "\n", encoding="utf-8")

    changed = sum(1 for a, b in zip(orig_split, split) if a != b)
    manifest = {
        "name": "grouped_v1", "seed": args.seed, "radius_km": args.radius_km,
        "ratios": DEFAULT_RATIOS, "n_patches": len(ids), "split_sizes": sizes,
        "groups": {
            "n_groups": stats.n_groups, "n_singletons": stats.n_singletons,
            "max_group_size": stats.max_group_size, "size_histogram": stats.size_histogram,
        },
        "leakage_check": {
            "method": "independent brute-force haversine over all cross-split pairs",
            "passed": True, "min_cross_split_distance_km": round(min_cross, 4),
        },
        "original_split_for_comparison": {
            "min_cross_split_distance_km": round(orig_min, 4),
            "cross_split_pairs_within_radius": orig_pairs,
            "test_patches_with_train_patch_within_radius": test_leaky,
            "n_test": len(te_idx),
        },
        "patches_whose_split_differs_from_original": changed,
        "split_label_counts_are_balanced": "not assessed (labels not required by this script)",
    }
    _common.write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2))
    log.info("wrote %s", out)


if __name__ == "__main__":
    main()
