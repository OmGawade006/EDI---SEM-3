"""Compute per-band mean/std/p2/p98 on the TRAIN split only -> <artifacts>/cache/norm_stats.json.

Uses the grouped_v1 train split when built, otherwise the original train split. Only cache rows that
are actually built (status done / usable) are used; it refuses to write stats if there are none.
``--limit`` caps how many train rows are used (the first N usable, in cache order).
"""

from __future__ import annotations

import argparse
import sys

import numpy as np

import _common
from app.data.cache import USABLE_S1, USABLE_S2, CacheLayout
from app.data.catalog import load_grouped_split
from app.data.metadata import load_original_splits
from app.preprocessing.normalize import compute_band_stats, save_stats
from app.preprocessing.sentinel2 import S2_BANDS_CROMA


def main() -> None:
    import pandas as pd

    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--pixels-per-patch-band", type=int, default=2048)
    args = ap.parse_args()
    settings, log = _common.init("compute_norm_stats")

    layout = CacheLayout(settings.cache_dir)
    if not layout.index_path.is_file():
        sys.exit("No cache found. Run scripts/build_cache.py first.")
    index = pd.read_parquet(layout.index_path)

    split = load_grouped_split(settings)
    split_name = "grouped_v1"
    if split is None:
        root = _common.require_dataset(settings)
        split, split_name = load_original_splits(root), "original"
    is_train = index["patch_id"].map(lambda p: split.get(p) == "train")

    rows_s1 = index.index[is_train & index["status"].isin(USABLE_S1)].tolist()
    rows_s2 = index.index[is_train & index["status"].isin(USABLE_S2)].tolist()
    if args.limit is not None:
        rows_s1, rows_s2 = rows_s1[: args.limit], rows_s2[: args.limit]
    if not rows_s1 or not rows_s2:
        sys.exit("No built TRAIN rows in the cache; refusing to write statistics.")

    s1 = np.load(layout.s1_path, mmap_mode="r")
    s2 = np.load(layout.s2_path, mmap_mode="r")
    if s2.shape[1] != len(S2_BANDS_CROMA):
        sys.exit(f"cache s2.npy has {s2.shape[1]} bands, expected 12 (CROMA order); rebuild the cache.")
    stats = {
        "s1": compute_band_stats(s1, rows_s1, ["VV", "VH"], args.pixels_per_patch_band),
        "s2": compute_band_stats(s2, rows_s2, list(S2_BANDS_CROMA), args.pixels_per_patch_band),
    }
    save_stats(layout.norm_stats_path, stats, {"split_used": split_name, "train_only": True})
    print({k: {"n_patches": v.n_patches, "mean": v.mean.round(3).tolist()} for k, v in stats.items()},
          "->", layout.norm_stats_path)


if __name__ == "__main__":
    main()
