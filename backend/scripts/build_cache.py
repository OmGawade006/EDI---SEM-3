"""Build the preprocessed memmap cache (s1.npy, s2.npy, index.parquet) under <artifacts>/cache.

Layout (SPEC 7.2): s1.npy (N, 2, 120, 120) float16 [VV, VH, clipped dB];
s2.npy (N, 12, 120, 120) uint16 in CROMA band order (B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12),
20 m / 60 m bands bilinearly upsampled to 120x120.

Resumable: rows already ``done`` are skipped; each run processes at most ``--limit`` pending rows
(meta order). A patch missing S2 band B03 gets S1 data only (status ``s1_only_missing_B03``) and
zeros in the S2 array - consumers must check ``status`` before using a row. An existing cache with
the old 10-band shape is refused (delete artifacts/cache to rebuild; nothing is deleted for you).
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd

import _common
from app.core.errors import MissingBandError
from app.data.cache import (
    STATUS_DONE, STATUS_ERROR, STATUS_NO_S2, STATUS_PENDING, CacheLayout, s1_shape, save_index,
)
from app.data.metadata import load_meta
from app.data.paths import PATCH_SIZE_PX
from app.preprocessing.sentinel1 import load_s1
from app.preprocessing.sentinel2 import S2_BANDS_CROMA, load_s2_croma


def s2_shape_12(n: int) -> tuple[int, ...]:
    return (n, len(S2_BANDS_CROMA), PATCH_SIZE_PX, PATCH_SIZE_PX)


def open_cache_12(layout: CacheLayout, patch_ids: list[str], patch_ids_s1: list[str]):
    """Create or reopen (r+) the 12-band cache. Returns (s1_memmap, s2_memmap, index_df).
    Raises ValueError on a patch-list or shape mismatch (e.g. an old 10-band cache)."""
    layout.root.mkdir(parents=True, exist_ok=True)
    n = len(patch_ids)
    if layout.index_path.is_file() and layout.s1_path.is_file() and layout.s2_path.is_file():
        index = pd.read_parquet(layout.index_path)
        if list(index["patch_id"]) != list(patch_ids):
            raise ValueError("Existing cache index does not match the current patch list; remove artifacts/cache to rebuild.")
        s1 = np.lib.format.open_memmap(layout.s1_path, mode="r+")
        s2 = np.lib.format.open_memmap(layout.s2_path, mode="r+")
        if s1.shape != s1_shape(n) or s2.shape != s2_shape_12(n):
            raise ValueError(f"Existing cache shapes {s1.shape}/{s2.shape} do not match the 12-band layout "
                             f"{s1_shape(n)}/{s2_shape_12(n)}; remove artifacts/cache to rebuild.")
        return s1, s2, index
    s1 = np.lib.format.open_memmap(layout.s1_path, mode="w+", dtype=np.float16, shape=s1_shape(n))
    s2 = np.lib.format.open_memmap(layout.s2_path, mode="w+", dtype=np.uint16, shape=s2_shape_12(n))
    index = pd.DataFrame({
        "row": np.arange(n, dtype=np.int64),
        "patch_id": patch_ids,
        "patch_id_s1": patch_ids_s1,
        "status": STATUS_PENDING,
    })
    save_index(layout, index)
    return s1, s2, index


def load_one(root, pid: str, pid1: str):
    """Returns (s1 float16 | None, s2 uint16 (12,120,120) | None, status, error)."""
    try:
        s1 = load_s1(root, pid1).astype(np.float16)
    except Exception as exc:
        return None, None, STATUS_ERROR, f"s1: {type(exc).__name__}: {exc}"
    try:
        return s1, load_s2_croma(root, pid), STATUS_DONE, ""
    except MissingBandError as exc:
        return s1, None, STATUS_NO_S2 if exc.band == "B03" else STATUS_ERROR, str(exc)
    except Exception as exc:
        return s1, None, STATUS_ERROR, f"s2: {type(exc).__name__}: {exc}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--limit", type=int, default=None, help="max pending rows to process this run")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--save-every", type=int, default=25)
    args = ap.parse_args()
    settings, log = _common.init("build_cache")
    root = _common.require_dataset(settings)

    meta = load_meta(root)
    layout = CacheLayout(settings.cache_dir)
    s1, s2, index = open_cache_12(layout, meta["patch_id"].tolist(), meta["patch_id_s1"].tolist())
    if "error" not in index.columns:
        index["error"] = ""
    pending = index.index[index["status"].isin([STATUS_PENDING, STATUS_ERROR])].tolist()
    if args.limit is not None:
        pending = pending[: max(args.limit, 0)]
    log.info("cache: %d pending selected", len(pending))

    t0 = time.time()
    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        work = [(i, index.at[i, "patch_id"], index.at[i, "patch_id_s1"]) for i in pending]  # snapshot: workers never touch `index`
        results = ex.map(lambda w: (w[0], load_one(root, w[1], w[2])), work)
        for n, (i, (a1, a2, status, err)) in enumerate(results, 1):
            if a1 is not None:
                s1[i] = a1
            if a2 is not None:
                s2[i] = a2
            index.at[i, "status"] = status
            index.at[i, "error"] = err
            if n % args.save_every == 0:
                s1.flush(); s2.flush(); save_index(layout, index)
    s1.flush(); s2.flush(); save_index(layout, index)
    counts = index["status"].value_counts().to_dict()
    print({"processed_this_run": len(pending), "status_counts": counts, "elapsed_s": round(time.time() - t0, 1),
           "cache_dir": str(layout.root)})


if __name__ == "__main__":
    main()
