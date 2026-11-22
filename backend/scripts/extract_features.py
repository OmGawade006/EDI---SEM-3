"""Extract frozen (or fine-tuned) CROMA embeddings from the preprocessed cache.

Reads  <artifacts>/cache/{s1.npy, s2.npy, index.parquet, norm_stats.json}  (memmaps, read-only)
Writes <artifacts>/features/<encoder>/{s1.npy, s2.npy, valid_s1.npy, valid_s2.npy, meta.json}

* s1.npy / s2.npy are float32 (N, D), row-aligned with cache/index.parquet. Rows that were not
  (or could not be) encoded are zero and ``valid_*.npy`` is False for them. Rows with cache status
  ``s1_only_missing_B03`` get an S1 embedding but never an S2 one.
* Resumable: ``valid_*.npy`` is the progress record (written after the feature chunk is flushed);
  a re-run only encodes valid==False usable rows. ``--limit N`` encodes at most N pending rows per modality.
* Inputs are normalised with the TRAIN-only statistics in norm_stats.json using the CROMA recipe
  (mean +/- 2 std -> [0, 1]); see app/models/croma.py for the cited spec.
* ``--weights`` accepts the official CROMA_<size>.pt or a fine-tuned checkpoint in the same layout.
  Features from different weights/stats are never mixed: a mismatch with an existing meta.json aborts.

    python scripts/extract_features.py --encoder croma_base --batch-size 16 --threads 4 --limit 8
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import _common
from app.data.cache import USABLE_S1, USABLE_S2, CacheLayout
from app.models.croma import EMBED_DIM, load_croma, preprocess_s1, preprocess_s2
from app.preprocessing.normalize import load_stats

REPO_ROOT = Path(__file__).resolve().parents[2]
ENCODERS = {"croma_base": "base", "croma_large": "large"}
DEFAULT_WEIGHTS = {"base": REPO_ROOT / "models" / "croma" / "CROMA_base.pt",
                   "large": REPO_ROOT / "models" / "croma" / "CROMA_large.pt"}


def sha256_file(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def _open_out(path: Path, shape: tuple[int, ...], dtype) -> np.ndarray:
    if path.is_file():
        arr = np.lib.format.open_memmap(path, mode="r+")
        if arr.shape != shape:
            raise ValueError(f"{path} has shape {arr.shape}, expected {shape}; remove it to restart")
        return arr
    return np.lib.format.open_memmap(path, mode="w+", dtype=dtype, shape=shape)


def _save_npy_atomic(path: Path, arr: np.ndarray) -> None:
    tmp = path.with_name(path.stem + ".tmp.npy")
    np.save(tmp, arr)
    tmp.replace(path)


def run_extraction(
    cache_dir: Path,
    out_dir: Path,
    encoder: str = "croma_base",
    weights: Path | None = None,
    batch_size: int = 16,
    limit: int | None = None,
    allow_random_weights: bool = False,
    log=print,
    norm_stats: Path | None = None,
) -> dict:
    """Encode pending cache rows. Returns a summary dict (counts, throughput, paths)."""
    if encoder not in ENCODERS:
        raise ValueError(f"unknown encoder {encoder!r}; choose from {sorted(ENCODERS)}")
    size = ENCODERS[encoder]
    layout = CacheLayout(Path(cache_dir))
    if not layout.index_path.is_file():
        raise FileNotFoundError(f"no cache index at {layout.index_path}; run scripts/build_cache.py")
    # A fine-tuned encoder must be fed with the stats it was trained with (e.g. the reBEN stats from the Kaggle
    # sidecar), so --norm-stats overrides the BEN-GE train-split stats in the cache.
    stats_path = Path(norm_stats) if norm_stats is not None else layout.norm_stats_path
    if not stats_path.is_file():
        raise FileNotFoundError(f"no {stats_path}; run scripts/compute_norm_stats.py first")
    index = pd.read_parquet(layout.index_path)
    n = len(index)
    stats = load_stats(stats_path)
    s1_stats, s2_stats = stats["s1"], stats["s2"]

    if weights is None:
        weights = DEFAULT_WEIGHTS[size]
    if Path(weights).is_file():
        weights_sha, weights_arg = sha256_file(Path(weights)), Path(weights)
    elif allow_random_weights:
        weights_sha, weights_arg = "random_init_NOT_PRETRAINED", None
    else:
        raise FileNotFoundError(f"weights not found: {weights} (run scripts/download_weights.py)")
    stats_sha = hashlib.sha256(stats_path.read_bytes()).hexdigest()

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir / "meta.json"
    old_meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else None
    dim = EMBED_DIM[size]
    feats = {m: _open_out(out_dir / f"{m}.npy", (n, dim), np.float32) for m in ("s1", "s2")}
    valid = {m: _open_out(out_dir / f"valid_{m}.npy", (n,), np.bool_) for m in ("s1", "s2")}
    if old_meta is not None and any(valid[m].any() for m in valid):
        if old_meta.get("weights_sha256") != weights_sha or old_meta.get("norm_stats_sha256") != stats_sha:
            raise RuntimeError(f"{out_dir} already holds features from different weights or norm stats; "
                               "use another encoder directory or delete it (refusing to mix).")

    model = load_croma(size=size, weights_path=weights_arg, device="cpu")
    cache_arr = {"s1": np.load(layout.s1_path, mmap_mode="r"), "s2": np.load(layout.s2_path, mmap_mode="r")}
    for m in cache_arr:
        if cache_arr[m].shape[0] != n:
            raise ValueError(f"cache {m}.npy has {cache_arr[m].shape[0]} rows but index has {n}")
    usable = {"s1": index["status"].isin(USABLE_S1).to_numpy(), "s2": index["status"].isin(USABLE_S2).to_numpy()}
    prep = {"s1": (preprocess_s1, s1_stats, model.encode_s1), "s2": (preprocess_s2, s2_stats, model.encode_s2)}

    summary: dict = {"encoder": encoder, "n_rows": n, "dim": dim, "out_dir": str(out_dir), "per_modality": {}}
    total_items, total_time = 0, 0.0
    for m in ("s1", "s2"):
        todo = np.flatnonzero(usable[m] & ~valid[m]).tolist()
        if limit is not None:
            todo = todo[: max(limit, 0)]
        fn, st, encode = prep[m]
        t0 = time.perf_counter()
        for b in range(0, len(todo), batch_size):
            rows = todo[b: b + batch_size]
            x = fn(np.asarray(cache_arr[m][rows]), st.mean, st.std)
            with torch.inference_mode():
                emb = encode(x).float().numpy()
            if not np.isfinite(emb).all():
                raise RuntimeError(f"non-finite embeddings for {m} rows {rows[:3]}...")
            feats[m][rows] = emb
            feats[m].flush()
            valid[m][rows] = True  # progress is recorded only after the features are flushed
            valid[m].flush()
            done = b + len(rows)
            log(f"[{m}] {done}/{len(todo)}  {done / (time.perf_counter() - t0):.2f} patches/s")
        dt = time.perf_counter() - t0
        summary["per_modality"][m] = {
            "encoded_this_run": len(todo), "seconds": round(dt, 3),
            "patches_per_s": round(len(todo) / dt, 3) if todo and dt > 0 else None,
            "valid_total": int(valid[m].sum()), "usable_total": int(usable[m].sum()),
        }
        total_items += len(todo)
        total_time += dt
    pairs = min(summary["per_modality"][m]["encoded_this_run"] for m in ("s1", "s2"))
    both_t = total_time
    summary["combined_patches_per_s"] = round(total_items / total_time, 3) if total_time > 0 and total_items else None
    summary["pairs_per_s_s1_plus_s2"] = round(pairs / both_t, 3) if both_t > 0 and pairs else None

    meta = {
        "encoder": encoder, "weights_sha256": weights_sha,
        "weights_file": Path(weights).name if weights_arg is not None else None,
        "norm_stats_sha256": stats_sha, "norm_stats_file": str(stats_path), "n": n, "dim": dim,
        "created": old_meta["created"] if old_meta else datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "torch_version": torch.__version__,
        "valid_s1": int(valid["s1"].sum()), "valid_s2": int(valid["s2"].sum()),
        "preprocessing": "per-channel (x-(mean-2std))/(4std) clipped to [0,1], train-only fixed stats; "
                         "S2 order B01,B02,B03,B04,B05,B06,B07,B08,B8A,B09,B11,B12; S1 VV,VH",
        "last_run_throughput": {k: v for k, v in summary.items() if k != "per_modality"} | {"per_modality": summary["per_modality"]},
    }
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    summary["meta"] = str(meta_path)
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--encoder", default="croma_base", choices=sorted(ENCODERS))
    ap.add_argument("--weights", type=Path, default=None, help="checkpoint (default models/croma/CROMA_<size>.pt)")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=None, help="max pending rows per modality this run")
    ap.add_argument("--out-name", default=None, help="features subdirectory name (default: encoder name)")
    ap.add_argument("--norm-stats", type=Path, default=None,
                    help="norm stats JSON the encoder was trained with (default: cache/norm_stats.json)")
    args = ap.parse_args()
    settings, _ = _common.init("extract_features")
    torch.set_num_threads(max(1, args.threads))
    out_dir = settings.artifacts_dir / "features" / (args.out_name or args.encoder)
    try:
        summary = run_extraction(settings.cache_dir, out_dir, args.encoder, args.weights, args.batch_size, args.limit,
                                 norm_stats=args.norm_stats)
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        sys.exit(f"extract_features: {exc}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
