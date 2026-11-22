"""Build the patch catalog parquet from meta + splits + per-patch label jsons.

Resumable: per-patch results are appended to ``catalog/catalog_v1.progress.jsonl``; a re-run skips
patches already recorded. Each run processes at most ``--limit`` NEW patches (meta file order).

Output files (under <artifacts>/catalog/):
  * full run (every patch processed): ``catalog_v1.parquet``  <- what the API loads
  * partial run (some patches unprocessed): ``catalog_v1_partial.parquet`` (never picked up by the API,
    so a sample can't masquerade as the full catalog). Unprocessed rows keep labels=null and the
    flag ``labels_not_loaded``.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

import _common
from app.data.catalog import (
    FLAG_LABELS_NOT_LOADED, FLAG_MISSING_B03, FLAG_NESTED_S1, base_frame, load_grouped_split,
)
from app.data.labels import read_label_json
from app.data.paths import existing_s2_bands, has_nested_s1_duplicate, s2_labels_path


def process(root: Path, pid: str, pid1: str) -> dict:
    rec: dict = {"patch_id": pid, "flags": [], "labels_43": None, "labels_19": None, "unknown_labels": []}
    try:
        lab = read_label_json(s2_labels_path(root, pid))
        rec.update(labels_43=lab.labels_43, labels_19=lab.labels_19, unknown_labels=lab.unknown_labels)
        if lab.unknown_labels:
            rec["flags"].append("unknown_label_names")
    except Exception as exc:
        rec["flags"].append("label_json_error")
        rec["error"] = f"{type(exc).__name__}: {exc}"
    if "B03" not in existing_s2_bands(root, pid):
        rec["flags"].append(FLAG_MISSING_B03)
    if has_nested_s1_duplicate(root, pid1):
        rec["flags"].append(FLAG_NESTED_S1)
    return rec


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, default=None, help="max NEW patches to process this run")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    settings, log = _common.init("build_catalog")
    root = _common.require_dataset(settings)

    out_dir = settings.catalog_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    progress = out_dir / "catalog_v1.progress.jsonl"
    done: dict[str, dict] = {}
    if progress.is_file():
        for ln in progress.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                done[r["patch_id"]] = r

    df = base_frame(root)
    todo = [(p, p1) for p, p1 in zip(df["patch_id"], df["patch_id_s1"]) if p not in done]
    if args.limit is not None:
        todo = todo[: max(args.limit, 0)]
    log.info("catalog: %d already done, processing %d new", len(done), len(todo))

    t0 = time.time()
    with progress.open("a", encoding="utf-8") as fh, ThreadPoolExecutor(max_workers=max(1, args.workers)) as ex:
        for rec in ex.map(lambda a: process(root, *a), todo):
            done[rec["patch_id"]] = rec
            fh.write(json.dumps(rec) + "\n")
            fh.flush()

    grouped = load_grouped_split(settings)
    l43, l19, flags = [], [], []
    for pid, base_flags in zip(df["patch_id"], df["quality_flags"]):
        r = done.get(pid)
        known = [f for f in base_flags if f != FLAG_LABELS_NOT_LOADED]
        if r is None or r["labels_19"] is None:
            l43.append(None)
            l19.append(None)
            flags.append(sorted({FLAG_LABELS_NOT_LOADED, *known, *(r["flags"] if r else [])}))
        else:
            l43.append(r["labels_43"])
            l19.append(r["labels_19"])
            flags.append(sorted({*known, *r["flags"]}))
    df["labels_43"], df["labels_19"], df["quality_flags"] = l43, l19, flags
    if grouped:
        df["split_grouped"] = df["patch_id"].map(grouped)

    n_labeled = sum(1 for x in l19 if x is not None)
    complete = n_labeled == len(df)
    target = out_dir / ("catalog_v1.parquet" if complete else "catalog_v1_partial.parquet")
    df.to_parquet(target, index=False)
    manifest = {
        "n_patches": len(df), "n_labeled": n_labeled, "complete": complete,
        "output": str(target), "grouped_split_overlaid": bool(grouped),
        "elapsed_s": round(time.time() - t0, 1),
    }
    _common.write_json(out_dir / "catalog_v1.manifest.json", manifest)
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
