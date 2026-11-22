#!/usr/bin/env python
"""Build the BEN-GE-8K leakage-exclusion list for fine-tuning on BigEarthNet v2.0 (reBEN).

BEN-GE-8K is a subset of BigEarthNet v1 (Sentinel-2 L2A). reBEN (Zenodo 10891137) re-processes the same
scenes, and its ``metadata.parquet`` carries the v1 patch name of every patch in column ``s2v1_name``.
A model fine-tuned on reBEN must not have seen the patches we evaluate on, so we exclude:

1. NAME MATCH   every reBEN patch whose ``s2v1_name`` equals a BEN-GE-8K ``patch_id`` (all 8,000, any split).
2. PROXIMITY    every reBEN patch whose centre is within ``--radius-km`` (default 1.3 km) of the centre of a
                BEN-GE-8K patch in the guarded splits (default: grouped_v1 ``val`` and ``test``). This also
                removes the same footprint imaged on other dates, and the neighbouring patches.

reBEN has no lat/lon column. Patch positions are reconstructed from the patch name:

    S2<A|B>_MSIL2A_<date>T<time>_N9999_R<orbit>_T<tile>_<i>_<j>

(1200 m patches on a grid anchored at the tile corner; the second-to-last and last integers are ``i`` and
``j``.) Empirically (verified on all 8,000 BEN-GE-8K patches, per-tile spread <= 1 m) ``i`` runs EAST and
``j`` runs SOUTH:  ``easting = x0(tile) + (i + .5) * 1200``,  ``northing = y0(tile) - (j + .5) * 1200`` in the
tile's UTM zone.  ``x0, y0`` of a tile are not published in the metadata, so they are derived from the
BEN-GE-8K patches of that tile (their lat/lon is exact).  Consequence, stated honestly: only tiles that
contain at least one BEN-GE-8K patch can be positioned; reBEN patches in other tiles are not checked by
proximity (they can only matter where tiles overlap by ~10 km near a guarded patch).  The count of such
tiles/patches is written into the output ``stats``.

Output JSON (small; upload it to Kaggle as a private dataset, see README.md)::

    {"version": 1, "radius_km": 1.3, "guard_splits": ["val","test"], "reben_record": "10891137",
     "exclude_patch_ids": [<reBEN patch_id>, ...], "stats": {...}}

Only numpy / pandas / pyarrow / scipy / pyproj are needed. Nothing is written outside ``--out``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

PATCH_M = 1200.0
EARTH_RADIUS_KM = 6371.0088
REBEN_RECORD = "10891137"
REBEN_META_URL = f"https://zenodo.org/records/{REBEN_RECORD}/files/metadata.parquet?download=1"
REBEN_EXTRA_URL = f"https://zenodo.org/records/{REBEN_RECORD}/files/metadata_for_patches_with_snow_cloud_or_shadow.parquet?download=1"
REBEN_META_MD5 ="55687065e77b6d0b0f1ff604a6e7b49c"  # from the Zenodo record
GUARD_DEFAULT = ("val", "test")


# ----------------------------------------------------------------------------------------- name parsing
def split_ij(name: str) -> tuple[int, int]:
    """(i, j) = the last two integers of a BigEarthNet patch name (v1, v2 S2 or S1)."""
    parts = name.split("_")
    return int(parts[-2]), int(parts[-1])


def tile_from_benge_s1(patch_id_s1: str) -> str:
    """'S1B_IW_GRDH_1SDV_20170929T045327_34TCR_64_46' -> '34TCR'."""
    return patch_id_s1.split("_")[-3]


def tile_from_reben_patch_id(patch_id: str) -> str:
    """'S2A_MSIL2A_20170613T101031_N9999_R022_T33UUP_26_57' -> '33UUP'."""
    tok = patch_id.split("_")[-3]
    if not tok.startswith("T"):
        raise ValueError(f"unexpected reBEN patch_id (no tile token): {patch_id!r}")
    return tok[1:]


def utm_epsg(tile: str) -> int:
    """EPSG code of the tile's UTM zone ('34TCR' -> 32634; latitude band letter >= 'N' is north)."""
    zone = int(tile[:2])
    return (32600 if tile[2].upper() >= "N" else 32700) + zone


def normalise_time_name(name: str) -> str:
    """Zero-pad the HHMMSS token ('...20170924T93021_..' -> '...20170924T093021_..').

    BigEarthNet v1 / BEN-GE-8K / reBEN ``s2v1_name`` drop the leading zero of the time of day; matching is done
    on the raw string AND on this padded form so either convention matches."""
    p = name.split("_")
    if len(p) > 2 and "T" in p[2]:
        d, t = p[2].split("T", 1)
        p[2] = d + "T" + t.zfill(6)
    return "_".join(p)


# ---------------------------------------------------------------------------------------- geometry
def _lonlat_to_xyz(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    lam, phi = np.radians(lon), np.radians(lat)
    return np.stack([np.cos(phi) * np.cos(lam), np.cos(phi) * np.sin(lam), np.sin(phi)], axis=1)


def derive_tile_origins(meta: pd.DataFrame) -> tuple[dict[str, tuple[float, float]], dict]:
    """Per-tile UTM origin (x0, y0) from BEN-GE-8K rows (columns patch_id, patch_id_s1, lon, lat).

    Returns ({tile: (x0, y0)}, info) where info reports the max per-tile spread (m) of the individual
    patch estimates; a large spread means the (i, j) -> (E, N) convention does not hold."""
    from pyproj import Transformer

    tiles = meta["patch_id_s1"].map(tile_from_benge_s1)
    ij = np.array([split_ij(p) for p in meta["patch_id"]])
    out: dict[str, tuple[float, float]] = {}
    spreads: list[float] = []
    for tile in sorted(tiles.unique()):
        sel = (tiles == tile).to_numpy()
        tr = Transformer.from_crs("EPSG:4326", f"EPSG:{utm_epsg(tile)}", always_xy=True)
        x, y = tr.transform(meta["lon"].to_numpy()[sel], meta["lat"].to_numpy()[sel])
        x0 = np.asarray(x) - (ij[sel, 0] + 0.5) * PATCH_M
        y0 = np.asarray(y) + (ij[sel, 1] + 0.5) * PATCH_M
        out[tile] = (float(np.median(x0)), float(np.median(y0)))
        spreads.append(float(max(np.abs(x0 - out[tile][0]).max(), np.abs(y0 - out[tile][1]).max())))
    return out, {"n_tiles": len(out), "max_origin_spread_m": max(spreads) if spreads else None}


def reben_centres(
    patch_ids: Iterable[str], origins: dict[str, tuple[float, float]]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(lon, lat, positioned) for reBEN patch ids; unpositioned (tile without anchor) rows are NaN."""
    from pyproj import Transformer

    ids = list(patch_ids)
    n = len(ids)
    lon = np.full(n, np.nan)
    lat = np.full(n, np.nan)
    tiles = np.array([tile_from_reben_patch_id(p) for p in ids])
    ij = np.array([split_ij(p) for p in ids]).reshape(n, 2)
    for tile in np.unique(tiles):
        if tile not in origins:
            continue
        sel = tiles == tile
        x0, y0 = origins[tile]
        e = x0 + (ij[sel, 0] + 0.5) * PATCH_M
        nn = y0 - (ij[sel, 1] + 0.5) * PATCH_M
        tr = Transformer.from_crs(f"EPSG:{utm_epsg(str(tile))}", "EPSG:4326", always_xy=True)
        lo, la = tr.transform(e, nn)
        lon[sel], lat[sel] = lo, la
    return lon, lat, ~np.isnan(lon)


def within_radius(
    lon_a: np.ndarray, lat_a: np.ndarray, lon_b: np.ndarray, lat_b: np.ndarray, radius_km: float
) -> np.ndarray:
    """Bool (len(a),): True if point a is within ``radius_km`` of ANY point b (great-circle, KD-tree on the sphere)."""
    from scipy.spatial import cKDTree

    if len(lon_b) == 0 or len(lon_a) == 0:
        return np.zeros(len(lon_a), dtype=bool)
    chord = 2.0 * np.sin(radius_km / (2.0 * EARTH_RADIUS_KM))
    tree = cKDTree(_lonlat_to_xyz(np.asarray(lon_b), np.asarray(lat_b)))
    d, _ = tree.query(_lonlat_to_xyz(np.asarray(lon_a), np.asarray(lat_a)), k=1, distance_upper_bound=chord * (1 + 1e-9))
    return np.isfinite(d)


# --------------------------------------------------------------------------------------------- main
def load_splits(splits_dir: Path) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    for name in ("train", "val", "test"):
        f = splits_dir / f"{name}.csv"
        if f.is_file():
            out[name] = [ln.strip() for ln in f.read_text(encoding="utf-8").splitlines() if ln.strip()]
    return out


def md5_file(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_exclusion(
    benge_meta: pd.DataFrame,
    splits: dict[str, list[str]],
    reben_meta: pd.DataFrame,
    radius_km: float = 1.3,
    guard_splits: tuple[str, ...] = GUARD_DEFAULT,
    reben_extra: pd.DataFrame | None = None,
) -> dict:
    """Return the exclusion dict (see module docstring). ``reben_meta`` needs patch_id and s2v1_name.
    ``reben_extra`` (optional) = the snow/cloud parquet; its rows are also matched/positioned so the list is
    complete even for patches not in the main parquet."""
    reben = reben_meta if reben_extra is None else pd.concat([reben_meta, reben_extra], ignore_index=True)
    reben = reben.drop_duplicates("patch_id").reset_index(drop=True)

    # 1. name match (raw and zero-padded time, on both sides)
    benge_keys = set(benge_meta["patch_id"]) | {normalise_time_name(p) for p in benge_meta["patch_id"]}
    v1 = reben["s2v1_name"]
    name_hit = (v1.isin(benge_keys) | v1.map(normalise_time_name).isin(benge_keys)).to_numpy()

    # 2. proximity to guarded BEN-GE patches
    origins, info = derive_tile_origins(benge_meta)
    lon, lat, positioned = reben_centres(reben["patch_id"], origins)
    if "all" in guard_splits:  # every BEN-GE-8K patch, whatever the split file says
        g = benge_meta
    else:
        guarded_ids = {p for s in guard_splits for p in splits.get(s, [])}
        g = benge_meta[benge_meta["patch_id"].isin(guarded_ids)]
    near = np.zeros(len(reben), dtype=bool)
    idx = np.flatnonzero(positioned)
    near[idx] = within_radius(lon[idx], lat[idx], g["lon"].to_numpy(), g["lat"].to_numpy(), radius_km)

    excl = name_hit | near
    reben_tiles = reben["patch_id"].map(tile_from_reben_patch_id)
    unanchored = ~reben_tiles.isin(set(origins))
    stats = {
        "n_benge_patches": int(len(benge_meta)),
        "n_benge_guarded": int(len(g)),
        "n_reben_patches_considered": int(len(reben)),
        "n_name_matches": int(name_hit.sum()),
        "n_benge_matched_by_name": int(benge_meta["patch_id"].isin(set(v1) | set(v1.map(normalise_time_name))).sum()),
        "n_proximity_hits": int(near.sum()),
        "n_proximity_only": int((near & ~name_hit).sum()),
        "n_excluded_total": int(excl.sum()),
        "n_reben_tiles": int(reben_tiles.nunique()),
        "n_reben_tiles_unanchored": int(reben_tiles[unanchored].nunique()),
        "n_reben_patches_unpositioned": int(unanchored.sum()),
        "tile_origin_info": info,
        "convention": "easting = x0 + (i+.5)*1200 ; northing = y0 - (j+.5)*1200 ; i, j = last two ints of the name",
    }
    return {
        "version": 1,
        "radius_km": radius_km,
        "guard_splits": list(guard_splits),
        "reben_record": REBEN_RECORD,
        # True when the snow/cloud/shadow parquet was matched/positioned too (the list is then complete for those patches)
        "reben_extra_included": reben_extra is not None,
        # per-tile UTM origin (x0, y0) so consumers (kaggle/reben_test_embed.py) can place reBEN patches without BEN-GE meta
        "tile_origins": {t: [float(x0), float(y0)] for t, (x0, y0) in sorted(origins.items())},
        "exclude_patch_ids": sorted(reben.loc[excl, "patch_id"].tolist()),
        "stats": stats,
    }


def _download(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    with urllib.request.urlopen(url, timeout=120) as r, open(dest, "wb") as fh:
        while True:
            b = r.read(1 << 20)
            if not b:
                break
            fh.write(b)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--benge-meta", required=True, help="ben-ge-8k_meta.csv (patch_id, patch_id_s1, lon, lat, ...)")
    ap.add_argument("--splits-dir", required=True, help="dir with train.csv/val.csv/test.csv (e.g. backend/artifacts/splits/grouped_v1)")
    ap.add_argument("--reben-metadata", required=True, help="reBEN metadata.parquet (downloaded if missing and --download)")
    ap.add_argument("--reben-extra-metadata", default=None, help="optional metadata_for_patches_with_snow_cloud_or_shadow.parquet")
    ap.add_argument("--out", required=True, help="output JSON path")
    ap.add_argument("--radius-km", type=float, default=1.3)
    ap.add_argument("--guard", default=",".join(GUARD_DEFAULT),
                    help="comma list of BEN-GE splits to guard by proximity (train,val,test = all three; 'all' = every BEN-GE-8K "
                         "patch regardless of the split files; use for evaluation-only benchmarks on reBEN test)")
    ap.add_argument("--download", action="store_true", help="download reBEN metadata.parquet (3.6 MB) from Zenodo if missing")
    ap.add_argument("--download-extra", action="store_true",
                    help="download the snow/cloud/shadow parquet from Zenodo to --reben-extra-metadata if missing")
    a = ap.parse_args(argv)

    meta_path = Path(a.reben_metadata)
    if not meta_path.is_file():
        if not a.download:
            ap.error(f"{meta_path} not found (pass --download to fetch it from Zenodo)")
        _download(REBEN_META_URL, meta_path)
    got = md5_file(meta_path)
    if got != REBEN_META_MD5:
        print(f"WARNING: metadata.parquet md5 {got} != Zenodo record {REBEN_META_MD5} (different version?)", file=sys.stderr)

    if a.reben_extra_metadata and not Path(a.reben_extra_metadata).is_file():
        if not a.download_extra:
            ap.error(f"{a.reben_extra_metadata} not found (pass --download-extra to fetch it from Zenodo)")
        _download(REBEN_EXTRA_URL, Path(a.reben_extra_metadata))
    benge = pd.read_csv(a.benge_meta)
    splits = load_splits(Path(a.splits_dir))
    reben = pd.read_parquet(meta_path, columns=["patch_id", "s2v1_name"])
    extra = pd.read_parquet(a.reben_extra_metadata, columns=["patch_id", "s2v1_name"]) if a.reben_extra_metadata else None
    res = build_exclusion(benge, splits, reben, a.radius_km, tuple(s for s in a.guard.split(",") if s), extra)
    res["reben_metadata_md5"] = got
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res), encoding="utf-8")
    print(json.dumps(res["stats"], indent=2))
    print(f"wrote {out} ({len(res['exclude_patch_ids'])} ids)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
