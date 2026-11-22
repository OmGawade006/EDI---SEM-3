"""Investigate duplicates / hidden leakage in grouped_v1.

(1) exact duplicate images (hash of S1/S2 cache arrays, whole image and per band),
    constant / all-zero / non-finite images, duplicates crossing grouped_v1 splits;
(2) near-duplicates from frozen CROMA features (per modality, L2-normalised), cross-split
    pairs (test-vs-train, val-vs-train) with cosine >= 0.98 / 0.95, geography, date/tile,
    pixel-correlation check of the top pairs;
(3) repeated locations (same tile + patch row/col, and same UTM footprint) and their splits.

Read-only on the dataset and artifacts. Writes ONLY artifacts/reports/duplicates.{json,md}
(plus optional montage PNGs when --viz-dir is given, intended for the scratchpad).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
ART = ROOT / "artifacts"
DATA = Path(r"D:\edi-retrieval\data\ben-ge-8k")
OUT = ART / "reports"
THRESHOLDS = (0.98, 0.95)
RNG = np.random.default_rng(0)
MAX_AGG = 200_000  # aggregate on a random sample of pairs above this many


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jsonable(o):
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return None if not np.isfinite(o) else float(o)
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def qstats(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return None
    q = np.quantile(x, [0, 0.05, 0.25, 0.5, 0.75, 0.95, 1])
    return dict(zip(["min", "p05", "p25", "median", "p75", "p95", "max"], [float(v) for v in q]))


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    return 2 * 6371.0088 * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


# --------------------------------------------------------------------------- metadata
def load_catalog():
    cat = pd.read_parquet(ART / "catalog" / "catalog_v1.parquet").reset_index(drop=True)
    idx = pd.read_parquet(ART / "cache" / "index.parquet").sort_values("row").reset_index(drop=True)
    aligned = bool((idx.patch_id.to_numpy() == cat.patch_id.to_numpy()).all())
    return cat, idx, aligned


def load_s2_json(cat):
    """tile, UTM footprint and zone from the S2 labels_metadata.json (read-only)."""
    tiles, ulx, uly, zone = [], [], [], []
    for pid in cat.patch_id:
        p = DATA / "sentinel-2" / pid / f"{pid}_labels_metadata.json"
        d = json.loads(p.read_text(encoding="utf-8"))
        m = re.search(r"_T(\d{2}[A-Z]{3})_", d["tile_source"])
        tiles.append(m.group(1) if m else d["tile_source"])
        ulx.append(d["coordinates"]["ulx"])
        uly.append(d["coordinates"]["uly"])
        z = re.search(r"UTM zone (\d+)([NS])", d["projection"])
        zone.append(f"{z.group(1)}{z.group(2)}" if z else "?")
    return pd.DataFrame({"tile": tiles, "ulx": ulx, "uly": uly, "zone": zone})


# --------------------------------------------------------------------------- (1) exact
def hash_arrays(n, chunk=200):
    s1 = np.load(ART / "cache" / "s1.npy", mmap_mode="r")
    s2 = np.load(ART / "cache" / "s2.npy", mmap_mode="r")
    H = {"s1_img": [""] * n, "s2_img": [""] * n, "s1_band": [[""] * 2 for _ in range(n)],
         "s2_band": [[""] * 12 for _ in range(n)]}
    F = {k: np.zeros(n, bool) for k in ("s1_nonfinite", "s1_const", "s1_zero", "s2_const", "s2_zero")}
    F["s1_bc"] = np.zeros((n, 2), bool)
    F["s2_bc"] = np.zeros((n, 12), bool)
    F["s1_bz"] = np.zeros((n, 2), bool)
    F["s2_bz"] = np.zeros((n, 12), bool)
    hb = lambda x: hashlib.blake2b(x.tobytes(), digest_size=16).hexdigest()  # noqa: E731
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        c1 = np.ascontiguousarray(s1[a:b])
        c2 = np.ascontiguousarray(s2[a:b])
        F["s1_nonfinite"][a:b] = ~np.isfinite(c1.astype(np.float32)).all(axis=(1, 2, 3))
        f1 = c1.reshape(b - a, 2, -1)
        f2 = c2.reshape(b - a, 12, -1)
        F["s1_bc"][a:b] = f1.max(2) == f1.min(2)
        F["s2_bc"][a:b] = f2.max(2) == f2.min(2)
        F["s1_bz"][a:b] = ~(f1 != 0).any(2)
        F["s2_bz"][a:b] = ~(f2 != 0).any(2)
        g1 = f1.reshape(b - a, -1)
        g2 = f2.reshape(b - a, -1)
        F["s1_const"][a:b] = g1.max(1) == g1.min(1)
        F["s2_const"][a:b] = g2.max(1) == g2.min(1)
        F["s1_zero"][a:b] = F["s1_bz"][a:b].all(1)
        F["s2_zero"][a:b] = F["s2_bz"][a:b].all(1)
        for i in range(b - a):
            r = a + i
            H["s1_img"][r] = hb(c1[i])
            H["s2_img"][r] = hb(c2[i])
            for k in range(2):
                H["s1_band"][r][k] = hb(c1[i, k])
            for k in range(12):
                H["s2_band"][r][k] = hb(c2[i, k])
        if (a // chunk) % 8 == 0:
            log(f"hashed {b}/{n}")
    return H, F


def groups_of(keys, mask=None):
    d = defaultdict(list)
    for i, k in enumerate(keys):
        if mask is None or mask[i]:
            d[k].append(i)
    return [v for v in d.values() if len(v) > 1]


def describe_groups(grs, cat, limit=25):
    n_cross_g = n_cross_o = 0
    out = []
    for g in grs:
        sg = set(cat.split_grouped.iloc[g])
        so = set(cat.split_original.iloc[g])
        n_cross_g += len(sg) > 1
        n_cross_o += len(so) > 1
        if len(out) < limit:
            out.append({"patch_ids": [cat.patch_id.iloc[i] for i in g], "splits_grouped": sorted(sg),
                        "splits_original": sorted(so)})
    return {"n_groups": len(grs), "n_patches_in_groups": int(sum(len(g) for g in grs)),
            "max_group_size": int(max([len(g) for g in grs], default=0)),
            "n_groups_crossing_grouped_v1": int(n_cross_g), "n_groups_crossing_original": int(n_cross_o),
            "examples": out}


def exact_section(cat, valid_s2, valid_s1):
    n = len(cat)
    H, F = hash_arrays(n)
    res = {"n_patches": n, "n_valid_s1": int(valid_s1.sum()), "n_valid_s2": int(valid_s2.sum()),
           "excluded_from_s2_checks": [cat.patch_id.iloc[i] for i in np.where(~valid_s2)[0]]}
    res["quality"] = {
        "s1_images_nonfinite": int(F["s1_nonfinite"].sum()),
        "s1_images_constant": int(F["s1_const"].sum()),
        "s1_images_all_zero": int(F["s1_zero"].sum()),
        "s2_images_constant_valid_rows": int((F["s2_const"] & valid_s2).sum()),
        "s2_images_all_zero_valid_rows": int((F["s2_zero"] & valid_s2).sum()),
        "s2_all_zero_rows_total_incl_missing_B03": int(F["s2_zero"].sum()),
        "s1_band_constant_counts_VV_VH": [int(v) for v in F["s1_bc"].sum(0)],
        "s1_band_all_zero_counts_VV_VH": [int(v) for v in F["s1_bz"].sum(0)],
        "s2_band_constant_counts_valid_rows": [int(v) for v in (F["s2_bc"] & valid_s2[:, None]).sum(0)],
        "s2_band_all_zero_counts_valid_rows": [int(v) for v in (F["s2_bz"] & valid_s2[:, None]).sum(0)],
        "s2_nonfinite": "n/a (uint16)",
    }
    res["s1_image_duplicates"] = describe_groups(groups_of(H["s1_img"], valid_s1 & ~F["s1_const"]), cat)
    res["s2_image_duplicates"] = describe_groups(groups_of(H["s2_img"], valid_s2 & ~F["s2_const"]), cat)
    res["s1_constant_image_collisions"] = describe_groups(groups_of(H["s1_img"], valid_s1 & F["s1_const"]), cat)
    res["s2_constant_image_collisions"] = describe_groups(groups_of(H["s2_img"], valid_s2 & F["s2_const"]), cat)
    S1B = ["VV", "VH"]
    S2B = ["B01", "B02", "B03", "B04", "B05", "B06", "B07", "B08", "B8A", "B09", "B11", "B12"]
    pb = {}
    for k, name in enumerate(S1B):
        keys = [H["s1_band"][i][k] for i in range(n)]
        pb["s1_" + name] = describe_groups(groups_of(keys, valid_s1 & ~F["s1_bc"][:, k]), cat, 5)
    for k, name in enumerate(S2B):
        keys = [H["s2_band"][i][k] for i in range(n)]
        pb["s2_" + name] = describe_groups(groups_of(keys, valid_s2 & ~F["s2_bc"][:, k]), cat, 5)
    res["per_band_duplicates_non_constant_bands"] = pb
    return res


# --------------------------------------------------------------------------- (2) near dup
def l2n(x):
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def jaccard_pairs(Y, a, b):
    A, B = Y[a], Y[b]
    return (A & B).sum(1) / np.maximum((A | B).sum(1), 1)


class Meta:
    def __init__(self, cat, j):
        self.lat = cat.lat.to_numpy()
        self.lon = cat.lon.to_numpy()
        self.d2 = pd.to_datetime(cat.timestamp_s2).dt.strftime("%Y-%m-%d").to_numpy()
        self.d1 = pd.to_datetime(cat.timestamp_s1).dt.strftime("%Y-%m-%d").to_numpy()
        self.tile = j.tile.to_numpy()
        rc = cat.patch_id.str.extract(r"_(\d+)_(\d+)$").astype(int)
        self.r = rc[0].to_numpy()
        self.c = rc[1].to_numpy()
        names = sorted({l for ls in cat.labels_19 for l in ls})
        self.Y = np.zeros((len(cat), len(names)), bool)
        for i, ls in enumerate(cat.labels_19):
            for l in ls:
                self.Y[i, names.index(l)] = True
        self.split = cat.split_grouped.to_numpy()
        self.pid = cat.patch_id.to_numpy()

    def same_rc(self, a, b):
        return (self.tile[a] == self.tile[b]) & (self.r[a] == self.r[b]) & (self.c[a] == self.c[b])

    def pair_agg(self, a, b):
        out = {}
        n = len(a)
        if n == 0:
            return out
        if n > MAX_AGG:
            s = RNG.choice(n, MAX_AGG, replace=False)
            a, b = a[s], b[s]
            out["aggregates_computed_on_random_sample"] = int(MAX_AGG)
        d = haversine_km(self.lat[a], self.lon[a], self.lat[b], self.lon[b])
        out["geo_distance_km"] = qstats(d)
        out["frac_within_1p3km"] = float((d <= 1.3).mean())
        out["frac_within_5km"] = float((d <= 5).mean())
        out["frac_within_50km"] = float((d <= 50).mean())
        out["frac_share_s2_date"] = float((self.d2[a] == self.d2[b]).mean())
        out["frac_share_s1_date"] = float((self.d1[a] == self.d1[b]).mean())
        out["frac_share_tile"] = float((self.tile[a] == self.tile[b]).mean())
        out["frac_share_tile_and_rowcol"] = float(self.same_rc(a, b).mean())
        out["frac_share_tile_and_s2_date"] = float(((self.tile[a] == self.tile[b]) & (self.d2[a] == self.d2[b])).mean())
        out["mean_label19_jaccard"] = float(jaccard_pairs(self.Y, a, b).mean())
        return out


def _corr(x, y):
    x = np.asarray(x, np.float64).ravel()
    y = np.asarray(y, np.float64).ravel()
    return float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else float("nan")


def pix_corr(a, b, s1, s2, valid1, valid2):
    """Pearson correlation of aligned pixels (same 120x120 grid, no shift), averaged over bands."""
    res = {}
    if valid2[a] and valid2[b]:
        res["s2_corr_B02_B03_B04_B08_mean"] = float(np.nanmean([_corr(s2[a, k], s2[b, k]) for k in (1, 2, 3, 7)]))
    if valid1[a] and valid1[b]:
        res["s1_corr_VV_VH_mean"] = float(np.nanmean([_corr(s1[a, k], s1[b, k]) for k in (0, 1)]))
    return res


def top10(X, Xc, idx, M, s1c, s2c, v1, v2, which, montage_key, montage_rows):
    XX = X if which == "cosine" else Xc
    tr = idx["train"]
    cand = []
    for qs in ("test", "val"):
        q = idx[qs]
        S = XX[q] @ XX[tr].T
        mx = S.max(1)
        for i in np.argsort(-mx)[:10]:
            cand.append((float(mx[i]), int(q[i]), int(tr[S[i].argmax()]), qs))
    cand.sort(reverse=True)
    rows = []
    for cs, a, b, qs in cand[:10]:
        e = {"query_split": qs, "query": M.pid[a], "train_match": M.pid[b], which: cs,
             "other_cosine": float((Xc[a] * Xc[b]).sum() if which == "cosine" else (X[a] * X[b]).sum()),
             "geo_km": float(haversine_km(M.lat[a], M.lon[a], M.lat[b], M.lon[b])),
             "same_s2_date": bool(M.d2[a] == M.d2[b]), "same_s1_date": bool(M.d1[a] == M.d1[b]),
             "s2_dates": [M.d2[a], M.d2[b]], "tiles": [M.tile[a], M.tile[b]],
             "same_tile": bool(M.tile[a] == M.tile[b]), "same_tile_rowcol": bool(M.same_rc(a, b)),
             "label19_jaccard": float(jaccard_pairs(M.Y, np.array([a]), np.array([b]))[0])}
        e.update(pix_corr(a, b, s1c, s2c, v1, v2))
        rows.append(e)
        montage_rows.setdefault(montage_key, []).append((a, b))
    return rows


def near_dup_section(cat, j, valid1, valid2, viz_dir):
    M = Meta(cat, j)
    s1c = np.load(ART / "cache" / "s1.npy", mmap_mode="r")
    s2c = np.load(ART / "cache" / "s2.npy", mmap_mode="r")
    feats = {m: np.load(ART / "features" / "croma_base" / f"{m}.npy").astype(np.float32) for m in ("s1", "s2")}
    valid = {"s1": valid1, "s2": valid2}
    both = np.where(valid1 & valid2)[0]
    base = {}
    for m, key in (("s1", "s1_corr_VV_VH_mean"), ("s2", "s2_corr_B02_B03_B04_B08_mean")):
        vals = []
        for _ in range(300):
            a, b = RNG.choice(both, 2, replace=False)
            vals.append(pix_corr(a, b, s1c, s2c, valid1, valid2).get(key, np.nan))
        vals = np.array(vals)
        base[m] = qstats(vals[np.isfinite(vals)])
    out = {"random_pair_pixel_corr_baseline_300": base, "modalities": {}}
    montage_rows = {}
    for m in ("s1", "s2"):
        X = l2n(feats[m])
        ok = valid[m] & (np.linalg.norm(feats[m], axis=1) > 0)
        idx = {s: np.where((M.split == s) & ok)[0] for s in ("train", "val", "test")}
        tr = idx["train"]
        Xc = l2n(X - X[tr].mean(0))  # supplementary: train-mean-centred cosine
        res = {"n_valid": {s: int(len(v)) for s, v in idx.items()}}
        ra, rb = RNG.choice(tr, 20000), RNG.choice(tr, 20000)
        keep = ra != rb
        res["random_train_pair_cosine"] = {"uncentred": qstats((X[ra] * X[rb]).sum(1)[keep]),
                                           "train_mean_centred": qstats((Xc[ra] * Xc[rb]).sum(1)[keep])}
        for variant, XX in (("uncentred", X), ("train_mean_centred", Xc)):
            vres = {}
            for qs in ("test", "val"):
                q = idx[qs]
                S = XX[q] @ XX[tr].T
                mx = S.max(1)
                am = tr[S.argmax(1)]
                qr = {"max_cosine_per_query": qstats(mx),
                      "nearest_train_neighbour_geo_km": qstats(haversine_km(M.lat[q], M.lon[q], M.lat[am], M.lon[am]))}
                for thr in THRESHOLDS:
                    qi, ti = np.where(S >= thr)
                    a, b = q[qi], tr[ti]
                    t = {"n_pairs": int(len(a)), "rate_per_pair": len(a) / (len(q) * len(tr)),
                         "n_query_patches_with_a_match": int(len(set(a.tolist()))),
                         "n_train_patches_matched": int(len(set(b.tolist())))}
                    t.update(M.pair_agg(a, b))
                    qr[f"cos>={thr}"] = t
                vres[f"{qs}_vs_train"] = qr
            tot = len(tr) * (len(tr) - 1) // 2
            wt = {"n_pairs_total": int(tot)}
            for thr in THRESHOLDS:
                cnt = near = 0
                for a0 in range(0, len(tr), 1000):
                    S = XX[tr[a0:a0 + 1000]] @ XX[tr].T
                    ii, jj = np.where(S >= thr)
                    gi, gj = a0 + ii, jj
                    k = gi < gj
                    gi, gj = gi[k], gj[k]
                    cnt += len(gi)
                    if len(gi):
                        s = RNG.choice(len(gi), min(len(gi), 50000), replace=False)
                        d = haversine_km(M.lat[tr[gi[s]]], M.lon[tr[gi[s]]], M.lat[tr[gj[s]]], M.lon[tr[gj[s]]])
                        near += (d <= 1.3).sum() * len(gi) / len(s)
                wt[f"cos>={thr}"] = {"n_pairs": int(cnt), "rate_per_pair": cnt / tot, "approx_n_within_1p3km": int(round(near))}
            vres["within_train_baseline"] = wt
            res[variant] = vres
        res["top10_cross_split_by_cosine"] = top10(X, Xc, idx, M, s1c, s2c, valid1, valid2, "cosine", m, montage_rows)
        res["top10_cross_split_by_centred_cosine"] = top10(X, Xc, idx, M, s1c, s2c, valid1, valid2, "centred_cosine",
                                                           m + "_centred", montage_rows)
        out["modalities"][m] = res
        log("near-dup done for", m)
    if viz_dir:
        try:
            make_montage(montage_rows, s1c, s2c, Path(viz_dir))
        except Exception as ex:  # visualisation is optional
            log("montage failed", ex)
    return out


def make_montage(rows, s1c, s2c, viz_dir):
    from PIL import Image
    viz_dir.mkdir(parents=True, exist_ok=True)

    def rgb(i):
        x = np.asarray(s2c[i][[3, 2, 1]], np.float32).transpose(1, 2, 0)
        return (np.clip(x / 3000.0, 0, 1) ** 0.8 * 255).astype(np.uint8)

    def vv(i):
        x = np.clip((np.asarray(s1c[i][0], np.float32) + 25) / 25, 0, 1)
        return np.repeat((x * 255).astype(np.uint8)[..., None], 3, 2)

    for name, prs in rows.items():
        f = vv if name.startswith("s1") else rgb
        cells = [np.concatenate([f(a), np.full((120, 4, 3), 255, np.uint8), f(b)], 1) for a, b in prs]
        lines = []
        for k in range(0, len(cells), 2):
            pair = cells[k:k + 2]
            if len(pair) == 1:
                pair.append(np.zeros_like(pair[0]))
            lines.append(np.concatenate([pair[0], np.full((120, 12, 3), 128, np.uint8), pair[1]], 1))
            lines.append(np.full((6, lines[-1].shape[1], 3), 128, np.uint8))
        img = Image.fromarray(np.concatenate(lines, 0))
        img.resize((img.width * 2, img.height * 2), Image.NEAREST).save(viz_dir / f"top10_{name}.png")


# --------------------------------------------------------------------------- (3) repeated locations
def location_section(cat, j):
    M = Meta(cat, j)
    n = len(cat)
    res = {}

    def grp(keys, label):
        d = defaultdict(list)
        for i, k in enumerate(keys):
            d[k].append(i)
        gs = [v for v in d.values() if len(v) > 1]
        info = describe_groups(gs, cat, 10)
        dates = [len({M.d2[i] for i in g}) for g in gs]
        info["n_groups_with_gt1_distinct_s2_date"] = int(sum(x > 1 for x in dates))
        info["n_groups_all_same_s2_date"] = int(sum(x == 1 for x in dates))
        info["group_size_hist"] = {int(k): int(v) for k, v in zip(*np.unique([len(g) for g in gs], return_counts=True))} if gs else {}
        info["all_groups_within_one_grouped_split"] = info["n_groups_crossing_grouped_v1"] == 0
        spread = []
        for g in gs:
            g = np.array(g)
            spread.append(float(haversine_km(M.lat[g[0]], M.lon[g[0]], M.lat[g], M.lon[g]).max()))
        info["max_geo_spread_within_group_km"] = qstats(spread)
        res[label] = info

    grp([(M.tile[i], M.r[i], M.c[i]) for i in range(n)], "same_tile_and_patch_rowcol")
    grp([(j.zone[i], int(j.ulx[i]), int(j.uly[i])) for i in range(n)], "same_utm_zone_and_footprint_ulx_uly")
    grp([(M.tile[i], M.r[i], M.c[i], M.d2[i]) for i in range(n)], "same_tile_rowcol_and_s2_date")
    over = {"pairs_overlapping_total": 0, "pairs_overlapping_cross_grouped": 0, "pairs_overlapping_cross_original": 0,
            "pairs_touching_or_overlapping_cross_grouped": 0}
    ex = []
    ulx, uly = j.ulx.to_numpy().astype(float), j.uly.to_numpy().astype(float)
    sg, so = M.split, cat.split_original.to_numpy()
    for z in sorted(set(j.zone)):
        ix = np.where(j.zone.to_numpy() == z)[0]
        for a0 in range(0, len(ix), 500):
            blk = ix[a0:a0 + 500]
            dx = np.abs(ulx[blk][:, None] - ulx[ix][None, :])
            dy = np.abs(uly[blk][:, None] - uly[ix][None, :])
            for key, cond in (("ov", (dx < 1200) & (dy < 1200)), ("tc", (dx <= 1200) & (dy <= 1200))):
                ii, jj = np.where(cond)
                gi, gj = blk[ii], ix[jj]
                k = gi < gj
                gi, gj = gi[k], gj[k]
                if key == "ov":
                    over["pairs_overlapping_total"] += len(gi)
                    cg = sg[gi] != sg[gj]
                    over["pairs_overlapping_cross_grouped"] += int(cg.sum())
                    over["pairs_overlapping_cross_original"] += int((so[gi] != so[gj]).sum())
                    for p, q in zip(gi[cg][:5], gj[cg][:5]):
                        if len(ex) < 10:
                            ex.append([M.pid[p], M.pid[q], sg[p], sg[q]])
                else:
                    over["pairs_touching_or_overlapping_cross_grouped"] += int((sg[gi] != sg[gj]).sum())
    over["examples_cross_grouped"] = ex
    res["footprint_overlap"] = over
    return res


def split_geometry_section(cat):
    from scipy.spatial import cKDTree
    lat, lon = np.radians(cat.lat.to_numpy()), np.radians(cat.lon.to_numpy())
    xyz = np.c_[np.cos(lat) * np.cos(lon), np.cos(lat) * np.sin(lon), np.sin(lat)]
    out = {}
    for col in ("split_grouped", "split_original"):
        sp = cat[col].to_numpy()
        r = {}
        for a, b in (("val", "train"), ("test", "train"), ("test", "val")):
            ia, ib = np.where(sp == a)[0], np.where(sp == b)[0]
            d, _ = cKDTree(xyz[ib]).query(xyz[ia])
            km = 2 * 6371.0088 * np.arcsin(np.clip(d / 2, 0, 1))
            r[f"{a}_to_nearest_{b}_km"] = qstats(km)
            r[f"n_{a}_within_1.3km_of_{b}"] = int((km <= 1.3).sum())
            r[f"n_{a}_within_3km_of_{b}"] = int((km <= 3).sum())
        out[col] = r
    return out


# --------------------------------------------------------------------------- report
def to_md(R):
    L = ["# Duplicates / leakage investigation (grouped_v1)", "",
         f"Generated by scripts/investigate_duplicates.py; runtime {R['runtime_s']:.0f}s; full data (N={R['n']}). "
         "Full numbers in duplicates.json.", ""]
    e = R["exact"]
    L += ["## 1. Exact duplicates", "", f"- cache index aligned with catalog: {R['cache_catalog_aligned']}",
          f"- valid S1 {e['n_valid_s1']}, valid S2 {e['n_valid_s2']}; excluded from S2 checks: {e['excluded_from_s2_checks']}",
          f"- quality: `{json.dumps(e['quality'])}`"]
    for k in ("s1_image_duplicates", "s2_image_duplicates", "s1_constant_image_collisions", "s2_constant_image_collisions"):
        v = e[k]
        L.append(f"- {k}: groups={v['n_groups']}, patches={v['n_patches_in_groups']}, max size={v['max_group_size']}, "
                 f"crossing grouped_v1={v['n_groups_crossing_grouped_v1']}, crossing original={v['n_groups_crossing_original']}")
    L.append("- per-band duplicate groups (non-constant bands): groups / crossing grouped_v1: " + "; ".join(
        f"{k} {v['n_groups']}/{v['n_groups_crossing_grouped_v1']}" for k, v in e["per_band_duplicates_non_constant_bands"].items()))
    L += ["", "## 2. Near-duplicates (frozen CROMA, cross-split)", ""]
    nd = R["near_duplicates"]
    L.append("- random-pair pixel corr baseline (median/p95): " + json.dumps(
        {m: [round(v["median"], 3), round(v["p95"], 3)] for m, v in nd["random_pair_pixel_corr_baseline_300"].items()}))
    for m, r in nd["modalities"].items():
        L.append(f"### {m}")
        L.append(f"- random train-pair cosine: `{json.dumps(r['random_train_pair_cosine'])}`")
        for variant in ("uncentred", "train_mean_centred"):
            for qs in ("test_vs_train", "val_vs_train"):
                v = r[variant][qs]
                L.append(f"- [{variant}] {qs}: max-cos/query median {v['max_cosine_per_query']['median']:.4f} "
                         f"(p95 {v['max_cosine_per_query']['p95']:.4f}); " + "; ".join(
                             f">={t}: {v[f'cos>={t}']['n_pairs']} pairs / {v[f'cos>={t}']['n_query_patches_with_a_match']} queries"
                             for t in THRESHOLDS))
            wt = r[variant]["within_train_baseline"]
            L.append(f"- [{variant}] within-train rate/pair: " + "; ".join(
                f">={t}: {wt[f'cos>={t}']['rate_per_pair']:.2e}" for t in THRESHOLDS))
        L.append("- top10 by cosine: `" + json.dumps(r["top10_cross_split_by_cosine"]) + "`")
    L += ["", "## 3. Repeated locations", ""]
    for k, v in R["locations"].items():
        L.append(f"- {k}: `{json.dumps({kk: vv for kk, vv in v.items() if kk not in ('examples',)})}`")
    L += ["", "## Split geometry", "", "`" + json.dumps(R["split_geometry"]) + "`", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--viz-dir", default=None, help="optional dir for montage PNGs (use the scratchpad)")
    args = ap.parse_args()
    t0 = time.time()
    cat, idx, aligned = load_catalog()
    n = len(cat)
    log("catalog", n, "aligned", aligned)
    if not aligned:
        sys.exit("cache index rows not aligned with catalog order; aborting")
    f1 = np.load(ART / "features" / "croma_base" / "valid_s1.npy")
    f2 = np.load(ART / "features" / "croma_base" / "valid_s2.npy")
    done = (idx.status == "done").to_numpy()
    s1ok = idx.status.isin(["done", "s1_only_missing_B03"]).to_numpy()
    j = load_s2_json(cat)
    log("json meta loaded")
    R = {"n": n, "cache_catalog_aligned": aligned, "thresholds": THRESHOLDS,
         "feature_valid_counts": {"s1": int(f1.sum()), "s2": int(f2.sum())}}
    R["exact"] = exact_section(cat, done, s1ok)
    log("exact done")
    R["near_duplicates"] = near_dup_section(cat, j, s1ok & f1, done & f2, args.viz_dir)
    R["locations"] = location_section(cat, j)
    R["split_geometry"] = split_geometry_section(cat)
    R["runtime_s"] = time.time() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "duplicates.json").write_text(json.dumps(R, indent=2, default=jsonable), encoding="utf-8")
    (OUT / "duplicates.md").write_text(to_md(R), encoding="utf-8")
    log("written", OUT / "duplicates.json")


if __name__ == "__main__":
    main()
