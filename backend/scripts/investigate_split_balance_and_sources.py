"""Investigation: split balance (original vs grouped_v1), WorldCover offsets, ERA5 sanity.

Read-only on the dataset. Writes only backend/artifacts/reports/split_balance_and_sources.{json,md}.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from scipy import stats

ROOT = Path(r"D:\edi-retrieval")
DS = ROOT / "data" / "ben-ge-8k"
ART = ROOT / "backend" / "artifacts"
OUT = ART / "reports"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)

cat = pd.read_parquet(ART / "catalog" / "catalog_v1.parquet")
meta = pd.read_csv(DS / "ben-ge-8k_meta.csv")
assert len(cat) == 8000 and cat.patch_id.is_unique
cat = cat.merge(meta[["patch_id"]], on="patch_id")
cat["ts2"] = pd.to_datetime(cat.timestamp_s2)
cat["ts1"] = pd.to_datetime(cat.timestamp_s1)
cat["month"] = cat.ts2.dt.month
cat["season"] = cat.month.map(lambda m: {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
                                          6: "summer", 7: "summer", 8: "summer"}.get(m, "autumn"))
cat["gap_h"] = (cat.ts1 - cat.ts2).dt.total_seconds() / 3600.0
cat["gap_abs_d"] = cat.gap_h.abs() / 24.0
cat["region"] = (np.floor(cat.lon / 10).astype(int) * 10).astype(str) + "E_" + (np.floor(cat.lat / 5).astype(int) * 5).astype(str) + "N"
gap_bins = [-1, 1, 2, 3, 6, 12, 1e9]
gap_labels = ["<1d", "1-2d", "2-3d", "3-6d", "6-12d", ">=12d"]
cat["gap_bin"] = pd.cut(cat.gap_abs_d, [0 - 1e-9, 1, 2, 3, 6, 12, 1e9], labels=gap_labels, right=False).astype(str)

R = {"n": len(cat)}

# ---------------------------------------------------------------- (1) splits
def tv(p, q):
    return 0.5 * float(np.abs(p - q).sum())


def cat_compare(values_a, values_b, levels):
    ca = np.array([(values_a == l).sum() for l in levels], float)
    cb = np.array([(values_b == l).sum() for l in levels], float)
    keep = (ca + cb) > 0
    ca, cb = ca[keep], cb[keep]
    tvd = tv(ca / ca.sum(), cb / cb.sum())
    table = np.vstack([ca, cb])
    chi2, p, dof, exp = stats.chi2_contingency(table)
    low_exp = float((exp < 5).mean())
    # null TV: random reassignment of the pooled sample into the same sizes
    pooled = np.concatenate([values_a, values_b])
    na = len(values_a)
    lv = np.array(levels)[keep]
    null = []
    for _ in range(300):
        s = rng.permutation(pooled)
        a, b = s[:na], s[na:]
        pa = np.array([(a == l).sum() for l in lv], float); pb = np.array([(b == l).sum() for l in lv], float)
        null.append(tv(pa / pa.sum(), pb / pb.sum()))
    # Monte-Carlo p for chi2 too robust vs sparse cells: use TV null p
    p_tv = float((1 + (np.array(null) >= tvd).sum()) / (1 + len(null)))
    # Cramer's V
    n = table.sum()
    v = math.sqrt(chi2 / (n * (min(table.shape) - 1))) if n else float("nan")
    return {"tv": tvd, "tv_null_mean": float(np.mean(null)), "tv_null_p95": float(np.percentile(null, 95)),
            "tv_perm_p": p_tv, "chi2": float(chi2), "dof": int(dof), "p": float(p), "cramers_v": v,
            "frac_cells_expected_lt5": low_exp, "n_levels": int(keep.sum())}


all19 = sorted({c for ls in cat.labels_19 for c in ls})
# patch-level label membership matrix
M19 = np.array([[c in set(ls) for c in all19] for ls in cat.labels_19], bool)
cat_idx = {c: i for i, c in enumerate(all19)}


def label_compare(mask_a, mask_b):
    A, B = M19[mask_a], M19[mask_b]
    pa, pb = A.mean(0), B.mean(0)
    # occurrence-distribution TV (normalised label occurrences)
    oa, ob = A.sum(0).astype(float), B.sum(0).astype(float)
    tvd = tv(oa / oa.sum(), ob / ob.sum())
    # per-class 2x2 chi2 (with Fisher for small)
    rows = []
    for i, c in enumerate(all19):
        t = np.array([[A[:, i].sum(), (~A[:, i]).sum()], [B[:, i].sum(), (~B[:, i]).sum()]])
        _, pf = stats.fisher_exact(t)
        rows.append({"class": c, "a_count": int(t[0, 0]), "b_count": int(t[1, 0]), "a_share": float(pa[i]),
                     "b_share": float(pb[i]), "abs_diff_pp": float(abs(pa[i] - pb[i]) * 100), "fisher_p": float(pf)})
    # null for occurrence TV
    pooled = M19[mask_a | mask_b]
    na = int(mask_a.sum())
    null = []
    for _ in range(300):
        idx = rng.permutation(len(pooled))
        a, b = pooled[idx[:na]], pooled[idx[na:]]
        x, y = a.sum(0).astype(float), b.sum(0).astype(float)
        null.append(tv(x / x.sum(), y / y.sum()))
    # Bonferroni count
    nsig = sum(r["fisher_p"] < 0.05 / len(all19) for r in rows)
    return {"occurrence_tv": tvd, "tv_null_mean": float(np.mean(null)), "tv_null_p95": float(np.percentile(null, 95)),
            "tv_perm_p": float((1 + (np.array(null) >= tvd).sum()) / (1 + len(null))),
            "max_abs_diff_pp": max(r["abs_diff_pp"] for r in rows), "n_classes_bonferroni_sig": int(nsig),
            "per_class": rows}


splits_res = {}
for sname in ["split_original", "split_grouped"]:
    s = cat[sname]
    res = {"sizes": s.value_counts().to_dict()}
    # distributions
    dist = {}
    # labels
    lab = {}
    for sp in ["train", "val", "test"]:
        m = (s == sp).values
        lab[sp] = {"n": int(m.sum()), "counts": {c: int(M19[m, cat_idx[c]].sum()) for c in all19},
                   "share": {c: float(M19[m, cat_idx[c]].mean()) for c in all19},
                   "mean_labels_per_patch": float(M19[m].sum(1).mean())}
    dist["labels_19"] = lab
    attrs = {
        "climatezone": sorted(cat.climatezone.unique()),
        "season": ["winter", "spring", "summer", "autumn"],
        "region": sorted(cat.region.unique()),
        "s1s2_gap_bin": gap_labels,
    }
    col = {"climatezone": "climatezone", "season": "season", "region": "region", "s1s2_gap_bin": "gap_bin"}
    for a, lv in attrs.items():
        dist[a] = {}
        for sp in ["train", "val", "test"]:
            v = cat.loc[s == sp, col[a]]
            vc = v.value_counts()
            dist[a][sp] = {"counts": {str(l): int(vc.get(l, 0)) for l in lv if vc.get(l, 0) > 0},
                           "share": {str(l): float(vc.get(l, 0) / len(v)) for l in lv if vc.get(l, 0) > 0}}
    dist["gap_abs_days"] = {sp: {k: float(v) for k, v in cat.loc[s == sp, "gap_abs_d"].describe(percentiles=[.05, .5, .95]).items()}
                            for sp in ["train", "val", "test"]}
    res["distributions"] = dist
    comp = {}
    for pair in [("train", "test"), ("train", "val")]:
        ma, mb = (s == pair[0]).values, (s == pair[1]).values
        c = {"labels_19": label_compare(ma, mb)}
        for a, lv in attrs.items():
            c[a] = cat_compare(cat.loc[ma, col[a]].values, cat.loc[mb, col[a]].values, lv)
        ks = stats.ks_2samp(cat.loc[ma, "gap_abs_d"], cat.loc[mb, "gap_abs_d"])
        c["gap_abs_days_ks"] = {"stat": float(ks.statistic), "p": float(ks.pvalue)}
        comp[f"{pair[0]}_vs_{pair[1]}"] = c
    res["comparison"] = comp
    low = {sp: sorted([(c, int(M19[(s == sp).values, cat_idx[c]].sum())) for c in all19
                       if M19[(s == sp).values, cat_idx[c]].sum() < 20], key=lambda x: x[1]) for sp in ["val", "test"]}
    res["classes_lt20"] = {sp: [{"class": c, "n": n} for c, n in v] for sp, v in low.items()}
    splits_res[sname] = res
R["splits"] = splits_res
R["overall_label_counts"] = {c: int(M19[:, cat_idx[c]].sum()) for c in all19}
R["overall_gap_abs_days"] = {k: float(v) for k, v in cat.gap_abs_d.describe(percentiles=[.05, .5, .95, .99]).items()}
R["gap_signed_hours"] = {"s1_before_s2_frac": float((cat.gap_h < 0).mean()), "median_h": float(cat.gap_h.median())}

# ---------------------------------------------------------------- (2) WorldCover
def geo(path):
    with tifffile.TiffFile(path) as t:
        pg = t.pages[0]
        tg = pg.tags
        sc = tg["ModelPixelScaleTag"].value
        tp = tg["ModelTiepointTag"].value
        gk = tg["GeoKeyDirectoryTag"].value
        epsg = None
        for i in range(4, len(gk), 4):
            if gk[i] == 3072:
                epsg = gk[i + 3]
        h, w = pg.shape[:2]
        return dict(ulx=tp[3], uly=tp[4], sx=sc[0], sy=sc[1], w=w, h=h, epsg=epsg)


rows = []
miss = []
for r in cat.itertuples():
    pwc = DS / "esaworldcover" / f"{r.patch_id}_esaworldcover.tif"
    ps2 = DS / "sentinel-2" / r.patch_id / f"{r.patch_id}_B02.tif"
    try:
        a, b = geo(pwc), geo(ps2)
    except Exception as e:  # noqa
        miss.append((r.patch_id, repr(e)[:100]))
        continue
    cxw, cyw = a["ulx"] + a["sx"] * a["w"] / 2, a["uly"] - a["sy"] * a["h"] / 2
    cxs, cys = b["ulx"] + b["sx"] * b["w"] / 2, b["uly"] - b["sy"] * b["h"] / 2
    ox = max(0, min(a["ulx"] + a["sx"] * a["w"], b["ulx"] + b["sx"] * b["w"]) - max(a["ulx"], b["ulx"]))
    oy = max(0, min(a["uly"], b["uly"]) - max(a["uly"] - a["sy"] * a["h"], b["uly"] - b["sy"] * b["h"]))
    rows.append(dict(patch_id=r.patch_id, dx=cxw - cxs, dy=cyw - cys, epsg_wc=a["epsg"], epsg_s2=b["epsg"],
                     sx_wc=a["sx"], sy_wc=a["sy"], w_wc=a["w"], h_wc=a["h"], sx_s2=b["sx"], w_s2=b["w"],
                     overlap_frac=(ox * oy) / (b["sx"] * b["w"] * b["sy"] * b["h"]), ulx_s2=b["ulx"], uly_s2=b["uly"]))
wc = pd.DataFrame(rows)
wc["off"] = np.hypot(wc.dx, wc.dy)
# S2 tile / scene from labels_metadata (tile_source) and patch id
tiles = {}
for pid in wc.patch_id:
    jp = DS / "sentinel-2" / pid / f"{pid}_labels_metadata.json"
    try:
        j = json.loads(jp.read_text(encoding="utf-8"))
        m = re.search(r"_T(\d\d[A-Z]{3})_", j.get("tile_source", ""))
        tiles[pid] = (m.group(1) if m else None, j.get("acquisition_date"), j["coordinates"]["ulx"], j["coordinates"]["uly"])
    except Exception:
        tiles[pid] = (None, None, None, None)
wc["tile"] = wc.patch_id.map(lambda p: tiles[p][0])
wc["acq_date"] = wc.patch_id.map(lambda p: tiles[p][1])
wc["json_ulx"] = wc.patch_id.map(lambda p: tiles[p][2])
wc["json_uly"] = wc.patch_id.map(lambda p: tiles[p][3])
wc["scene"] = wc.patch_id.str.extract(r"^(S2[AB]_MSIL2A_\d{8}T\d{5,6})")[0]
ij = wc.patch_id.str.extract(r"_(\d+)_(\d+)$").astype(int)
wc["pi"], wc["pj"] = ij[0], ij[1]
wc["tile_date"] = wc.tile.astype(str) + "|" + wc.acq_date.astype(str)

ang = np.arctan2(wc.dy, wc.dx)
C, S = np.cos(ang).mean(), np.sin(ang).mean()
Rbar = math.hypot(C, S)
n = len(wc)
Z = n * Rbar ** 2
rayleigh_p = math.exp(math.sqrt(1 + 4 * n + 4 * (n ** 2 - (n * Rbar) ** 2)) - (1 + 2 * n))
def pct(x, q): return float(np.percentile(x, q))

def group_const(g):
    sd = wc.groupby(g)[["dx", "dy"]].agg(["std", "count", "mean"])
    multi = sd[sd[("dx", "count")] >= 2]
    return {"n_groups": int(len(sd)), "n_groups_ge2": int(len(multi)),
            "median_within_std_dx_m": float(multi[("dx", "std")].median()) if len(multi) else None,
            "median_within_std_dy_m": float(multi[("dy", "std")].median()) if len(multi) else None,
            "max_within_std_dx_m": float(multi[("dx", "std")].max()) if len(multi) else None,
            "max_within_std_dy_m": float(multi[("dy", "std")].max()) if len(multi) else None,
            "frac_groups_ge2_with_std_lt_1m": float(((multi[("dx", "std")] < 1) & (multi[("dy", "std")] < 1)).mean()) if len(multi) else None,
            "between_group_std_of_mean_dx": float(sd[("dx", "mean")].std()), "between_group_std_of_mean_dy": float(sd[("dy", "mean")].std())}

# variance decomposition: share of total variance explained by group means
def r2(g):
    out = {}
    for c in ["dx", "dy"]:
        gm = wc.groupby(g)[c].transform("mean")
        out[c] = float(1 - ((wc[c] - gm) ** 2).sum() / ((wc[c] - wc[c].mean()) ** 2).sum())
    return out

# offset vs in-tile position
corr = {"corr_dx_pi": float(np.corrcoef(wc.dx, wc.pi)[0, 1]), "corr_dx_pj": float(np.corrcoef(wc.dx, wc.pj)[0, 1]),
        "corr_dy_pi": float(np.corrcoef(wc.dy, wc.pi)[0, 1]), "corr_dy_pj": float(np.corrcoef(wc.dy, wc.pj)[0, 1]),
        "corr_off_lat": float(np.corrcoef(wc.off, cat.set_index("patch_id").loc[wc.patch_id, "lat"].values)[0, 1])}
wc["ulx_diff_json_m"] = wc.ulx_s2 - wc.json_ulx
wc["uly_diff_json_m"] = wc.uly_s2 - wc.json_uly

R["worldcover"] = {
    "n_read": int(n), "n_failed": len(miss), "failed_examples": miss[:5],
    "epsg_wc_counts": wc.epsg_wc.value_counts().to_dict(), "epsg_s2_counts": wc.epsg_s2.value_counts().to_dict(),
    "epsg_mismatch_n": int((wc.epsg_wc != wc.epsg_s2).sum()),
    "wc_pixel_size_m": {"min": float(wc.sx_wc.min()), "max": float(wc.sx_wc.max()), "unique_n": int(wc.sx_wc.round(6).nunique())},
    "wc_shape_counts": (wc.h_wc.astype(str) + "x" + wc.w_wc.astype(str)).value_counts().to_dict(),
    "s2_b02_pixel_size_m": float(wc.sx_s2.iloc[0]),
    "s2_b02_ul_matches_labels_json_n": int(((wc.ulx_diff_json_m.abs() < 1e-6) & (wc.uly_diff_json_m.abs() < 1e-6)).sum()),
    "offset_m": {"median": float(wc.off.median()), "mean": float(wc.off.mean()), "p5": pct(wc.off, 5), "p25": pct(wc.off, 25),
                 "p75": pct(wc.off, 75), "p95": pct(wc.off, 95), "max": float(wc.off.max()), "min": float(wc.off.min())},
    "frac_offset_lt_10m": float((wc.off < 10).mean()), "frac_offset_lt_30m": float((wc.off < 30).mean()),
    "frac_offset_lt_100m": float((wc.off < 100).mean()), "frac_offset_gt_1000m": float((wc.off > 1000).mean()),
    "dx_m": {"mean": float(wc.dx.mean()), "std": float(wc.dx.std()), "median": float(wc.dx.median()), "min": float(wc.dx.min()), "max": float(wc.dx.max())},
    "dy_m": {"mean": float(wc.dy.mean()), "std": float(wc.dy.std()), "median": float(wc.dy.median()), "min": float(wc.dy.min()), "max": float(wc.dy.max())},
    "direction": {"circular_mean_deg_ccw_from_east": float(math.degrees(math.atan2(S, C))), "mean_resultant_length_R": float(Rbar),
                  "rayleigh_p": float(rayleigh_p), "frac_dx_neg": float((wc.dx < 0).mean()), "frac_dy_pos": float((wc.dy > 0).mean()),
                  "quadrant_NW_frac": float(((wc.dx < 0) & (wc.dy > 0)).mean())},
    "overlap": {"frac_any_overlap": float((wc.overlap_frac > 0).mean()), "n_any_overlap": int((wc.overlap_frac > 0).sum()),
                "mean_overlap_area_frac": float(wc.overlap_frac.mean()), "median_overlap_area_frac": float(wc.overlap_frac.median()),
                "frac_overlap_ge_50pct": float((wc.overlap_frac >= 0.5).mean()), "frac_overlap_ge_99pct": float((wc.overlap_frac >= 0.99).mean())},
    "constant_per_group": {"by_tile_date": group_const("tile_date"), "by_tile": group_const("tile"), "by_scene_patchid_datetime": group_const("scene"),
                           "variance_explained_R2_tile_date": r2("tile_date"), "variance_explained_R2_tile": r2("tile"), "variance_explained_R2_scene": r2("scene")},
    "offset_vs_position_corr": corr,
    "n_distinct_offset_vectors_rounded_1m": int(wc[["dx", "dy"]].round(0).drop_duplicates().shape[0]),
    "offset_by_tile_top": wc.groupby("tile").agg(n=("off", "size"), dx=("dx", "median"), dy=("dy", "median"), off_med=("off", "median"), off_std=("off", "std")).sort_values("n", ascending=False).head(8).round(2).reset_index().to_dict("records"),
}
# dependency on in-tile pixel index (ij): linear fit residual
for c in ["dx", "dy"]:
    A = np.c_[np.ones(n), wc.pi, wc.pj]
    coef, *_ = np.linalg.lstsq(A, wc[c].values, rcond=None)
    res = wc[c].values - A @ coef
    R["worldcover"][f"linear_fit_{c}_on_ij"] = {"coef_const_i_j": [float(x) for x in coef], "resid_std_m": float(res.std()), "total_std_m": float(wc[c].std())}
wc_out = wc[["patch_id", "dx", "dy", "off", "overlap_frac", "tile"]]

# ---------------------------------------------------------------- (3) ERA5
era = pd.read_csv(DS / "ben-ge-8k_era-5.csv")
E = {"n_rows": len(era), "patch_id_unique": bool(era.patch_id.is_unique), "ids_match_meta_set": bool(set(era.patch_id) == set(meta.patch_id)),
     "ids_same_order_as_meta": bool((era.patch_id.values == meta.patch_id.values).all()),
     "s1_ids_match_meta": bool((era.set_index("patch_id").loc[meta.patch_id, "patch_id_s1"].values == meta.patch_id_s1.values).all()),
     "n_nan_total": int(era.isna().sum().sum()), "nan_by_col": {k: int(v) for k, v in era.isna().sum().items() if v}}
e = era.set_index("patch_id").loc[cat.patch_id].reset_index()
num = [c for c in era.columns if c not in ("patch_id", "patch_id_s1")]
E["atmpressure_level_values"] = e.atmpressure_level.value_counts().to_dict()
E["stats"] = {c: {k: float(v) for k, v in e[c].describe(percentiles=[.001, .01, .5, .99, .999]).items()} for c in num}
E["units"] = {
    "temperature_K_all_in_200_330": bool(e[["temperature_s2", "temperature_s1"]].apply(lambda s: s.between(200, 330)).all().all()),
    "n_temp_outside_230_320K": int((~e[["temperature_s2", "temperature_s1"]].apply(lambda s: s.between(230, 320))).any(axis=1).sum()),
    "relhumidity_within_0_100": bool(e[["relhumidity_s2", "relhumidity_s1"]].apply(lambda s: s.between(0, 100)).all().all()),
    "n_rh_gt_100": int((e[["relhumidity_s2", "relhumidity_s1"]] > 100).any(axis=1).sum()), "n_rh_lt_0": int((e[["relhumidity_s2", "relhumidity_s1"]] < 0).any(axis=1).sum()),
    "max_abs_wind_component_ms": float(e[["wind-u_s2", "wind-u_s1", "wind-v_s2", "wind-v_s1"]].abs().max().max()),
    "n_wind_speed_gt_30": int((np.hypot(e["wind-u_s2"], e["wind-v_s2"]) > 30).sum() + (np.hypot(e["wind-u_s1"], e["wind-v_s1"]) > 30).sum()),
    "n_exact_zero_wind_rows": int(((e[["wind-u_s2", "wind-v_s2"]] == 0).all(axis=1)).sum()),
    "temperature_mean_looks_celsius": bool(e.temperature_s2.mean() < 100),
}
# outliers (IQR 3x) per column
out = {}
for c in num:
    q1, q3 = e[c].quantile([.25, .75]); i = q3 - q1
    out[c] = int(((e[c] < q1 - 3 * i) | (e[c] > q3 + 3 * i)).sum())
E["iqr3_outliers"] = out
# Time consistency: S1 vs S2 differences vs gap
e["dT"] = e.temperature_s1 - e.temperature_s2
e["dU"] = e["wind-u_s1"] - e["wind-u_s2"]
e["dV"] = e["wind-v_s1"] - e["wind-v_s2"]
e["dRH"] = e.relhumidity_s1 - e.relhumidity_s2
e["gap_h"] = cat.gap_h.values
e["gap_abs_d"] = cat.gap_abs_d.values
e["same_instant"] = cat.gap_abs_d.values < 1 / 24
e["month"] = cat.month.values
e["lat"] = cat.lat.values
E["time_consistency"] = {
    "n_gap_lt_1h": int((e.gap_abs_d < 1 / 24).sum()), "n_gap_lt_6h": int((e.gap_abs_d < .25).sum()), "n_gap_lt_1d": int((e.gap_abs_d < 1).sum()),
    "n_identical_s1_s2_temperature": int((e.dT == 0).sum()), "n_identical_s1_s2_all_vars": int((e[["dT", "dU", "dV", "dRH"]] == 0).all(axis=1).sum()),
    "abs_dT_K_by_gap_bin": {b: {"n": int(m.sum()), "median": float(e.loc[m, "dT"].abs().median()), "p95": float(e.loc[m, "dT"].abs().quantile(.95)),
                                "mean_signed": float(e.loc[m, "dT"].mean())} for b in gap_labels for m in [(cat.gap_bin == b).values] if m.sum()},
    "abs_dRH_by_gap_bin": {b: float(e.loc[m, "dRH"].abs().median()) for b in gap_labels for m in [(cat.gap_bin == b).values] if m.sum()},
    "spearman_absdT_vs_gap": float(stats.spearmanr(e.dT.abs(), e.gap_abs_d)[0]),
    "spearman_absdRH_vs_gap": float(stats.spearmanr(e.dRH.abs(), e.gap_abs_d)[0]),
    "corr_T_s1_s2": float(e[["temperature_s1", "temperature_s2"]].corr().iloc[0, 1]),
    "corr_RH_s1_s2": float(e[["relhumidity_s1", "relhumidity_s2"]].corr().iloc[0, 1]),
    "corr_U_s1_s2": float(e[["wind-u_s1", "wind-u_s2"]].corr().iloc[0, 1]), "corr_V_s1_s2": float(e[["wind-v_s1", "wind-v_s2"]].corr().iloc[0, 1]),
    "corr_dT_vs_signed_gap_h": float(np.corrcoef(e.dT, e.gap_h)[0, 1]),
    "n_abs_dT_gt_15K": int((e.dT.abs() > 15).sum()),
}
# S1 acquisition hour -> diurnal check: S1 dawn/dusk passes; S2 ~10-11h UTC
e["h1"] = cat.ts1.dt.hour.values; e["h2"] = cat.ts2.dt.hour.values
E["acq_hour_utc"] = {"s2_hour_median": float(e.h2.median()), "s2_hour_min": int(e.h2.min()), "s2_hour_max": int(e.h2.max()),
                     "s1_hour_counts": {int(k): int(v) for k, v in e.h1.value_counts().sort_index().items()}}
# Physical plausibility: T vs latitude and season
nh = e.lat > 0
E["physical"] = {
    "corr_T_s2_vs_lat": float(np.corrcoef(e.temperature_s2, e.lat)[0, 1]),
    "mean_T_s2_by_season": {s: float(e.loc[(cat.season == s).values, "temperature_s2"].mean()) for s in ["winter", "spring", "summer", "autumn"]},
    "mean_RH_s2_by_season": {s: float(e.loc[(cat.season == s).values, "relhumidity_s2"].mean()) for s in ["winter", "spring", "summer", "autumn"]},
    "mean_T_s2_summer_minus_winter_K": float(e.loc[(cat.season == "summer").values, "temperature_s2"].mean() - e.loc[(cat.season == "winter").values, "temperature_s2"].mean()),
    "n_lat_gt_0": int(nh.sum()),
}
# anomaly of T vs lat+month climatology fit (residual outliers)
X = np.c_[np.ones(len(e)), e.lat, np.cos(2 * np.pi * e.month / 12), np.sin(2 * np.pi * e.month / 12)]
coef, *_ = np.linalg.lstsq(X, e.temperature_s2.values, rcond=None)
resid = e.temperature_s2.values - X @ coef
E["physical"]["T_s2_climatology_fit_resid_std_K"] = float(resid.std())
E["physical"]["n_resid_gt_4std"] = int((np.abs(resid) > 4 * resid.std()).sum())
E["physical"]["R2_T_s2_lat_month"] = float(1 - resid.var() / e.temperature_s2.var())
idx = np.argsort(-np.abs(resid))[:5]
E["physical"]["top_resid_examples"] = [{"patch_id": e.patch_id[i], "T_s2": float(e.temperature_s2[i]), "resid": float(resid[i]), "lat": float(e.lat[i]), "month": int(e.month[i])} for i in idx]
# S1 vs S2 dups
E["time_consistency"]["extreme_dT_examples"] = [{"patch_id": e.patch_id[i], "dT": float(e.dT[i]), "gap_h": float(e.gap_h[i])} for i in np.argsort(-e.dT.abs().values)[:5]]
# duplicate rows (same ERA5 values for many patches => grid cell)
E["n_unique_T_s2"] = int(e.temperature_s2.nunique())
R["era5"] = E
R["tool_versions"] = {"tifffile": tifffile.__version__, "numpy": np.__version__, "pandas": pd.__version__}

(OUT / "split_balance_and_sources.json").write_text(json.dumps(R, indent=1, default=float), encoding="utf-8")

# ---------------------------------------------------------------- markdown
def f(x, d=3):
    return f"{x:.{d}f}" if isinstance(x, (int, float)) and x is not None else str(x)

L = ["# split_balance_and_sources", "", "Generated by scripts/investigate_split_balance_and_sources.py on all 8000 patches. Full numbers in the JSON.", ""]
L += ["## 1. Splits: train vs test distance", "", "| split | attribute | TV(train,test) | null mean TV | null p95 | perm p | chi2 p | Cramer V |", "|---|---|---|---|---|---|---|---|"]
for sname in ["split_original", "split_grouped"]:
    c = splits_res[sname]["comparison"]["train_vs_test"]
    lb = c["labels_19"]
    L.append(f"| {sname} | labels_19 (occurrence) | {f(lb['occurrence_tv'])} | {f(lb['tv_null_mean'])} | {f(lb['tv_null_p95'])} | {f(lb['tv_perm_p'],3)} | - | - |")
    for a in ["climatezone", "season", "region", "s1s2_gap_bin"]:
        x = c[a]
        L.append(f"| {sname} | {a} | {f(x['tv'])} | {f(x['tv_null_mean'])} | {f(x['tv_null_p95'])} | {f(x['tv_perm_p'],3)} | {f(x['p'],4)} | {f(x['cramers_v'])} |")
L += ["", "## 1b. labels_19 test share (original vs grouped) and train share", "", "| class | n_total | train_orig | test_orig n | test_grp n | train_grp | test_grp share |", "|---|---|---|---|---|---|---|"]
so, sg = splits_res["split_original"]["distributions"]["labels_19"], splits_res["split_grouped"]["distributions"]["labels_19"]
for cl in all19:
    L.append(f"| {cl} | {R['overall_label_counts'][cl]} | {f(so['train']['share'][cl])} | {so['test']['counts'][cl]} | {sg['test']['counts'][cl]} | {f(sg['train']['share'][cl])} | {f(sg['test']['share'][cl])} |")
L += ["", "Classes with <20 test samples: " + json.dumps({k: [(d['class'], d['n']) for d in v['classes_lt20']['test']] for k, v in splits_res.items()}),
      "Classes with <20 val samples: " + json.dumps({k: [(d['class'], d['n']) for d in v['classes_lt20']['val']] for k, v in splits_res.items()}), ""]
L += ["## 2. WorldCover vs S2 B02 geotransform", "", "```json", json.dumps({k: v for k, v in R["worldcover"].items() if k != "offset_by_tile_top"}, indent=1, default=float), "```", ""]
L += ["## 3. ERA5", "", "```json", json.dumps(E, indent=1, default=float), "```", ""]
(OUT / "split_balance_and_sources.md").write_text("\n".join(L), encoding="utf-8")
print("done")
