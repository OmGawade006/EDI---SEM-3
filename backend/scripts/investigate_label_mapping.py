"""Verify labels.py 43->19 mapping against the official BigEarthNet mapping (as mirrored in TorchGeo).

Official source: https://git.tu-berlin.de/rsim/BigEarthNet-S2_19-classes_models/-/blob/master/label_indices.json
(GitLab was bot-challenged for automated fetch; index table taken from TorchGeo's label_converter,
https://raw.githubusercontent.com/microsoft/torchgeo/main/torchgeo/datasets/bigearthnet.py, which cites it.)
Outputs only under artifacts/reports/label_mapping.{json,md}.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from app.data import labels as L  # noqa: E402

OFFICIAL_43 = [
    'Continuous urban fabric', 'Discontinuous urban fabric', 'Industrial or commercial units',
    'Road and rail networks and associated land', 'Port areas', 'Airports', 'Mineral extraction sites',
    'Dump sites', 'Construction sites', 'Green urban areas', 'Sport and leisure facilities',
    'Non-irrigated arable land', 'Permanently irrigated land', 'Rice fields', 'Vineyards',
    'Fruit trees and berry plantations', 'Olive groves', 'Pastures',
    'Annual crops associated with permanent crops', 'Complex cultivation patterns',
    'Land principally occupied by agriculture, with significant areas of natural vegetation',
    'Agro-forestry areas', 'Broad-leaved forest', 'Coniferous forest', 'Mixed forest',
    'Natural grassland', 'Moors and heathland', 'Sclerophyllous vegetation', 'Transitional woodland/shrub',
    'Beaches, dunes, sands', 'Bare rock', 'Sparsely vegetated areas', 'Burnt areas', 'Inland marshes',
    'Peatbogs', 'Salt marshes', 'Salines', 'Intertidal flats', 'Water courses', 'Water bodies',
    'Coastal lagoons', 'Estuaries', 'Sea and ocean']
OFFICIAL_19 = [
    'Urban fabric', 'Industrial or commercial units', 'Arable land', 'Permanent crops', 'Pastures',
    'Complex cultivation patterns',
    'Land principally occupied by agriculture, with significant areas of natural vegetation',
    'Agro-forestry areas', 'Broad-leaved forest', 'Coniferous forest', 'Mixed forest',
    'Natural grassland and sparsely vegetated areas', 'Moors, heathland and sclerophyllous vegetation',
    'Transitional woodland, shrub', 'Beaches, dunes, sands', 'Inland wetlands', 'Coastal wetlands',
    'Inland waters', 'Marine waters']
CONV = {0: 0, 1: 0, 2: 1, 11: 2, 12: 2, 13: 2, 14: 3, 15: 3, 16: 3, 18: 3, 17: 4, 19: 5, 20: 6, 21: 7,
        22: 8, 23: 9, 24: 10, 25: 11, 31: 11, 26: 12, 27: 12, 28: 13, 29: 14, 33: 15, 34: 15, 35: 16,
        36: 16, 38: 17, 39: 17, 40: 18, 41: 18, 42: 18}
OFF_MAP = {OFFICIAL_43[i]: (OFFICIAL_19[CONV[i]] if i in CONV else None) for i in range(43)}

# frontend names
import re  # noqa: E402
ts = (ROOT.parent / "frontend/src/components/search/searchModel.ts").read_text(encoding="utf-8")
blk = ts.split("BEN19_LABELS: string[] = [")[1].split("];")[0]
FRONT = re.findall(r"'([^']*)'", blk)

mism = []
if tuple(OFFICIAL_43) != L.CORINE_43:
    mism.append({"kind": "corine43_list_differs", "diff": [(a, b) for a, b in zip(OFFICIAL_43, L.CORINE_43) if a != b]})
if tuple(OFFICIAL_19) != L.BEN19:
    mism.append({"kind": "ben19_list_differs", "diff": [(a, b) for a, b in zip(OFFICIAL_19, L.BEN19) if a != b]})
for c in OFFICIAL_43:
    if L.MAP_43_TO_19.get(c, "<missing>") != OFF_MAP[c]:
        mism.append({"kind": "mapping", "class43": c, "labels_py": L.MAP_43_TO_19.get(c, "<missing>"), "official": OFF_MAP[c]})
front_ok = FRONT == OFFICIAL_19
front_diff = [(a, b) for a, b in zip(OFFICIAL_19, FRONT) if a != b]

cat = pd.read_parquet(ROOT / "artifacts/catalog/catalog_v1.parquet", columns=["patch_id", "labels_43", "labels_19"])
before, after = Counter(), Counter()
changed = 0
stored_vs_labelspy = 0
empty_before = empty_after = unknown43 = 0
for l43, l19 in zip(cat.labels_43, cat.labels_19):
    l43 = list(l43)
    if any(L.canonical_43(x) is None for x in l43):
        unknown43 += 1
    off = {OFF_MAP[L.canonical_43(x)] for x in l43 if L.canonical_43(x) and OFF_MAP[L.canonical_43(x)]}
    off = [c for c in OFFICIAL_19 if c in off]
    cur = list(l19)
    if cur != L.labels_43_to_19(l43):
        stored_vs_labelspy += 1
    if set(cur) != set(off):
        changed += 1
    before.update(cur)
    after.update(off)
    empty_before += not cur
    empty_after += not off

per_class = {c: {"before": before[c], "after": after[c]} for c in OFFICIAL_19}
res = {
    "official_source_url": "https://git.tu-berlin.de/rsim/BigEarthNet-S2_19-classes_models/-/blob/master/label_indices.json",
    "fetched_from": "https://raw.githubusercontent.com/microsoft/torchgeo/main/torchgeo/datasets/bigearthnet.py (label_converter; cites the GitLab file; GitLab raw blocked by bot check)",
    "cross_check": "https://kai-tub.github.io/ben-docs/labels.html: 19 names/order identical; 10 kept, 22 merged into 9, 11 dropped",
    "official_mapping_43_to_19": OFF_MAP,
    "official_dropped_43": [c for c in OFFICIAL_43 if OFF_MAP[c] is None],
    "n_mismatches_labels_py": len(mism),
    "mismatches": mism,
    "frontend_names_match_official": front_ok,
    "frontend_diff": front_diff,
    "catalog_n": len(cat),
    "catalog_patches_changed_under_official": changed,
    "catalog_stored_labels19_differs_from_labels_py": stored_vs_labelspy,
    "catalog_unknown_43_names": unknown43,
    "catalog_empty_labels19_before_after": [empty_before, empty_after],
    "per_class_counts": per_class,
    "recommended_patch": "none needed" if not mism else "see md",
}
out = ROOT / "artifacts/reports"
(out / "label_mapping.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
md = ["# label_mapping", "", f"Source: {res['official_source_url']}", f"Fetched via: {res['fetched_from']}", "",
      f"- labels.py mismatches: {len(mism)}", f"- frontend names match: {front_ok}",
      f"- patches changed (of {len(cat)}): {changed}", f"- empty labels_19 before/after: {empty_before}/{empty_after}",
      f"- stored labels_19 != labels.py output: {stored_vs_labelspy}", "", "| class | before | after |", "|---|---|---|"]
md += [f"| {c} | {v['before']} | {v['after']} |" for c, v in per_class.items()]
(out / "label_mapping.md").write_text("\n".join(md), encoding="utf-8")
print(json.dumps({k: v for k, v in res.items() if k != "official_mapping_43_to_19"}, indent=1, default=str))
