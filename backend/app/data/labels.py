"""BigEarthNet label handling: CORINE 43-class list and the 43 -> 19 nomenclature mapping.

Verified (2026-11-22) against TorchGeo's ``label_converter`` (torchgeo/datasets/bigearthnet.py, which
cites the official TU Berlin ``label_indices.json``) and cross-checked with the ben-docs label page
(10 kept, 22 merged into 9, 11 dropped). One fix applied: "Intertidal flats" is DROPPED in the official
scheme (it was previously merged into "Coastal wetlands"). Confirmed 2026-11-22 against the official file
https://git.tu-berlin.de/rsim/BigEarthNet-S2_19-classes_models/-/raw/master/label_indices.json : all 43 entries,
the 19 names/order and the 11 dropped classes match exactly.
Classes that the 19-class nomenclature drops map to ``None`` and simply vanish from the 19 list.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# Canonical CORINE-43 names as used by BigEarthNet label metadata.
CORINE_43: tuple[str, ...] = (
    "Continuous urban fabric",
    "Discontinuous urban fabric",
    "Industrial or commercial units",
    "Road and rail networks and associated land",
    "Port areas",
    "Airports",
    "Mineral extraction sites",
    "Dump sites",
    "Construction sites",
    "Green urban areas",
    "Sport and leisure facilities",
    "Non-irrigated arable land",
    "Permanently irrigated land",
    "Rice fields",
    "Vineyards",
    "Fruit trees and berry plantations",
    "Olive groves",
    "Pastures",
    "Annual crops associated with permanent crops",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland",
    "Moors and heathland",
    "Sclerophyllous vegetation",
    "Transitional woodland/shrub",
    "Beaches, dunes, sands",
    "Bare rock",
    "Sparsely vegetated areas",
    "Burnt areas",
    "Inland marshes",
    "Peatbogs",
    "Salt marshes",
    "Salines",
    "Intertidal flats",
    "Water courses",
    "Water bodies",
    "Coastal lagoons",
    "Estuaries",
    "Sea and ocean",
)

# BigEarthNet-19 class names, in nomenclature order.
BEN19: tuple[str, ...] = (
    "Urban fabric",
    "Industrial or commercial units",
    "Arable land",
    "Permanent crops",
    "Pastures",
    "Complex cultivation patterns",
    "Land principally occupied by agriculture, with significant areas of natural vegetation",
    "Agro-forestry areas",
    "Broad-leaved forest",
    "Coniferous forest",
    "Mixed forest",
    "Natural grassland and sparsely vegetated areas",
    "Moors, heathland and sclerophyllous vegetation",
    "Transitional woodland, shrub",
    "Beaches, dunes, sands",
    "Inland wetlands",
    "Coastal wetlands",
    "Inland waters",
    "Marine waters",
)

# 19-class -> member CORINE-43 classes. (Verify against the official BigEarthNet repo!)
BEN19_MEMBERS: dict[str, tuple[str, ...]] = {
    "Urban fabric": ("Continuous urban fabric", "Discontinuous urban fabric"),
    "Industrial or commercial units": ("Industrial or commercial units",),
    "Arable land": ("Non-irrigated arable land", "Permanently irrigated land", "Rice fields"),
    "Permanent crops": (
        "Vineyards", "Fruit trees and berry plantations", "Olive groves",
        "Annual crops associated with permanent crops",
    ),
    "Pastures": ("Pastures",),
    "Complex cultivation patterns": ("Complex cultivation patterns",),
    BEN19[6]: (CORINE_43[20],),
    "Agro-forestry areas": ("Agro-forestry areas",),
    "Broad-leaved forest": ("Broad-leaved forest",),
    "Coniferous forest": ("Coniferous forest",),
    "Mixed forest": ("Mixed forest",),
    "Natural grassland and sparsely vegetated areas": ("Natural grassland", "Sparsely vegetated areas"),
    "Moors, heathland and sclerophyllous vegetation": ("Moors and heathland", "Sclerophyllous vegetation"),
    "Transitional woodland, shrub": ("Transitional woodland/shrub",),
    "Beaches, dunes, sands": ("Beaches, dunes, sands",),
    "Inland wetlands": ("Inland marshes", "Peatbogs"),
    "Coastal wetlands": ("Salt marshes", "Salines"),  # "Intertidal flats" is dropped in the official BEN-19 scheme
    "Inland waters": ("Water courses", "Water bodies"),
    "Marine waters": ("Coastal lagoons", "Estuaries", "Sea and ocean"),
}

# CORINE-43 name -> BEN-19 name, or None when the 19-class scheme drops the class.
MAP_43_TO_19: dict[str, str | None] = {c: None for c in CORINE_43}
for _k19, _members in BEN19_MEMBERS.items():
    for _m in _members:
        MAP_43_TO_19[_m] = _k19


def _key(name: str) -> str:
    """Punctuation/case-insensitive key so 'Peat bogs' == 'Peatbogs', 'Beaches dunes sands' == 'Beaches, dunes, sands'."""
    return re.sub(r"[^a-z0-9]", "", name.lower())


_CANON_BY_KEY: dict[str, str] = {_key(c): c for c in CORINE_43}


def canonical_43(name: str) -> str | None:
    """Canonical CORINE-43 name for a raw label string, or None if unrecognised."""
    return _CANON_BY_KEY.get(_key(name))


def normalize_labels_43(raw: Iterable[str]) -> tuple[list[str], list[str]]:
    """Return (canonical 43-class labels, unknown raw labels); order preserved, duplicates removed."""
    seen: set[str] = set()
    canon: list[str] = []
    unknown: list[str] = []
    for r in raw:
        c = canonical_43(r)
        if c is None:
            unknown.append(r)
        elif c not in seen:
            seen.add(c)
            canon.append(c)
    return canon, unknown


def labels_43_to_19(labels_43: Iterable[str]) -> list[str]:
    """Map 43-class labels to the BEN-19 label set (nomenclature order, no duplicates)."""
    present = {MAP_43_TO_19[c] for c in (canonical_43(x) for x in labels_43) if c and MAP_43_TO_19[c]}
    return [c for c in BEN19 if c in present]


@dataclass
class LabelRecord:
    """Parsed ``*_labels_metadata.json``."""

    labels_raw: list[str]
    labels_43: list[str]
    labels_19: list[str]
    unknown_labels: list[str]
    coordinates: dict[str, Any] = field(default_factory=dict)
    projection: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def read_label_json(path: str | os.PathLike[str]) -> LabelRecord:
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    raw = [str(x) for x in data.get("labels", [])]
    l43, unknown = normalize_labels_43(raw)
    extra = {k: v for k, v in data.items() if k not in ("labels", "coordinates", "projection")}
    return LabelRecord(
        labels_raw=raw,
        labels_43=l43,
        labels_19=labels_43_to_19(l43),
        unknown_labels=unknown,
        coordinates=dict(data.get("coordinates", {})),
        projection=data.get("projection"),
        extra=extra,
    )
