"""Known-country gazetteer for the 10 BigEarthNet countries.

The boxes are APPROXIMATE axis-aligned bounding boxes (hand-written from general geographic knowledge, not from an
authoritative boundary file). They are filters on patch centres, so a box also admits patches of neighbouring
countries inside it (and misses none of the country's own patches that lie within the dataset range). Boxes are
clipped to the dataset's lat/lon range (lat 36.9-67.8, lon -9.0-31.5): e.g. Portugal and Ireland extend a little
further west than the dataset does, Finland further north.
"""

from __future__ import annotations

LAT_RANGE = (36.9, 67.8)
LON_RANGE = (-9.0, 31.5)

# name -> (lat_min, lat_max, lon_min, lon_max); approximate
COUNTRIES: dict[str, tuple[float, float, float, float]] = {
    "Austria": (46.37, 49.02, 9.53, 17.16),
    "Belgium": (49.50, 51.50, 2.55, 6.41),
    "Finland": (59.80, 67.80, 20.50, 31.50),
    "Ireland": (51.40, 55.40, -9.00, -6.00),
    "Kosovo": (41.85, 43.27, 20.01, 21.80),
    "Lithuania": (53.90, 56.45, 20.95, 26.84),
    "Luxembourg": (49.45, 50.18, 5.73, 6.53),
    "Portugal": (36.96, 42.15, -9.00, -6.19),
    "Serbia": (42.23, 46.19, 18.82, 23.01),
    "Switzerland": (45.82, 47.81, 5.96, 10.49),
}

# lowercase alias -> canonical name (demonyms and the plain names)
ALIASES: dict[str, str] = {name.lower(): name for name in COUNTRIES}
ALIASES.update({
    "austrian": "Austria", "belgian": "Belgium", "finnish": "Finland", "irish": "Ireland",
    "kosovar": "Kosovo", "lithuanian": "Lithuania", "luxembourgish": "Luxembourg", "portuguese": "Portugal",
    "serbian": "Serbia", "swiss": "Switzerland",
})


def region_for(name: str) -> dict[str, float | str] | None:
    """Region dict for a country name or alias (case-insensitive), or None if unknown."""
    canon = ALIASES.get(name.strip().lower())
    if canon is None:
        return None
    la0, la1, lo0, lo1 = COUNTRIES[canon]
    return {"name": canon, "lat_min": la0, "lat_max": la1, "lon_min": lo0, "lon_max": lo1}
