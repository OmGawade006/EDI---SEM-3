"""Small geodesy helpers: haversine distance and UTM footprint centre -> lon/lat."""

from __future__ import annotations

from functools import lru_cache
from typing import Any, Mapping

import numpy as np

EARTH_RADIUS_KM = 6371.0088


def haversine_km(lat1, lon1, lat2, lon2):
    """Great-circle distance in km. Accepts scalars or broadcastable numpy arrays (degrees)."""
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dphi = p2 - p1
    dlmb = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dphi / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dlmb / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


@lru_cache(maxsize=64)
def _transformer(wkt: str):
    from pyproj import CRS, Transformer

    return Transformer.from_crs(CRS.from_wkt(wkt), "EPSG:4326", always_xy=True)


def footprint_centre_lonlat(coordinates: Mapping[str, Any], projection_wkt: str) -> tuple[float, float]:
    """Centre of a label-json footprint (ulx, uly, lrx, lry|lly in the projection) as (lon, lat)."""
    ulx, uly = float(coordinates["ulx"]), float(coordinates["uly"])
    lrx = float(coordinates["lrx"])
    lry = float(coordinates["lry"] if "lry" in coordinates else coordinates["lly"])
    cx, cy = (ulx + lrx) / 2.0, (uly + lry) / 2.0
    lon, lat = _transformer(projection_wkt).transform(cx, cy)
    return float(lon), float(lat)
