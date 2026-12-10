"""Patch catalog: one row per patch with metadata, splits, labels and quality flags.

Loads ``artifacts/catalog/catalog_v1.parquet`` when present. Otherwise it falls back to the meta CSV
plus the original splits with ``labels_43 = labels_19 = None`` and the flag ``labels_not_loaded``.
If a grouped split has been built (``artifacts/splits/grouped_v1/*.csv``) it is overlaid and becomes
the active split; otherwise the original split is active.

Row dict keys: patch_id, patch_id_s1, split_original, split_grouped (nullable), split (active),
lat, lon, timestamp_s2, timestamp_s1, season_s2, season_s1, season (derived name), climatezone,
labels_43, labels_19 (list|None), quality_flags (list).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable

import pandas as pd

from app.core.config import Settings
from app.core.errors import AppError
from app.data.metadata import (
    SPLIT_NAMES,
    load_meta,
    load_original_splits,
    read_split_file,
    season_from_timestamp,
)

# Facts verified during dataset audit (SPEC section 1); used when files are not inspected.
KNOWN_MISSING_B03: frozenset[str] = frozenset({"S2A_MSIL2A_20170613T101031_12_84"})
KNOWN_NESTED_S1: frozenset[str] = frozenset({
    "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49",
    "S1A_IW_GRDH_1SDV_20170617T064659_29UPU_44_6",
})
FLAG_LABELS_NOT_LOADED = "labels_not_loaded"
FLAG_MISSING_B03 = "missing_band_B03"
FLAG_NESTED_S1 = "s1_nested_duplicate_folder"

CATALOG_COLUMNS = (
    "patch_id", "patch_id_s1", "split_original", "split_grouped", "lat", "lon",
    "timestamp_s2", "timestamp_s1", "season_s2", "season_s1", "climatezone",
    "labels_43", "labels_19", "quality_flags",
)


def known_quality_flags(patch_id: str, patch_id_s1: str) -> list[str]:
    flags: list[str] = []
    if patch_id in KNOWN_MISSING_B03:
        flags.append(FLAG_MISSING_B03)
    if patch_id_s1 in KNOWN_NESTED_S1:
        flags.append(FLAG_NESTED_S1)
    return flags


def load_grouped_split(settings: Settings) -> dict[str, str] | None:
    """patch_id -> split from ``grouped_v1`` CSVs, or None if not (fully) built."""
    d = settings.grouped_split_dir
    files = {s: d / f"{s}.csv" for s in SPLIT_NAMES}
    if not all(p.is_file() for p in files.values()):
        return None
    out: dict[str, str] = {}
    for s, p in files.items():
        for pid in read_split_file(p):
            out[pid] = s
    return out


def base_frame(dataset_root: str | Path) -> pd.DataFrame:
    """Meta + original split + derived flags; labels unset. File order of the meta CSV."""
    meta = load_meta(dataset_root)
    orig = load_original_splits(dataset_root)
    df = pd.DataFrame({
        "patch_id": meta["patch_id"],
        "patch_id_s1": meta["patch_id_s1"],
        "split_original": meta["patch_id"].map(orig),
        "split_grouped": None,
        "lat": meta["lat"].astype(float),
        "lon": meta["lon"].astype(float),
        "timestamp_s2": meta["timestamp_s2"].astype(str),
        "timestamp_s1": meta["timestamp_s1"].astype(str),
        "season_s2": meta["season_s2"].astype(float),
        "season_s1": meta["season_s1"].astype(float),
        "climatezone": meta["climatezone"].astype(int),
        "labels_43": None,
        "labels_19": None,
    })
    df["quality_flags"] = [
        [FLAG_LABELS_NOT_LOADED, *known_quality_flags(p, p1)]
        for p, p1 in zip(df["patch_id"], df["patch_id_s1"])
    ]
    return df


def _as_list(v: Any) -> list[str] | None:
    if v is None:
        return None
    try:
        if pd.isna(v):  # scalar NaN / None
            return None
    except (TypeError, ValueError):
        pass  # arrays/lists: not a scalar NA
    return [str(x) for x in list(v)]


class Catalog:
    """In-memory patch catalog with filtering and pagination."""

    def __init__(self, rows: list[dict[str, Any]], source: str, active_split: str) -> None:
        if source not in ("parquet", "csv_fallback"):
            raise ValueError(source)
        self.source = source
        self.active_split = active_split  # 'grouped_v1' | 'original'
        self._rows = rows
        self._by_id = {r["patch_id"]: r for r in rows}

    # ---- construction -------------------------------------------------
    @classmethod
    def from_frame(
        cls, df: pd.DataFrame, source: str, grouped: dict[str, str] | None = None
    ) -> "Catalog":
        active = "grouped_v1" if grouped else "original"
        rows: list[dict[str, Any]] = []
        for rec in df.to_dict("records"):
            row = {k: rec.get(k) for k in CATALOG_COLUMNS}
            row["labels_43"] = _as_list(rec.get("labels_43"))
            row["labels_19"] = _as_list(rec.get("labels_19"))
            row["quality_flags"] = _as_list(rec.get("quality_flags")) or []
            row["climatezone"] = int(row["climatezone"])
            for k in ("lat", "lon", "season_s2", "season_s1"):
                row[k] = float(row[k])
            if grouped is not None:
                row["split_grouped"] = grouped.get(row["patch_id"])
            else:
                sg = row.get("split_grouped")
                row["split_grouped"] = None if sg is None or (isinstance(sg, float) and pd.isna(sg)) else sg
            row["split"] = row["split_grouped"] if grouped else row["split_original"]
            row["season"] = season_from_timestamp(row["timestamp_s2"])
            rows.append(row)
        return cls(rows, source, active)

    @classmethod
    def load(cls, settings: Settings) -> "Catalog":
        grouped = load_grouped_split(settings)
        if settings.catalog_path.is_file():
            df = pd.read_parquet(settings.catalog_path)
            return cls.from_frame(df, "parquet", grouped)
        if not settings.dataset_root_exists:
            raise AppError(
                "DATASET_UNAVAILABLE",
                "Neither a catalog parquet nor the dataset root is available.",
                status=503,
                detail={"dataset_root": str(settings.dataset_root) if settings.dataset_root else None},
            )
        return cls.from_frame(base_frame(settings.dataset_root), "csv_fallback", grouped)

    # ---- access -------------------------------------------------------
    def __len__(self) -> int:
        return len(self._rows)

    @property
    def n_patches(self) -> int:
        return len(self._rows)

    @property
    def labels_loaded(self) -> int:
        return sum(1 for r in self._rows if r["labels_19"] is not None)

    def get(self, patch_id: str) -> dict[str, Any] | None:
        return self._by_id.get(patch_id)

    def split_counts(self) -> dict[str, int]:
        counts = {s: 0 for s in SPLIT_NAMES}
        for r in self._rows:
            if r["split"] in counts:
                counts[r["split"]] += 1
        return counts

    def query(
        self,
        split: str | None = None,
        label: str | None = None,
        season: str | None = None,
        q: str | None = None,
        limit: int = 24,
        offset: int = 0,
    ) -> tuple[int, list[dict[str, Any]]]:
        """Filter then paginate. ``split`` in train|val|test (None/'all' = no filter) applies to the
        ACTIVE split. ``label`` matches a BEN-19 name (case-insensitive); rows whose labels are not
        loaded never match a label filter. Rows are returned ordered by patch_id."""
        if split in (None, "", "all"):
            split = None
        elif split not in SPLIT_NAMES:
            raise AppError("INVALID_FILTER", f"Unknown split {split!r}.", status=422)
        if season is not None and season not in ("winter", "spring", "summer", "autumn"):
            raise AppError("INVALID_FILTER", f"Unknown season {season!r}.", status=422)
        label_l = label.lower() if label else None
        q_l = q.lower() if q else None

        def keep(r: dict[str, Any]) -> bool:
            if split and r["split"] != split:
                return False
            if season and r["season"] != season:
                return False
            if label_l is not None:
                labs = r["labels_19"]
                if not labs or label_l not in (x.lower() for x in labs):
                    return False
            if q_l and q_l not in r["patch_id"].lower():
                return False
            return True

        matched = sorted((r for r in self._rows if keep(r)), key=lambda r: r["patch_id"])
        limit = max(0, int(limit))
        offset = max(0, int(offset))
        return len(matched), matched[offset: offset + limit]

    def iter_rows(self) -> Iterable[dict[str, Any]]:
        return iter(self._rows)
