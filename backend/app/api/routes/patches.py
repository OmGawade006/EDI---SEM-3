from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, Depends, Query, Response

from app.api.deps import AppState, get_catalog, get_state
from app.api.schemas import PatchDetail, PatchList, PatchSummary
from app.core.errors import AppError
from app.data.catalog import FLAG_MISSING_B03, Catalog
from app.preprocessing.quicklook import VALID_VARIANTS
from app.services.previews import get_preview_png, validate_preview_request

router = APIRouter(tags=["patches"])

WORLDCOVER_NOTE = (
    "WorldCover is quarantined: it is misaligned with Sentinel-2 (centre offset median 1.47 km) "
    "and is not used as ground truth."
)


def _summary(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "patch_id": row["patch_id"],
        "patch_id_s1": row["patch_id_s1"],
        "split": row["split"],
        "lat": row["lat"],
        "lon": row["lon"],
        "timestamp_s2": row["timestamp_s2"],
        "timestamp_s1": row["timestamp_s1"],
        "season_s2": row["season_s2"],
        "climatezone": row["climatezone"],
        "labels_19": row["labels_19"],
        "quality_flags": row["quality_flags"],
    }


def _require_patch(catalog: Catalog, patch_id: str) -> dict[str, Any]:
    row = catalog.get(patch_id)
    if row is None:
        raise AppError("PATCH_NOT_FOUND", f"Unknown patch id {patch_id!r}.", status=404,
                       detail={"patch_id": patch_id})
    return row


def _available_previews(row: dict[str, Any]) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    for modality, variants in VALID_VARIANTS.items():
        if modality == "s2" and FLAG_MISSING_B03 in row["quality_flags"]:
            continue  # rgb and falsecolor both need B03
        out.extend({"modality": modality, "variant": v} for v in variants)
    return out


@router.get("/patches", response_model=PatchList)
def list_patches(
    split: Literal["train", "val", "test", "all"] = "all",
    label: str | None = Query(None, max_length=128),
    season: Literal["winter", "spring", "summer", "autumn"] | None = None,
    limit: int = Query(24, ge=1, le=100),
    offset: int = Query(0, ge=0),
    q: str | None = Query(None, max_length=128),
    catalog: Catalog = Depends(get_catalog),
) -> dict[str, Any]:
    total, rows = catalog.query(split=split, label=label, season=season, q=q, limit=limit, offset=offset)
    return {"total": total, "limit": limit, "offset": offset, "items": [_summary(r) for r in rows]}


@router.get("/patches/{patch_id}", response_model=PatchDetail)
def patch_detail(
    patch_id: str,
    state: AppState = Depends(get_state),
    catalog: Catalog = Depends(get_catalog),
) -> dict[str, Any]:
    row = _require_patch(catalog, patch_id)
    return {
        **_summary(row),
        "labels_43": row["labels_43"],
        "season_s1": row["season_s1"],
        "era5": {"status": "unvalidated", "values": state.era5_values(patch_id)},
        "worldcover": {"status": "quarantined", "note": WORLDCOVER_NOTE},
        "available_previews": _available_previews(row),
    }


@router.get(
    "/patches/{patch_id}/preview.png",
    response_class=Response,
    responses={200: {"content": {"image/png": {}}}},
)
def patch_preview(
    patch_id: str,
    modality: str = Query(...),
    variant: str = Query(...),
    size: int = Query(256),
    state: AppState = Depends(get_state),
    catalog: Catalog = Depends(get_catalog),
) -> Response:
    validate_preview_request(modality, variant, size)
    row = _require_patch(catalog, patch_id)  # the id must exist in the catalog; no raw paths accepted
    data = get_preview_png(row, state.settings, modality, variant, size)
    return Response(content=data, media_type="image/png",
                    headers={"Cache-Control": "public, max-age=86400"})
