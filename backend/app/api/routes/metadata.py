from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppState, get_catalog, get_state
from app.api.schemas import MetadataResponse
from app.data.catalog import Catalog
from app.data.paths import S2_BANDS_USED
from app.services import status

router = APIRouter(tags=["metadata"])


@router.get("/metadata", response_model=MetadataResponse)
def metadata(state: AppState = Depends(get_state), catalog: Catalog = Depends(get_catalog)) -> dict:
    engine = state.get_engine()
    return {
        "dataset": {
            "name": "BEN-GE-8K",
            "n_patches": catalog.n_patches,
            "patch_size_m": 1200,
            "pixel_size_m": 10,
            "modalities": [
                {"id": "s1", "name": "Sentinel-1 SAR", "bands": ["VV", "VH"]},
                {"id": "s2", "name": "Sentinel-2 optical", "bands": list(S2_BANDS_USED), "bands_available": 12},
            ],
            "active_split": catalog.active_split,
            "split_counts": catalog.split_counts(),
            "label_scheme": "BigEarthNet-19",
            "n_label_classes": 19,
        },
        "components": status.component_statuses(state.settings, catalog, engine),
        "sources": status.SOURCES,
        "retrieval_modes": status.retrieval_modes(engine),
        "known_issues": status.KNOWN_ISSUES,
    }
