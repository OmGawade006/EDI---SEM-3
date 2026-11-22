from __future__ import annotations

from fastapi import APIRouter, Depends

from app import __version__
from app.api.deps import AppState, get_state
from app.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health(state: AppState = Depends(get_state)) -> HealthResponse:
    return HealthResponse(
        version=__version__,
        dataset_root_exists=state.settings.dataset_root_exists,
        catalog_loaded=state.catalog is not None,
        catalog_source=state.catalog.source if state.catalog else None,  # type: ignore[arg-type]
    )
