"""POST /explain: visual explanation of one (query, candidate) match (SPEC 7.8).

The explainer (two CROMA encoders + heads, ~1.3 GB) is built lazily on the first call and cached on the app state.
"""

from __future__ import annotations

import threading

from fastapi import APIRouter, Depends

from app.api.deps import AppState, get_catalog, get_state
from app.api.explain_schemas import ExplainRequest, ExplainResponse
from app.api.schemas import ErrorResponse
from app.core.errors import AppError
from app.data.catalog import Catalog

router = APIRouter(tags=["explain"])
_create_lock = threading.Lock()


def get_explainer(state: AppState):
    """The per-process ExplainerService (created on first use, models still load lazily inside it)."""
    from app.explainability.service import ExplainerService

    with _create_lock:
        svc = getattr(state, "explainer", None)
        if svc is None:
            svc = ExplainerService(state.settings, catalog=state.catalog)
            state.explainer = svc  # type: ignore[attr-defined]
        return svc


@router.post(
    "/explain",
    response_model=ExplainResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def explain(req: ExplainRequest, catalog: Catalog = Depends(get_catalog), state: AppState = Depends(get_state)) -> dict:
    for ref in (req.query, req.candidate):
        if catalog.get(ref.patch_id) is None:
            raise AppError("PATCH_NOT_FOUND", f"Unknown patch id {ref.patch_id!r}.", status=404,
                           detail={"patch_id": ref.patch_id})
    svc = get_explainer(state)
    return svc.explain((req.query.patch_id, req.query.modality), (req.candidate.patch_id, req.candidate.modality),
                       method=req.method, with_faithfulness=req.with_faithfulness)
