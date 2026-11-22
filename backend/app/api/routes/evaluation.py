"""GET /evaluation: the active evaluation report (SPEC 7.5). Numbers come only from report.json."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppState, get_state
from app.api.schemas import EvaluationResponse
from app.services.evaluation import load_active_report

router = APIRouter(tags=["evaluation"])


@router.get("/evaluation", response_model=EvaluationResponse)
def evaluation(state: AppState = Depends(get_state)) -> dict:
    return load_active_report(state.settings, state.get_engine())
