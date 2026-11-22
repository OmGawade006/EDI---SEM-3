"""Natural-language query routes (SPEC 7.9): text -> editable plan -> search on the live index."""

from __future__ import annotations

from fastapi import APIRouter, Depends

from app.api.deps import AppState, get_state
from app.api.nlq_schemas import NLQParseRequest, NLQParseResponse, NLQSearchRequest, NLQSearchResponse
from app.api.schemas import ErrorResponse
from app.nlq.execute import execute_plan
from app.nlq.service import parse_text

router = APIRouter(prefix="/nlq", tags=["nlq"])


@router.post("/parse", response_model=NLQParseResponse)
def parse(req: NLQParseRequest, state: AppState = Depends(get_state)) -> dict:
    plan, reason = parse_text(req.text, state.settings)
    return {**plan.model_dump(), "fallback_reason": reason}


@router.post(
    "/search",
    response_model=NLQSearchResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def search(req: NLQSearchRequest, state: AppState = Depends(get_state)) -> dict:
    return execute_plan(state.get_engine(), req.plan)
