"""Pydantic models for POST /nlq/parse and POST /nlq/search (SPEC 7.9)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from app.api.schemas import IndexInfo, SearchResult
from app.nlq.schema import QueryPlan

NLQ_STAGES = ("plan", "filter", "rank", "explain")


class NLQParseRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(min_length=1, max_length=300)


class NLQParseResponse(QueryPlan):
    """The plan plus why the keyword parser answered instead of the LLM (null when the LLM answered)."""

    fallback_reason: str | None = None


class NLQSearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan: QueryPlan


class NLQTraceStage(BaseModel):
    name: Literal["plan", "filter", "rank", "explain"]
    status: Literal["executed", "skipped", "failed"]
    ms: float | None = None
    note: str | None = None


class NLQTrace(BaseModel):
    stages: list[NLQTraceStage]


class NLQSearchResponse(BaseModel):
    plan: QueryPlan
    results: list[SearchResult]
    n_candidates: int
    trace: NLQTrace
    index: IndexInfo
