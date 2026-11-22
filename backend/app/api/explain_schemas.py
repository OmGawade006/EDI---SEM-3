"""Pydantic models for POST /explain (SPEC 7.8)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["s1", "s2"]
ExplainMethod = Literal["gradxinput", "integrated_gradients", "occlusion"]


class ExplainPatchRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patch_id: str = Field(min_length=1, max_length=128)
    modality: Modality


class ExplainRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: ExplainPatchRef
    candidate: ExplainPatchRef
    method: ExplainMethod = "integrated_gradients"
    with_faithfulness: bool = False


class TopRegion(BaseModel):
    row: int
    col: int
    share: float


class ExplainSide(BaseModel):
    heatmap_png: str
    overlay_png: str
    top_regions: list[TopRegion]


class ExplainFaithfulness(BaseModel):
    model_config = ConfigDict(extra="allow")
    deletion_auc: float | None
    insertion_auc: float | None


class ExplainResponse(BaseModel):
    method: ExplainMethod
    score: float
    query: ExplainSide
    candidate: ExplainSide
    faithfulness: ExplainFaithfulness | None = None
    runtime_ms: float
    note: str
