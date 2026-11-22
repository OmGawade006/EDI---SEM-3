"""Validated query plan (SPEC 7.9). Anything outside the 19 BEN class names, 4 seasons, 2 modalities or the dataset's
lat/lon range is rejected, whichever parser produced the plan (a user may also edit it in the UI)."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from app.data.labels import BEN19
from app.nlq.gazetteer import COUNTRIES, LAT_RANGE, LON_RANGE

ClassName = Literal[BEN19]  # type: ignore[valid-type]  # one enum of the 19 official names
SeasonName = Literal["winter", "spring", "summer", "autumn"]
ModalityName = Literal["s1", "s2"]
SEASONS: tuple[str, ...] = ("winter", "spring", "summer", "autumn")
PATCH_ID_RE = re.compile(r"^[A-Za-z0-9_.\-]{1,128}$")


class Region(BaseModel):
    model_config = ConfigDict(extra="forbid")
    name: str = Field(min_length=1, max_length=80)
    lat_min: float
    lat_max: float
    lon_min: float
    lon_max: float

    @model_validator(mode="after")
    def _inside_dataset(self) -> "Region":
        if not (self.lat_min < self.lat_max and self.lon_min < self.lon_max):
            raise ValueError("region box must have lat_min < lat_max and lon_min < lon_max")
        if self.lat_min < LAT_RANGE[0] or self.lat_max > LAT_RANGE[1]:
            raise ValueError(f"region latitudes must lie within {LAT_RANGE[0]}..{LAT_RANGE[1]}")
        if self.lon_min < LON_RANGE[0] or self.lon_max > LON_RANGE[1]:
            raise ValueError(f"region longitudes must lie within {LON_RANGE[0]}..{LON_RANGE[1]}")
        return self


class QueryPlan(BaseModel):
    """Structured plan produced from text (and editable by the user)."""

    model_config = ConfigDict(extra="forbid")
    target_modality: ModalityName | None = None
    include_classes: list[ClassName] = Field(default_factory=list)
    exclude_classes: list[ClassName] = Field(default_factory=list)
    season: list[SeasonName] = Field(default_factory=list)
    region: Region | None = None
    top_k: int = Field(default=10, ge=1, le=50)
    similar_to_patch_id: str | None = None
    unmatched_terms: list[str] = Field(default_factory=list, max_length=50)
    parser: Literal["llm", "keyword"] = "keyword"
    summary: str = Field(default="", max_length=500)

    @field_validator("include_classes", "exclude_classes", "season")
    @classmethod
    def _dedupe(cls, v: list[str]) -> list[str]:
        return list(dict.fromkeys(v))

    @field_validator("similar_to_patch_id")
    @classmethod
    def _patch_id_shape(cls, v: str | None) -> str | None:
        if v is None or v == "":
            return None
        if not PATCH_ID_RE.match(v):
            raise ValueError("similar_to_patch_id contains characters that are not allowed in a patch id")
        return v

    @field_validator("unmatched_terms")
    @classmethod
    def _terms(cls, v: list[str]) -> list[str]:
        return [t.strip()[:60] for t in v if t and t.strip()]

    @model_validator(mode="after")
    def _no_overlap(self) -> "QueryPlan":
        both = set(self.include_classes) & set(self.exclude_classes)
        if both:
            raise ValueError("a class cannot be both included and excluded: " + ", ".join(sorted(both)))
        return self


class LLMPlan(BaseModel):
    """What the LLM is asked to return (no parser/region box: countries are resolved by our gazetteer, so the model
    cannot invent coordinates). Converted to a QueryPlan and re-validated by our schema."""

    target_modality: ModalityName | None = None
    include_classes: list[ClassName] = Field(default_factory=list)
    exclude_classes: list[ClassName] = Field(default_factory=list)
    season: list[SeasonName] = Field(default_factory=list)
    country: str | None = Field(default=None, description="One of the known countries, or null")
    top_k: int | None = None
    similar_to_patch_id: str | None = None
    unmatched_terms: list[str] = Field(default_factory=list)
    summary: str = ""


COUNTRY_NAMES: tuple[str, ...] = tuple(COUNTRIES)
