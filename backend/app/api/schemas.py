"""Pydantic models for the HTTP API (SPEC section 4). snake_case JSON throughout."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

Modality = Literal["s1", "s2"]
Season = Literal["winter", "spring", "summer", "autumn"]
SplitName = Literal["train", "val", "test"]
StageName = Literal["validate", "encode", "retrieve", "verify", "context", "confidence", "explain", "rank"]
STAGE_ORDER: tuple[str, ...] = ("validate", "encode", "retrieve", "verify", "context", "confidence", "explain", "rank")


# ---- errors --------------------------------------------------------------
class ErrorBody(BaseModel):
    code: str
    message: str
    detail: dict[str, Any] | None = None


class ErrorResponse(BaseModel):
    error: ErrorBody


# ---- health --------------------------------------------------------------
class HealthResponse(BaseModel):
    status: Literal["ok"] = "ok"
    version: str
    dataset_root_exists: bool
    catalog_loaded: bool
    catalog_source: Literal["parquet", "csv_fallback"] | None = None


# ---- metadata ------------------------------------------------------------
class ModalityInfo(BaseModel):
    id: Modality
    name: str
    bands: list[str]
    bands_available: int | None = None


class DatasetInfo(BaseModel):
    name: str
    n_patches: int
    patch_size_m: int
    pixel_size_m: int
    modalities: list[ModalityInfo]
    active_split: Literal["grouped_v1", "original"]
    split_counts: dict[str, int]
    label_scheme: str
    n_label_classes: int


class ComponentStatus(BaseModel):
    id: Literal[
        "catalog", "grouped_split", "preprocessing_cache", "encoder", "index",
        "semantic_verifier", "confidence", "explainer", "reranker", "nl_query",
    ]
    name: str
    status: Literal["available", "not_built", "quarantined", "excluded"]
    note: str


class SourceStatus(BaseModel):
    id: Literal["sentinel1", "sentinel2", "bigearthnet_labels", "worldcover", "dem", "era5"]
    status: Literal["trusted", "quarantined", "excluded", "unvalidated"]
    note: str


class RetrievalMode(BaseModel):
    query: Modality
    target: Modality
    kind: Literal["same_modal", "cross_modal"]
    supported: bool
    reason: str | None = None


class KnownIssue(BaseModel):
    id: str
    title: str
    detail: str


class MetadataResponse(BaseModel):
    dataset: DatasetInfo
    components: list[ComponentStatus]
    sources: list[SourceStatus]
    retrieval_modes: list[RetrievalMode]
    known_issues: list[KnownIssue]


# ---- patches -------------------------------------------------------------
class PatchSummary(BaseModel):
    patch_id: str
    patch_id_s1: str
    split: str | None
    lat: float
    lon: float
    timestamp_s2: str
    timestamp_s1: str
    season_s2: float  # raw [0,1] encoding from the meta CSV; season NAME is derived from timestamp_s2 month (filter only)
    climatezone: int
    labels_19: list[str] | None
    quality_flags: list[str]


class Era5Info(BaseModel):
    status: Literal["unvalidated"] = "unvalidated"
    values: dict[str, float] | None = None


class WorldCoverInfo(BaseModel):
    status: Literal["quarantined"] = "quarantined"
    note: str


class PreviewOption(BaseModel):
    modality: Modality
    variant: str


class PatchDetail(PatchSummary):
    labels_43: list[str] | None
    season_s1: float
    era5: Era5Info
    worldcover: WorldCoverInfo
    available_previews: list[PreviewOption]


class PatchList(BaseModel):
    total: int
    limit: int
    offset: int
    items: list[PatchSummary]


# ---- evaluation ----------------------------------------------------------
class MetricValue(BaseModel):
    """One metric with its 95% bootstrap CI. Any field can be null (not measured / undefined)."""

    value: float | None = None
    ci_low: float | None = None
    ci_high: float | None = None


class EvaluationMode(BaseModel):
    model_config = ConfigDict(extra="allow")
    query: Modality
    target: Modality
    kind: Literal["same_modal", "cross_modal"]
    metrics: dict[str, MetricValue] = Field(default_factory=dict)


class EvaluationAblation(BaseModel):
    model_config = ConfigDict(extra="allow")
    id: str
    label: str | None = None
    metrics: dict[str, MetricValue] = Field(default_factory=dict)


class EvaluationResponse(BaseModel):
    """Active report.json passed through; unknown keys (seeds, latency, verifier, notes, ...) are kept."""

    model_config = ConfigDict(extra="allow")
    available: bool
    run_id: str | None = None
    encoder: str | None = None
    hardware: str | None = None
    modes: list[EvaluationMode] = Field(default_factory=list)
    ablation: list[EvaluationAblation] = Field(default_factory=list)
    confidence: dict[str, Any] | None = None


# ---- retrieval -----------------------------------------------------------
class QueryRef(BaseModel):
    model_config = ConfigDict(extra="forbid")
    patch_id: str = Field(min_length=1, max_length=128)
    modality: Modality


class SearchFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")
    season: list[Season] | None = None
    climatezone: list[int] | None = None
    max_distance_km: float | None = Field(default=None, gt=0)
    exclude_same_location: bool = True


class SearchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid")
    semantic_verification: bool = True
    explain: bool = True


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    query: QueryRef
    target_modality: Modality
    top_k: int = Field(default=10, ge=1, le=50)
    filters: SearchFilters = Field(default_factory=SearchFilters)
    options: SearchOptions = Field(default_factory=SearchOptions)


class Scores(BaseModel):
    similarity: float
    semantic: float | None = None
    fused: float | None = None


class Confidence(BaseModel):
    p_relevant: float
    calibrated: bool


class Evidence(BaseModel):
    shared_labels: list[str]
    predicted_query_labels: list[str] | None = None


class SearchResult(BaseModel):
    rank: int
    patch_id: str
    modality: Modality
    lat: float
    lon: float
    labels_19: list[str] | None = None
    scores: Scores
    confidence: Confidence | None = None
    evidence: Evidence
    explanation: str | None = None


class TraceStage(BaseModel):
    name: StageName
    status: Literal["executed", "skipped", "failed"]
    ms: float | None = None
    note: str | None = None


class Trace(BaseModel):
    stages: list[TraceStage]


class IndexInfo(BaseModel):
    version: str
    built_at: str


class SearchResponse(BaseModel):
    """Success shape; not returned until an index exists (this build answers 503 INDEX_NOT_BUILT)."""

    request_id: str
    mode: Literal["same_modal", "cross_modal"]
    query: QueryRef
    target_modality: Modality
    results: list[SearchResult]
    trace: Trace
    index: IndexInfo
