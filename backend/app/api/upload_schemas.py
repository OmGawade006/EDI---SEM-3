"""Response models for POST /retrieval/search/upload (SPEC 7.10)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

from app.api.schemas import IndexInfo, Modality, SearchResult, Trace


class UploadQueryRef(BaseModel):
    """``patch_id`` is null: the query is an uploaded image, not a dataset patch (see ``upload.matched_dataset_patch_id``)."""

    patch_id: str | None = None
    modality: Modality


class UploadInfo(BaseModel):
    detected_modality: Modality
    bands: list[str]
    assumptions: list[str]
    original_shape: list[int]          # [height, width] of the finest-resolution band as uploaded
    pixel_size_m: float                # pixel size of that band (assumed 10 when the file carries no scale tag)
    cropped: bool
    centre_lat_lon: list[float] | None = None
    matched_dataset_patch_id: str | None = None


class UploadSearchResponse(BaseModel):
    request_id: str
    mode: Literal["same_modal", "cross_modal"]
    query: UploadQueryRef
    target_modality: Modality
    results: list[SearchResult]
    trace: Trace
    index: IndexInfo
    upload: UploadInfo
