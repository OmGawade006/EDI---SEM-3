"""Retrieval routes. Search uses the loaded RetrievalEngine; with no usable index it answers 503 INDEX_NOT_BUILT."""

from __future__ import annotations

import time
import uuid

import threading

from fastapi import APIRouter, Depends, File, Form, UploadFile
from pydantic import ValidationError

from app.api.deps import AppState, get_catalog, get_state
from app.api.schemas import (
    STAGE_ORDER, ErrorResponse, SearchFilters, SearchOptions, SearchRequest, SearchResponse,
)
from app.api.upload_schemas import UploadSearchResponse
from app.core.errors import AppError
from app.core.logging import get_logger
from app.data.catalog import Catalog

router = APIRouter(prefix="/retrieval", tags=["retrieval"])
log = get_logger("edi.retrieval")
_upload_lock = threading.Lock()


def _not_built_trace(validate_ms: float) -> dict:
    stages = [{"name": "validate", "status": "executed", "ms": round(validate_ms, 3),
               "note": "Request and query patch validated."}]
    stages += [{"name": n, "status": "skipped", "ms": None, "note": "No retrieval index has been built."}
               for n in STAGE_ORDER if n != "validate"]
    return {"stages": stages}


@router.post(
    "/search",
    response_model=SearchResponse,
    responses={404: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def search(req: SearchRequest, catalog: Catalog = Depends(get_catalog),
           state: AppState = Depends(get_state)) -> dict | SearchResponse:
    t0 = time.perf_counter()
    request_id = uuid.uuid4().hex
    row = catalog.get(req.query.patch_id)
    if row is None:
        raise AppError("PATCH_NOT_FOUND", f"Unknown patch id {req.query.patch_id!r}.", status=404,
                       detail={"patch_id": req.query.patch_id})
    engine = state.get_engine()
    if engine is not None:
        return engine.search(
            req.query.patch_id, req.query.modality, req.target_modality, top_k=req.top_k,
            filters=req.filters.model_dump(), options=req.options.model_dump(),
        )
    validate_ms = (time.perf_counter() - t0) * 1000.0
    raise AppError(
        "INDEX_NOT_BUILT",
        "No retrieval index has been built yet.",
        status=503,
        detail={"request_id": request_id, "trace": _not_built_trace(validate_ms)},
    )


def _json_form(raw: str | None, model, what: str):
    if raw is None or not raw.strip():
        return model()
    try:
        return model.model_validate_json(raw)
    except ValidationError as exc:
        first = exc.errors()[0]
        raise AppError("INVALID_REQUEST", f"Invalid {what}: {'.'.join(map(str, first['loc']))}: {first['msg']}.",
                       status=422) from exc


def get_upload_service(state: AppState):
    """Per-process UploadService (shares the explainer's lazily loaded model and lock)."""
    from app.api.routes.explain import get_explainer
    from app.upload.service import UploadService

    with _upload_lock:
        svc = getattr(state, "upload_service", None)
        if svc is None:
            svc = UploadService(get_explainer(state))
            state.upload_service = svc  # type: ignore[attr-defined]
        return svc


@router.post(
    "/search/upload",
    response_model=UploadSearchResponse,
    responses={413: {"model": ErrorResponse}, 422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
)
def search_upload(
    files: list[UploadFile] = File(..., description="1..13 GeoTIFF files (.tif/.tiff, <= 20 MB each)"),
    target_modality: str = Form(...),
    top_k: int = Form(10),
    filters: str | None = Form(None),
    options: str | None = Form(None),
    state: AppState = Depends(get_state),
) -> dict:
    """Query by an uploaded Sentinel-1 / Sentinel-2 GeoTIFF (SPEC 7.10)."""
    from app.upload.reader import MAX_FILE_BYTES, MAX_FILES, parse_upload

    if target_modality not in ("s1", "s2"):
        raise AppError("INVALID_REQUEST", "target_modality must be 's1' or 's2'.", status=422)
    if not 1 <= top_k <= 50:
        raise AppError("INVALID_REQUEST", "top_k must be between 1 and 50.", status=422)
    if not 1 <= len(files) <= MAX_FILES:
        raise AppError("INVALID_REQUEST", f"Upload between 1 and {MAX_FILES} files (got {len(files)}).", status=422)
    flt = _json_form(filters, SearchFilters, "filters")
    opt = _json_form(options, SearchOptions, "options")
    blobs: list[tuple[str, bytes]] = []
    for f in files:
        name = f.filename or "upload"
        if not name.lower().endswith((".tif", ".tiff")):
            raise AppError("UNSUPPORTED_IMAGE", f"{name}: only .tif / .tiff GeoTIFF files are accepted.", status=422,
                           detail={"file": name})
        data = f.file.read(MAX_FILE_BYTES + 1)
        if len(data) > MAX_FILE_BYTES:
            raise AppError("FILE_TOO_LARGE", f"{name}: larger than the {MAX_FILE_BYTES // (1024 * 1024)} MB limit.",
                           status=413, detail={"file": name})
        blobs.append((name, data))
    t_req = time.perf_counter()
    parsed = parse_upload(blobs)
    del blobs
    engine = state.get_engine()
    if engine is None:
        raise AppError("INDEX_NOT_BUILT", "No retrieval index has been built yet.", status=503)
    svc = get_upload_service(state)
    z, probs, encode_ms, matched = svc.encode(parsed)
    out = engine.search_vector(
        z, parsed.modality, target_modality, top_k=top_k, filters=flt.model_dump(), options=opt.model_dump(),
        query_label_probs=probs, query_lat_lon=parsed.centre_lat_lon, encode_ms=encode_ms,
        encode_note="live model forward (frozen + fine-tuned CROMA, alignment head) on the uploaded image",
        validate_note="; ".join(parsed.checks),
    )
    out["query"] = {"patch_id": None, "modality": parsed.modality}
    out["upload"] = {
        "detected_modality": parsed.modality, "bands": parsed.bands, "assumptions": parsed.assumptions,
        "original_shape": list(parsed.original_shape), "pixel_size_m": parsed.pixel_size_m, "cropped": parsed.cropped,
        "centre_lat_lon": list(parsed.centre_lat_lon) if parsed.centre_lat_lon else None,
        "matched_dataset_patch_id": matched,
    }
    log.info("upload search %s -> %s: %d files, total %.0f ms", parsed.modality, target_modality, len(files),
             (time.perf_counter() - t_req) * 1000.0)
    return out
