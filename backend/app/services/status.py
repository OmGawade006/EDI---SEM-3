"""Component / source status registry (SPEC section 4 ``/metadata``).

Everything unbuilt reports ``not_built``; nothing here claims a trained or measured component.
"""

from __future__ import annotations

import json
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.data.cache import CacheLayout
from app.data.catalog import Catalog

log = get_logger("edi.status")

INDEX_NOT_BUILT_REASON = "index not built"

_NOT_BUILT: tuple[tuple[str, str, str], ...] = (
    ("encoder", "Cross-modal encoder", "No encoder has been trained."),
    ("index", "Retrieval index", "No embeddings exist, so no index has been built."),
    ("semantic_verifier", "Semantic verifier", "Depends on the encoder; not built."),
    ("confidence", "Confidence calibration", "Needs retrieval results to calibrate against; not built."),
    ("explainer", "Explainer", "Needs retrieval results to explain; not built."),
    ("reranker", "Reranker", "Not built."),
)

SOURCES: list[dict[str, str]] = [
    {"id": "sentinel1", "status": "trusted",
     "note": "Sentinel-1 VV/VH, 120x120 float32 dB. Two scene folders contain a nested duplicate and are read directly only."},
    {"id": "sentinel2", "status": "trusted",
     "note": "Sentinel-2 L2A, 12 bands (no B10). One patch has no B03 and is excluded from optical use."},
    {"id": "bigearthnet_labels", "status": "trusted",
     "note": "BigEarthNet CORINE labels (43 raw classes), identical for S1 and S2 in the audited sample. "
             "The 43 to 19 class mapping is not yet checked against the official repository."},
    {"id": "worldcover", "status": "quarantined",
     "note": "Misaligned with Sentinel-2 (centre offset median 1.47 km, 0 of 300 sampled within 10 m). "
             "Never used as ground truth or as a verifier."},
    {"id": "dem", "status": "excluded", "note": "Excluded: misaligned in a prior audit."},
    {"id": "era5", "status": "unvalidated", "note": "ERA5 weather values are shown for information only."},
]

KNOWN_ISSUES: list[dict[str, str]] = [
    {"id": "split_leakage",
     "title": "Original split leaks locations",
     "detail": "116 identical locations span the original train/val/test splits, and 214 of 800 test patches "
               "have a train patch centre within 1.3 km. A location-grouped split (grouped_v1) is used instead "
               "when built; the original files are never modified."},
    {"id": "worldcover_misaligned",
     "title": "WorldCover is misaligned",
     "detail": "WorldCover rasters and CSV do not line up with Sentinel-2 (centre offset median 1.47 km, "
               "0 of 300 sampled within 10 m), so WorldCover is quarantined."},
    {"id": "dem_excluded",
     "title": "DEM excluded",
     "detail": "The elevation data was found misaligned in a prior audit and is not used."},
    {"id": "missing_b03",
     "title": "One patch has no B03 band",
     "detail": "Patch S2A_MSIL2A_20170613T101031_12_84 (original test split) has no Sentinel-2 B03 file. "
               "It is flagged missing_band_B03 and excluded from optical use."},
    {"id": "nested_s1_duplicates",
     "title": "Nested duplicate Sentinel-1 folders",
     "detail": "S1A_IW_GRDH_1SDV_20170613T165043_33UUP_67_49 and S1A_IW_GRDH_1SDV_20170617T064659_29UPU_44_6 "
               "each contain a nested duplicate sub-folder; files are always read directly inside "
               "sentinel-1/<id>/."},
    {"id": "era5_unvalidated",
     "title": "ERA5 is unvalidated",
     "detail": "ERA5 weather columns have not been validated and are informational only."},
    {"id": "label_mapping_unverified",
     "title": "BigEarthNet-19 mapping unverified",
     "detail": "The 43 to 19 class mapping was written from memory and has not been checked against the "
               "official BigEarthNet repository."},
]

_MODALITIES = ("s1", "s2")


def retrieval_modes(engine: Any = None) -> list[dict[str, Any]]:
    """The four modes. A mode is supported when the loaded index holds vectors for both its modalities."""
    have = {m: bool(engine is not None and engine.ids.get(m)) for m in _MODALITIES}
    out: list[dict[str, Any]] = []
    for q in _MODALITIES:
        for t in _MODALITIES:
            if engine is None:
                ok, reason = False, INDEX_NOT_BUILT_REASON
            elif not have[q]:
                ok, reason = False, f"index has no {q.upper()} vectors"
            elif not have[t]:
                ok, reason = False, f"index has no {t.upper()} vectors"
            else:
                ok, reason = True, None
            out.append({"query": q, "target": t, "kind": "same_modal" if q == t else "cross_modal",
                        "supported": ok, "reason": reason})
    return out


def _features_component(settings: Settings, engine: Any) -> dict[str, str]:
    """Encoder is available when extracted features exist (valid rows in features/<encoder>/meta.json)."""
    base = {"id": "encoder", "name": "Cross-modal encoder"}
    if engine is not None:
        note = engine.component_status()["encoder"]["note"]
        return {**base, "status": "available", "note": note}
    root = settings.artifacts_dir / "features"
    found: list[str] = []
    if root.is_dir():
        for d in sorted(root.iterdir()):
            meta = d / "meta.json"
            if not meta.is_file():
                continue
            try:
                m = json.loads(meta.read_text(encoding="utf-8"))
                v1, v2 = int(m.get("valid_s1") or 0), int(m.get("valid_s2") or 0)
            except (OSError, ValueError, TypeError):
                continue
            if v1 or v2:
                found.append(f"{d.name}: {v1} S1 and {v2} S2 embeddings")
    if found:
        return {**base, "status": "available",
                "note": "Frozen features extracted (" + "; ".join(found) + "). Not yet indexed."}
    return {**base, "status": "not_built", "note": "No encoder has been trained."}


def _cache_component(settings: Settings) -> dict[str, str]:
    base = {"id": "preprocessing_cache", "name": "Preprocessed array cache"}
    index = CacheLayout(settings.cache_dir).index_path
    if not index.is_file():
        return {**base, "status": "not_built", "note": "No cache index found under artifacts/cache."}
    note = "Cache index present."
    try:
        import pandas as pd

        df = pd.read_parquet(index, columns=["status"])
        done = int((df["status"] == "done").sum())
        note = f"Cache index present: {done} of {len(df)} rows done (may be partial)."
    except Exception as exc:  # noqa: BLE001 - status must never raise
        log.warning("could not read cache index", extra={"error": str(exc)})
    return {**base, "status": "available", "note": note}


def _explainer_component(settings: Settings, name: str, default_note: str,
                         live: dict[str, str] | None) -> dict[str, str]:
    """Explainer = template explanations (engine) + visual explanations (POST /explain, SPEC 7.8)."""
    base = {"id": "explainer", "name": name}
    template = live["note"] if live else None
    try:
        from app.explainability.model import ExplainerPaths

        reason = ExplainerPaths.resolve(settings).unavailable_reason()
    except Exception as exc:  # noqa: BLE001 - status must never raise
        reason = f"explainer check failed: {exc}"
    if reason is None:
        note = ("Visual explanations available (POST /explain): Integrated Gradients, Grad x Input, Occlusion; "
                "models load on the first request (CPU, seconds per explanation).")
        if template:
            note = f"{template}; {note}"
        return {**base, "status": "available", "note": note}
    if live:
        return {**base, "status": live["status"], "note": f"{template}. Visual explanations unavailable: {reason}"}
    return {**base, "status": "not_built", "note": default_note}


def component_statuses(settings: Settings, catalog: Catalog | None, engine: Any = None) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if catalog is not None:
        note = (f"Loaded from {catalog.source}: {catalog.n_patches} patches, "
                f"{catalog.labels_loaded} with labels.")
        out.append({"id": "catalog", "name": "Patch catalog", "status": "available", "note": note})
    else:
        out.append({"id": "catalog", "name": "Patch catalog", "status": "not_built",
                    "note": "Catalog could not be loaded."})
    if settings.grouped_split_dir.is_dir():
        out.append({"id": "grouped_split", "name": "Location-grouped split", "status": "available",
                    "note": "grouped_v1 (seed 42, 80/10/10, no pair within 1.3 km across splits)."})
    else:
        out.append({"id": "grouped_split", "name": "Location-grouped split", "status": "not_built",
                    "note": "grouped_v1 not built; the original (leaky) split is active."})
    out.append(_cache_component(settings))
    live = engine.component_status() if engine is not None else {}
    for cid, name, note in _NOT_BUILT:
        if cid == "encoder":
            out.append(_features_component(settings, engine))
        elif cid == "reranker":
            if engine is not None and engine.label_probs is not None:
                out.append({"id": cid, "name": name, "status": "available",
                            "note": "Fused scoring (similarity + weighted semantic agreement) re-ranks the top candidates."})
            else:
                out.append({"id": cid, "name": name, "status": "not_built",
                            "note": "Needs an index with a label head for fused scoring."
                            if engine is not None else note})
        elif cid == "explainer":
            out.append(_explainer_component(settings, name, note, live.get(cid)))
        elif cid in live:
            out.append({"id": cid, "name": name, "status": live[cid]["status"], "note": live[cid]["note"]})
        else:
            out.append({"id": cid, "name": name, "status": "not_built", "note": note})
    out.append(_nl_query_component(settings, engine))
    return out


def _nl_query_component(settings: Settings, engine: Any) -> dict[str, str]:
    """Natural-language query (SPEC 7.9): keyword parser is always there; searching needs an index with label head."""
    from app.nlq.service import llm_status_note

    base = {"id": "nl_query", "name": "Natural-language query"}
    note = f"keyword parser always; {llm_status_note(settings)}"
    if engine is None or getattr(engine, "label_probs", None) is None:
        return {**base, "status": "not_built",
                "note": f"{note}. Search needs a retrieval index with a label head."}
    return {**base, "status": "available", "note": note}
