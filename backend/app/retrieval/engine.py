"""Retrieval engine: serves queries by patch_id from a prebuilt index (no encoder forward at request time).

Index directory (``artifacts/index/<version>/``, written by ``scripts/build_index.py``)::

    manifest.json        version, built_at, run_id|null, encoder, embedding ("heads"|"frozen"), dim, backend,
                         n {s1,s2}, label_head (bool), verification_weight|null, rerank_depth, gallery, files{sha256}
    ids.json             {"s1": [patch_id...], "s2": [patch_id...]}  (row order of the vector files)
    s1.faiss|npy, s2.faiss|npy     L2-normalised embeddings
    label_probs_s1.npy, label_probs_s2.npy   (n_mod, 19) float32 predicted BEN-19 probabilities (heads only)
    confidence.json      optional ConfidenceBundle (fitted on VAL by evaluate.py)
    verifier.json        optional {"weight": float, "tuned_on": "val"}
    artifacts/index/active.json  {"version": "..."}  (otherwise the newest manifest wins)

``RetrievalEngine.load(settings)`` returns ``None`` when no usable index exists.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path
from typing import Any, Mapping

import numpy as np

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.data.catalog import Catalog
from app.data.geo import haversine_km
from app.data.labels import BEN19
from app.retrieval.confidence import CONFIDENCE_FILE, ConfidenceBundle, feature_matrix
from app.retrieval.explain import explain_result
from app.retrieval.index import VectorIndex
from app.retrieval.verifier import (
    DEFAULT_RERANK_DEPTH, DEFAULT_WEIGHT, PREDICTION_THRESHOLD, predicted_labels, soft_jaccard,
)
from app.training.data import index_root, labels_to_multihot

log = get_logger("retrieval.engine")

SAME_LOCATION_KM = 1.3
STAGES = ("validate", "encode", "retrieve", "verify", "context", "confidence", "explain", "rank")
MODALITIES = ("s1", "s2")


def _as_dict(obj: Any) -> dict[str, Any]:
    if obj is None:
        return {}
    if isinstance(obj, Mapping):
        return dict(obj)
    if hasattr(obj, "model_dump"):
        return obj.model_dump()
    return dict(vars(obj))


def resolve_active_version(settings: Settings) -> str | None:
    root = index_root(settings)
    active = root / "active.json"
    if active.is_file():
        try:
            v = json.loads(active.read_text(encoding="utf-8")).get("version")
            if v and (root / v / "manifest.json").is_file():
                return str(v)
        except (OSError, ValueError):
            pass
    best: tuple[str, str] | None = None
    if root.is_dir():
        for d in root.iterdir():
            m = d / "manifest.json"
            if m.is_file():
                try:
                    built = str(json.loads(m.read_text(encoding="utf-8")).get("built_at", ""))
                except (OSError, ValueError):
                    continue
                if best is None or built > best[0]:
                    best = (built, d.name)
    return best[1] if best else None


class RetrievalEngine:
    """Loaded index + catalog metadata. Thread-safe for reads (all state is immutable after load)."""

    def __init__(self, directory: Path, manifest: dict[str, Any], catalog: Catalog) -> None:
        self.directory = directory
        self.manifest = manifest
        self.catalog = catalog
        self.version: str = manifest["version"]
        self.built_at: str = manifest["built_at"]
        ids = json.loads((directory / "ids.json").read_text(encoding="utf-8"))
        self.ids: dict[str, list[str]] = {m: list(ids[m]) for m in MODALITIES}
        self.pos: dict[str, dict[str, int]] = {m: {p: i for i, p in enumerate(self.ids[m])} for m in MODALITIES}
        self.index: dict[str, VectorIndex] = {m: VectorIndex.load(directory / m) for m in MODALITIES}
        for m in MODALITIES:
            if self.index[m].ntotal != len(self.ids[m]):
                raise ValueError(f"index {m}: {self.index[m].ntotal} vectors but {len(self.ids[m])} ids")
        self.vectors = {m: self.index[m].vectors() for m in MODALITIES}
        self.label_probs: dict[str, np.ndarray] | None = None
        if manifest.get("label_head"):
            self.label_probs = {m: np.load(directory / f"label_probs_{m}.npy") for m in MODALITIES}
        w = manifest.get("verification_weight")
        self.weight_tuned = w is not None
        self.weight = float(w) if w is not None else DEFAULT_WEIGHT
        self.depth = int(manifest.get("rerank_depth", DEFAULT_RERANK_DEPTH))
        self.confidence = ConfidenceBundle.load(directory / CONFIDENCE_FILE)
        # gallery metadata (catalog rows) per modality
        self.meta: dict[str, dict[str, Any]] = {m: self._gallery_meta(m) for m in MODALITIES}

    # ---- construction ----
    def _gallery_meta(self, m: str) -> dict[str, Any]:
        rows = [self.catalog.get(p) for p in self.ids[m]]
        if any(r is None for r in rows):
            raise ValueError(f"index {m} contains patch ids that are not in the catalog")
        n = len(rows)
        y = np.zeros((n, len(BEN19)), dtype=np.float32)
        has = np.zeros(n, dtype=bool)
        for i, r in enumerate(rows):
            mh = labels_to_multihot(r.get("labels_19"))
            if mh is not None:
                y[i], has[i] = mh, True
        return {
            "rows": rows, "y": y, "has_labels": has,
            "lat": np.array([r["lat"] for r in rows]), "lon": np.array([r["lon"] for r in rows]),
            "season": np.array([r.get("season") or "" for r in rows], dtype=object),
            "cz": np.array([int(r["climatezone"]) for r in rows]),
        }

    @classmethod
    def load(cls, settings: Settings, catalog: Catalog | None = None, version: str | None = None) -> "RetrievalEngine | None":
        """Load the active index (or ``version``). Returns None if there is none or it is unusable."""
        version = version or resolve_active_version(settings)
        if version is None:
            return None
        directory = index_root(settings) / version
        try:
            manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
            cat = catalog if catalog is not None else Catalog.load(settings)
            return cls(directory, manifest, cat)
        except Exception as exc:  # noqa: BLE001 - an unusable index must not crash the API
            log.warning("retrieval index %s could not be loaded: %s", version, exc)
            return None

    # ---- status for /metadata ----
    def component_status(self) -> dict[str, dict[str, str]]:
        """Component ids -> {"status": "available"|"not_built", "note": ...} for the API status registry."""
        m = self.manifest
        return {
            "encoder": {"status": "available", "note": f"{m.get('encoder')} ({m.get('embedding')} embeddings, dim {m.get('dim')})"},
            "index": {"status": "available", "note": f"{self.version}: S1 {len(self.ids['s1'])}, S2 {len(self.ids['s2'])} patches ({self.index['s1'].backend})"},
            "semantic_verifier": (
                {"status": "available", "note": "label head on aligned embeddings; weight " + ("tuned on VAL" if self.weight_tuned else "default (untuned)")}
                if self.label_probs is not None else {"status": "not_built", "note": "index built from frozen embeddings (no label head)"}
            ),
            "confidence": (
                {"status": "available", "note": "logistic regression fitted on VAL"} if self.confidence is not None
                else {"status": "not_built", "note": "confidence.json missing"}
            ),
            "explainer": {"status": "available", "note": "deterministic template"},
        }

    # ---- search ----
    def search(
        self,
        query_patch_id: str,
        query_modality: str,
        target_modality: str,
        top_k: int = 10,
        filters: Any = None,
        options: Any = None,
    ) -> dict[str, Any]:
        """Run one query. Returns the SPEC section 4 success dict (plus per-stage ``trace`` timings).

        Raises AppError: INVALID_REQUEST (422), PATCH_NOT_FOUND (404), QUERY_MODALITY_UNAVAILABLE (422)."""
        stages: dict[str, dict[str, Any]] = {
            s: {"name": s, "status": "skipped", "ms": None, "note": None} for s in STAGES
        }

        def done(name: str, t0: float, note: str | None = None) -> None:
            stages[name].update(status="executed", ms=round((time.perf_counter() - t0) * 1000, 3), note=note)

        def skip(name: str, note: str) -> None:
            stages[name].update(status="skipped", ms=None, note=note)

        # ---- validate
        t0 = time.perf_counter()
        f, o = _as_dict(filters), _as_dict(options)
        if query_modality not in MODALITIES or target_modality not in MODALITIES:
            raise AppError("INVALID_REQUEST", "modality must be 's1' or 's2'.", status=422)
        if not 1 <= int(top_k) <= 50:
            raise AppError("INVALID_REQUEST", "top_k must be between 1 and 50.", status=422)
        top_k = int(top_k)
        qrow = self.catalog.get(query_patch_id)
        if qrow is None:
            raise AppError("PATCH_NOT_FOUND", f"Unknown patch {query_patch_id!r}.", status=404)
        qpos = self.pos[query_modality].get(query_patch_id)
        if qpos is None:
            raise AppError(
                "QUERY_MODALITY_UNAVAILABLE",
                f"Patch {query_patch_id} has no usable {query_modality.upper()} features in this index.",
                status=422, detail={"patch_id": query_patch_id, "modality": query_modality},
            )
        want_verify = bool(o.get("semantic_verification", True))
        want_explain = bool(o.get("explain", True))
        exclude_same = bool(f.get("exclude_same_location", True))
        done("validate", t0)

        # ---- encode (cached embedding lookup; the heads were applied when the index was built)
        t0 = time.perf_counter()
        qvec = self.vectors[query_modality][qpos][None, :]
        done("encode", t0, "cached embedding lookup; no encoder forward at request time")

        return self._finish(
            stages, qvec, query_modality, target_modality, top_k, f, o,
            q_patch_id=query_patch_id, q_lat=qrow["lat"], q_lon=qrow["lon"], q_labels=qrow.get("labels_19"),
            p_q=self.label_probs[query_modality][qpos] if self.label_probs is not None else None, self_pos=qpos,
        )

    def search_vector(
        self,
        query_vec: Any,
        query_modality: str,
        target_modality: str,
        top_k: int = 10,
        filters: Any = None,
        options: Any = None,
        *,
        query_label_probs: Any = None,
        query_lat_lon: tuple[float, float] | None = None,
        encode_ms: float | None = None,
        encode_note: str = "query embedding computed by the encoder",
        validate_note: str | None = None,
    ) -> dict[str, Any]:
        """Search with an embedding that is not a dataset patch (e.g. an uploaded image), SPEC 7.10.

        ``query_vec`` is an L2-normalised embedding in the index space (``dim`` floats). ``query_label_probs`` are the
        label head's probabilities for it (for semantic verification); ``query_lat_lon`` enables the distance filters.
        Without a location the same-location exclusion / max_distance_km filters are skipped (noted in the trace).
        The result's ``query.patch_id`` is None. Raises AppError INVALID_REQUEST (422) on bad arguments."""
        stages: dict[str, dict[str, Any]] = {
            s: {"name": s, "status": "skipped", "ms": None, "note": None} for s in STAGES
        }
        t0 = time.perf_counter()
        f, o = _as_dict(filters), _as_dict(options)
        if query_modality not in MODALITIES or target_modality not in MODALITIES:
            raise AppError("INVALID_REQUEST", "modality must be 's1' or 's2'.", status=422)
        if not 1 <= int(top_k) <= 50:
            raise AppError("INVALID_REQUEST", "top_k must be between 1 and 50.", status=422)
        top_k = int(top_k)
        qvec = np.asarray(query_vec, dtype=np.float32).reshape(1, -1)
        dim = self.vectors[target_modality].shape[1]
        if qvec.shape[1] != dim or not np.isfinite(qvec).all():
            raise AppError("INVALID_REQUEST", f"query embedding must be {dim} finite floats.", status=422)
        p_q = None
        if query_label_probs is not None and self.label_probs is not None:
            p_q = np.asarray(query_label_probs, dtype=np.float32).reshape(-1)
        stages["validate"].update(status="executed", ms=round((time.perf_counter() - t0) * 1000, 3), note=validate_note)
        stages["encode"].update(status="executed", ms=None if encode_ms is None else round(float(encode_ms), 3),
                                note=encode_note)
        lat, lon = (query_lat_lon if query_lat_lon is not None else (None, None))
        return self._finish(stages, qvec, query_modality, target_modality, top_k, f, o,
                            q_patch_id=None, q_lat=lat, q_lon=lon, q_labels=None, p_q=p_q, self_pos=None)

    def _finish(
        self,
        stages: dict[str, dict[str, Any]],
        qvec: np.ndarray,
        query_modality: str,
        target_modality: str,
        top_k: int,
        f: dict[str, Any],
        o: dict[str, Any],
        *,
        q_patch_id: str | None,
        q_lat: float | None,
        q_lon: float | None,
        q_labels: Any,
        p_q: np.ndarray | None,
        self_pos: int | None,
    ) -> dict[str, Any]:
        """Everything after the query embedding is known: context, retrieve, verify, rank, confidence, explain."""

        def done(name: str, t0: float, note: str | None = None) -> None:
            stages[name].update(status="executed", ms=round((time.perf_counter() - t0) * 1000, 3), note=note)

        def skip(name: str, note: str) -> None:
            stages[name].update(status="skipped", ms=None, note=note)

        want_verify = bool(o.get("semantic_verification", True))
        want_explain = bool(o.get("explain", True))
        exclude_same = bool(f.get("exclude_same_location", True))
        has_loc = q_lat is not None and q_lon is not None

        # ---- context: user filters + same-location exclusion -> allow mask
        t0 = time.perf_counter()
        gm = self.meta[target_modality]
        n_g = len(self.ids[target_modality])
        allow = np.ones(n_g, dtype=bool)
        applied: list[str] = []
        no_loc: list[str] = []
        need_dist = (exclude_same or f.get("max_distance_km") is not None) and has_loc
        dist = haversine_km(q_lat, q_lon, gm["lat"], gm["lon"]) if need_dist else None
        if exclude_same:
            if has_loc:
                allow &= dist > SAME_LOCATION_KM
                applied.append("exclude_same_location")
            else:
                no_loc.append("exclude_same_location")
        if f.get("max_distance_km") is not None:
            if has_loc:
                allow &= dist <= float(f["max_distance_km"])
                applied.append("max_distance_km")
            else:
                no_loc.append("max_distance_km")
        if f.get("season"):
            allow &= np.isin(gm["season"], list(f["season"]))
            applied.append("season")
        if f.get("climatezone"):
            allow &= np.isin(gm["cz"], [int(c) for c in f["climatezone"]])
            applied.append("climatezone")
        if query_modality == target_modality and self_pos is not None:
            allow[self.pos[target_modality][q_patch_id]] = False  # never return the query itself
        note = "applied: " + (", ".join(applied) if applied else "none")
        if no_loc:
            note += "; skipped (query has no location): " + ", ".join(no_loc)
        done("context", t0, note)

        # ---- retrieve
        t0 = time.perf_counter()
        depth = max(top_k, self.depth)
        scores, idx = self.index[target_modality].search(qvec, depth, allow)
        sim, cand = scores[0].astype(np.float64), idx[0]
        done("retrieve", t0, f"exact inner-product search ({self.index[target_modality].backend}); {len(cand)} candidates")

        # ---- verify
        sem: np.ndarray | None = None
        fused: np.ndarray | None = None
        pred_names: list[str] | None = None
        if p_q is not None:
            pred_names = predicted_labels(p_q, BEN19, PREDICTION_THRESHOLD)
        if not want_verify:
            skip("verify", "disabled by request")
        elif self.label_probs is None or p_q is None:
            skip("verify", "index has no label head (frozen embeddings)")
        elif len(cand) == 0:
            skip("verify", "no candidates")
        else:
            t0 = time.perf_counter()
            sem = soft_jaccard(p_q[None, :], gm["y"][cand])[0]
            sem = np.where(gm["has_labels"][cand], sem, 0.0)
            fused = sim + self.weight * sem
            done("verify", t0, f"weight {self.weight:g} ({'tuned on VAL' if self.weight_tuned else 'default, untuned'})")

        # ---- rank (re-order by fused score when verification ran)
        t0 = time.perf_counter()
        order = np.argsort(-(fused if fused is not None else sim), kind="stable")
        cand, sim = cand[order], sim[order]
        if sem is not None:
            sem, fused = sem[order], fused[order]
        done("rank", t0)
        n_out = min(top_k, len(cand))

        # ---- confidence
        probs: np.ndarray | None = None
        calibrated_model = None
        if self.confidence is None:
            skip("confidence", "no confidence model (confidence.json) in this index")
        elif n_out == 0:
            skip("confidence", "no candidates")
        else:
            t0 = time.perf_counter()
            calibrated_model = self.confidence.pick(sem is not None)
            score = fused if fused is not None else sim
            nxt = np.concatenate([score[1:], score[-1:]])
            margin = score - nxt
            ranks = np.arange(1, len(cand) + 1, dtype=np.float64)
            X = feature_matrix(sim, sem, ranks, margin, with_semantic=sem is not None)
            probs = calibrated_model.predict_proba(X)
            done("confidence", t0, "with_semantic" if sem is not None else "no_semantic")

        # ---- assemble results (+ explain)
        t0 = time.perf_counter()
        q_set = set(q_labels) if q_labels is not None else None
        results: list[dict[str, Any]] = []
        for i in range(n_out):
            g = int(cand[i])
            row = gm["rows"][g]
            c_labels = row.get("labels_19")
            ref = q_set if q_set is not None else (set(pred_names) if pred_names is not None else None)
            shared = [lab for lab in BEN19 if ref is not None and c_labels and lab in ref and lab in c_labels]
            p_rel = float(probs[i]) if probs is not None else None
            item = {
                "rank": i + 1,
                "patch_id": row["patch_id"],
                "modality": target_modality,
                "lat": float(row["lat"]),
                "lon": float(row["lon"]),
                "labels_19": c_labels,
                "scores": {
                    "similarity": float(sim[i]),
                    "semantic": float(sem[i]) if sem is not None and gm["has_labels"][g] else None,
                    "fused": float(fused[i]) if fused is not None else None,
                },
                "confidence": {"p_relevant": p_rel, "calibrated": True} if p_rel is not None else None,
                "evidence": {"shared_labels": shared, "predicted_query_labels": pred_names},
                "explanation": None,
            }
            if want_explain:
                item["explanation"] = explain_result(
                    rank=i + 1, query_modality=query_modality, target_modality=target_modality,
                    similarity=float(sim[i]), semantic=item["scores"]["semantic"], shared_labels=shared,
                    predicted_query_labels=pred_names, p_relevant=p_rel, calibrated=True,
                    distance_km=float(haversine_km(q_lat, q_lon, row["lat"], row["lon"])) if has_loc else None,
                )
            results.append(item)
        if want_explain:
            done("explain", t0, "deterministic template")
        else:
            skip("explain", "disabled by request")

        return {
            "request_id": uuid.uuid4().hex,
            "mode": "same_modal" if query_modality == target_modality else "cross_modal",
            "query": {"patch_id": q_patch_id, "modality": query_modality},
            "target_modality": target_modality,
            "results": results,
            "trace": {"stages": [stages[s] for s in STAGES]},
            "index": {"version": self.version, "built_at": self.built_at},
        }
