"""Explanation service: lazily loads the live model + cache once, serves explanations (SPEC 7.8)."""

from __future__ import annotations

import io
import os
import threading
import time
from typing import Any

import numpy as np
import torch
from PIL import Image

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.explainability import faithfulness as faith
from app.explainability import render, saliency
from app.explainability.model import ExplainerPaths, LiveModel, PatchStore
from app.preprocessing.quicklook import percentile_stretch

log = get_logger("edi.explain")

PREVIEW_VARIANT = {"s1": "composite", "s2": "rgb"}
METHOD_LABELS = {
    "gradxinput": "Grad x Input", "integrated_gradients": "Integrated Gradients", "occlusion": "Occlusion",
}
READING = ("Bright areas raised the match score the most. Each map explains one image while the other image is "
           "held fixed; negative contributions are not drawn.")


def cache_preview(raw: np.ndarray, modality: str, size: int = render.OUT_SIZE) -> Image.Image:
    """Quick-look rebuilt from the cache array (same band recipe as app.preprocessing.quicklook)."""
    if modality == "s1":
        vv, vh = raw[0], raw[1]
        chans = [vv, vh, vv - vh]
    else:  # cache order B01,B02,B03,B04,...: RGB = B04, B03, B02
        chans = [raw[3], raw[2], raw[1]]
    arr = (np.stack([percentile_stretch(c) for c in chans], -1) * 255.0 + 0.5).astype(np.uint8)
    return Image.fromarray(arr, "RGB").resize((size, size), Image.Resampling.BICUBIC)


class ExplainerService:
    """One instance per API process. ``explain`` is serialised by a lock (2-core CPU, one model copy)."""

    def __init__(self, settings: Settings, catalog: Any = None, threads: int = 4) -> None:
        self.settings = settings
        self.catalog = catalog
        self.threads = threads
        self.paths = ExplainerPaths.resolve(settings)
        self._model: LiveModel | None = None
        self._store: PatchStore | None = None
        self._lock = threading.Lock()

    # ---- availability
    def unavailable_reason(self) -> str | None:
        self.paths = ExplainerPaths.resolve(self.settings)
        return self.paths.unavailable_reason()

    @property
    def loaded(self) -> bool:
        return self._model is not None

    def _ensure(self) -> tuple[LiveModel, PatchStore]:
        if self._model is None:
            reason = self.unavailable_reason()
            if reason is not None:
                raise AppError("EXPLAINER_UNAVAILABLE", "Visual explanations are not available: " + reason,
                               status=503, detail={"reason": reason})
            t0 = time.perf_counter()
            try:
                self._store = PatchStore(self.settings.cache_dir)
                self._model = LiveModel.load(self.paths, threads=self.threads)
            except AppError:
                raise
            except Exception as exc:  # noqa: BLE001 - surface as 503, never a 500
                self._model = self._store = None
                raise AppError("EXPLAINER_UNAVAILABLE", f"The explainer models could not be loaded: {exc}", status=503,
                               detail={"reason": str(exc)}) from exc
            log.info("explainer loaded in %.1fs", time.perf_counter() - t0)
        return self._model, self._store  # type: ignore[return-value]

    # ---- helpers
    def base_preview(self, patch_id: str, modality: str, raw: np.ndarray) -> Image.Image:
        row = self.catalog.get(patch_id) if self.catalog is not None else None
        if row is not None:
            try:
                from app.services.previews import get_preview_png

                png = get_preview_png(row, self.settings, modality, PREVIEW_VARIANT[modality], render.OUT_SIZE)
                return Image.open(io.BytesIO(png)).convert("RGB")
            except Exception as exc:  # noqa: BLE001 - dataset may be unreachable; the cache has the same pixels
                log.info("preview from dataset failed (%s); using the cache", exc)
        return cache_preview(raw, modality)

    # ---- main entry
    def explain(self, query: tuple[str, str], candidate: tuple[str, str], method: str = "integrated_gradients",
                with_faithfulness: bool = False) -> dict[str, Any]:
        if method not in saliency.METHODS:
            raise AppError("INVALID_METHOD", f"method must be one of {list(saliency.METHODS)}.", status=422)
        t0 = time.perf_counter()
        with self._lock:
            model, store = self._ensure()
            (q_id, q_mod), (c_id, c_mod) = query, candidate
            raw = {"q": store.raw(q_id, q_mod), "c": store.raw(c_id, c_mod)}
            u = {"q": model.to_u(q_mod, raw["q"])[0], "c": model.to_u(c_mod, raw["c"])[0]}
            score = model.pair_score(q_mod, u["q"], c_mod, u["c"])
            sides = {"q": (q_mod, c_mod, "c"), "c": (c_mod, q_mod, "q")}
            maps, out_sides, fa = {}, {}, {}
            for key, (mod, other_mod, other_key) in sides.items():
                fn = model.score_fn(mod, other_mod, u[other_key])
                base = model.baseline(mod)
                m = saliency.compute(method, fn, u[key], base)
                maps[key] = m
                if with_faithfulness:
                    fa[key] = faith.faithfulness(fn, u[key], base, m)
                pid = q_id if key == "q" else c_id
                preview = self.base_preview(pid, mod, raw[key])
                out_sides[key] = {
                    "heatmap_png": render.data_uri(render.heatmap_image(m)),
                    "overlay_png": render.data_uri(render.overlay_image(m, preview)),
                    "top_regions": render.top_regions(m),
                }
        faithfulness = None
        if with_faithfulness:
            faithfulness = {
                "deletion_auc": _nn(fa["c"]["deletion_auc"]), "insertion_auc": _nn(fa["c"]["insertion_auc"]),
                "query_deletion_auc": _nn(fa["q"]["deletion_auc"]), "query_insertion_auc": _nn(fa["q"]["insertion_auc"]),
                "steps": fa["c"]["steps"], "side": "candidate",
            }
        return {
            "method": method, "score": float(score), "query": out_sides["q"], "candidate": out_sides["c"],
            "faithfulness": faithfulness, "runtime_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "note": f"{METHOD_LABELS[method]}. {READING}",
        }


def _nn(v: float) -> float | None:
    """JSON-safe float: NaN -> None."""
    return None if v is None or not np.isfinite(v) else float(v)


# ---- startup warm-up (never blocks the API; lazy loading stays the fallback)
def warmup_enabled() -> bool:
    """EDI_WARMUP_MODELS (default true); 0/false/no/off disable the background model load."""
    return os.environ.get("EDI_WARMUP_MODELS", "true").strip().lower() not in {"0", "false", "no", "off", ""}


def start_warmup(state: Any) -> threading.Thread | None:
    """Load the shared LiveModel in a daemon thread. Returns the thread, or None when warm-up is disabled.

    Failures are logged and swallowed: ``_ensure`` leaves the model unset, so the first real request retries lazily
    and reports the usual EXPLAINER_UNAVAILABLE error.
    """
    if not warmup_enabled():
        log.info("model warm-up disabled (EDI_WARMUP_MODELS)")
        return None

    def _run() -> None:
        t0 = time.perf_counter()
        try:
            from app.api.routes.explain import get_explainer

            svc = get_explainer(state)
            reason = svc.unavailable_reason()
            if reason is not None:
                log.info("model warm-up skipped: %s", reason)
                return
            with svc._lock:  # noqa: SLF001 - same lock the explainer and upload service hold
                svc._ensure()  # noqa: SLF001
            log.info("model warm-up ready in %.1fs", time.perf_counter() - t0)
            # One throwaway Grad x Input pass: PyTorch initialises its CPU kernels on the first backward, which
            # otherwise costs the first real explanation ~30 s. Uses the first catalog patch; failures are ignored.
            try:
                catalog = getattr(state, "catalog", None)
                _, rows = catalog.query(split=None, label=None, season=None, q=None, limit=1, offset=0)
                pid = rows[0]["patch_id"]
                t1 = time.perf_counter()
                svc.explain((pid, "s1"), (pid, "s2"), method="gradxinput")
                log.info("model warm-up: first gradient pass done in %.1fs", time.perf_counter() - t1)
            except Exception as exc:  # noqa: BLE001
                log.info("model warm-up: gradient pre-pass skipped (%s)", exc)
        except Exception as exc:  # noqa: BLE001 - lazy loading and its error messages remain
            log.warning("model warm-up failed (%s); models will load lazily on first use", exc)

    thread = threading.Thread(target=_run, name="edi-model-warmup", daemon=True)
    thread.start()
    return thread
