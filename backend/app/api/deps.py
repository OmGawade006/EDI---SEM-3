"""FastAPI dependencies and shared application state."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any

from fastapi import Request

from app.core.config import Settings
from app.core.errors import AppError
from app.core.logging import get_logger
from app.data.catalog import Catalog
from app.data.metadata import load_era5

log = get_logger("edi.api")

ERA5_COLUMNS = (
    "atmpressure_level", "temperature_s2", "temperature_s1", "wind-u_s2", "wind-u_s1",
    "wind-v_s2", "wind-v_s1", "relhumidity_s2", "relhumidity_s1",
)


@dataclass
class AppState:
    settings: Settings
    catalog: Catalog | None = None
    catalog_error: str | None = None
    engine: Any = None  # app.retrieval.engine.RetrievalEngine | None
    engine_recheck_s: float = 5.0
    _engine_checked: float = field(default=-1e9, repr=False)
    _era5: Any = field(default=None, repr=False)
    _era5_tried: bool = False
    _lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    def get_engine(self, force: bool = False) -> Any:
        """The loaded retrieval engine, or None if no usable index exists.

        Re-checks the artifacts directory at most every ``engine_recheck_s`` seconds, so an index built
        (or switched via active.json) while the API is running is picked up without a restart.
        Never raises.
        """
        now = time.monotonic()
        with self._lock:
            if not force and now - self._engine_checked < self.engine_recheck_s:
                return self.engine
            self._engine_checked = now
            try:
                from app.retrieval.engine import RetrievalEngine, resolve_active_version

                version = resolve_active_version(self.settings)
                if version is None:
                    self.engine = None
                elif self.engine is None or self.engine.version != version:
                    self.engine = RetrievalEngine.load(self.settings, catalog=self.catalog, version=version)
            except Exception as exc:  # noqa: BLE001 - the API must keep serving without an index
                log.warning("retrieval engine unavailable", extra={"error": str(exc)})
                self.engine = None
            return self.engine

    def era5_values(self, patch_id: str) -> dict[str, float] | None:
        """ERA5 columns for a patch (informational, unvalidated). None if unavailable.

        The CSV is read once, lazily, so startup never waits on it.
        """
        with self._lock:
            if not self._era5_tried:
                self._era5_tried = True
                try:
                    self._era5 = load_era5(self.settings.dataset_root) if self.settings.dataset_root else None
                except Exception as exc:  # noqa: BLE001 - ERA5 is optional
                    log.warning("ERA5 unavailable", extra={"error": str(exc)})
                    self._era5 = None
            df = self._era5
        if df is None or patch_id not in df.index:
            return None
        row = df.loc[patch_id]
        return {c: float(row[c]) for c in ERA5_COLUMNS if c in df.columns}


def get_state(request: Request) -> AppState:
    return request.app.state.edi


def get_catalog(request: Request) -> Catalog:
    state: AppState = request.app.state.edi
    if state.catalog is None:
        raise AppError("CATALOG_UNAVAILABLE", "The patch catalog is not loaded.", status=503,
                       detail={"reason": state.catalog_error})
    return state.catalog
