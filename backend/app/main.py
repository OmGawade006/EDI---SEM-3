"""FastAPI application factory. ``app`` at module level is the uvicorn entry point."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager
from typing import Any, AsyncIterator

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app import __version__
from app.api.deps import AppState
from app.api.routes import evaluation, explain, health, metadata, nlq, patches, retrieval
from app.core.config import Settings, get_settings
from app.core.errors import AppError, error_envelope
from app.core.logging import configure_logging, get_logger
from app.data.catalog import Catalog

log = get_logger("edi.main")

API_PREFIX = "/api/v1"
_HTTP_CODES = {404: "NOT_FOUND", 405: "METHOD_NOT_ALLOWED", 401: "UNAUTHORIZED", 403: "FORBIDDEN"}


def _json_error(status: int, code: str, message: str, detail: dict[str, Any] | None = None) -> JSONResponse:
    return JSONResponse(status_code=status, content=error_envelope(code, message, detail))


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the app. Pass ``settings`` to override configuration (used by tests)."""
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(settings.log_level)
        state = AppState(settings=settings)
        try:
            state.catalog = Catalog.load(settings)
            log.info("catalog loaded", extra={"source": state.catalog.source,
                                              "n_patches": state.catalog.n_patches,
                                              "active_split": state.catalog.active_split})
        except Exception as exc:  # noqa: BLE001 - API must still start and report via /health
            state.catalog_error = str(exc)
            log.error("catalog failed to load", extra={"error": str(exc)})
        app.state.edi = state
        engine = state.get_engine(force=True)
        if engine is not None:
            log.info("retrieval index loaded", extra={"version": engine.version})
        from app.explainability.service import start_warmup  # lazy: pulls in torch
        app.state.warmup_thread = start_warmup(state)  # background, never blocks startup
        yield

    app = FastAPI(title="EDI cross-modal retrieval API", version=__version__, lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @app.exception_handler(AppError)
    async def _app_error(_: Request, exc: AppError) -> JSONResponse:
        return _json_error(exc.status, exc.code, exc.message, exc.detail)

    @app.exception_handler(RequestValidationError)
    async def _validation_error(_: Request, exc: RequestValidationError) -> JSONResponse:
        errors = [{"loc": [str(p) for p in e.get("loc", ())], "msg": e.get("msg", ""), "type": e.get("type", "")}
                  for e in exc.errors()]
        return _json_error(422, "VALIDATION_ERROR", "Request validation failed.", {"errors": errors})

    @app.exception_handler(StarletteHTTPException)
    async def _http_error(_: Request, exc: StarletteHTTPException) -> JSONResponse:
        code = _HTTP_CODES.get(exc.status_code, "HTTP_ERROR")
        return _json_error(exc.status_code, code, str(exc.detail))

    @app.exception_handler(Exception)
    async def _unhandled(_: Request, exc: Exception) -> JSONResponse:
        log.error("unhandled exception", exc_info=exc)
        return _json_error(500, "INTERNAL_ERROR", "Internal server error.")

    for module in (health, metadata, patches, retrieval, evaluation, explain, nlq):
        app.include_router(module.router, prefix=API_PREFIX)
    return app


app = create_app()

if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:app", host="127.0.0.1", port=8000)
