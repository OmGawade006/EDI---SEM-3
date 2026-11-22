"""Application errors and the JSON error envelope.

Envelope (all non-2xx): ``{"error": {"code": str, "message": str, "detail": object|null}}``
"""

from __future__ import annotations

from typing import Any


class AppError(Exception):
    """Domain error carrying an HTTP-friendly status and a stable machine code."""

    def __init__(
        self,
        code: str,
        message: str,
        status: int = 400,
        detail: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.status = status
        self.detail = detail

    def to_envelope(self) -> dict[str, Any]:
        return error_envelope(self.code, self.message, self.detail)


class MissingBandError(AppError):
    """A required raster band file does not exist (e.g. B03 of one S2 patch)."""

    def __init__(self, patch_id: str, band: str) -> None:
        super().__init__(
            "MISSING_BAND",
            f"Band {band} is missing for patch {patch_id}.",
            status=422,
            detail={"patch_id": patch_id, "band": band},
        )
        self.patch_id = patch_id
        self.band = band


def error_envelope(code: str, message: str, detail: dict[str, Any] | None = None) -> dict[str, Any]:
    return {"error": {"code": code, "message": message, "detail": detail}}
