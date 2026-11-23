"""Disk-cached PNG previews.

Cache layout: ``artifacts/previews/<modality>/<variant>/<patch_id>_<size>.png``. The client only ever
supplies a patch id that is looked up in the catalog; file paths are built from catalog rows, never
from client input.
"""

from __future__ import annotations

import io
import os
import threading
from pathlib import Path
from typing import Any, Mapping

from app.core.config import Settings
from app.core.errors import AppError
from app.preprocessing.quicklook import VALID_SIZES, VALID_VARIANTS, render_preview

_lock = threading.Lock()
PREVIEW_RENDER_VERSION = "fixed_v2"


def validate_preview_request(modality: str, variant: str, size: int) -> None:
    """Raise AppError(422) for an unknown modality, a variant not valid for it, or a bad size."""
    if modality not in VALID_VARIANTS:
        raise AppError("INVALID_PREVIEW", f"modality must be one of {sorted(VALID_VARIANTS)}.", status=422,
                       detail={"valid": {k: list(v) for k, v in VALID_VARIANTS.items()}})
    if variant not in VALID_VARIANTS[modality]:
        raise AppError("INVALID_PREVIEW", f"Variant {variant!r} is not valid for modality {modality!r}.",
                       status=422, detail={"valid": {k: list(v) for k, v in VALID_VARIANTS.items()}})
    if size not in VALID_SIZES:
        raise AppError("INVALID_PREVIEW", f"size must be one of {list(VALID_SIZES)}.", status=422,
                       detail={"valid_sizes": list(VALID_SIZES)})


def preview_cache_path(settings: Settings, patch_id: str, modality: str, variant: str, size: int) -> Path:
    # "fixed_v2": fixed shared display ranges; PNGs from the old per-image stretch are never served again.
    return settings.previews_dir / PREVIEW_RENDER_VERSION / modality / variant / f"{patch_id}_{size}.png"


def get_preview_png(
    row: Mapping[str, Any], settings: Settings, modality: str, variant: str, size: int
) -> bytes:
    """Return PNG bytes for a catalog row, rendering and caching on first use.

    ``row['patch_id']`` must come from the catalog (ids there are validated against path traversal
    when the dataset paths are resolved).
    """
    validate_preview_request(modality, variant, size)
    path = preview_cache_path(settings, row["patch_id"], modality, variant, size)
    try:
        return path.read_bytes()
    except FileNotFoundError:
        pass
    img = render_preview(row, settings, modality, variant, size)
    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    data = buf.getvalue()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
        with _lock:
            tmp.write_bytes(data)
            os.replace(tmp, path)
    except OSError:
        pass  # cache write failure must not fail the request
    return data
