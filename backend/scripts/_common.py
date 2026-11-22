"""Shared helpers for CLI scripts: make ``app`` importable and resolve settings."""

from __future__ import annotations

import sys
from pathlib import Path

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings, get_settings  # noqa: E402
from app.core.logging import configure_logging, get_logger  # noqa: E402


def init(name: str) -> tuple[Settings, "logging.Logger"]:  # noqa: F821
    settings = get_settings()
    configure_logging(settings.log_level)
    return settings, get_logger(name)


def require_dataset(settings: Settings) -> Path:
    if not settings.dataset_root_exists:
        sys.exit(f"EDI_DATASET_ROOT is not set or does not exist: {settings.dataset_root}")
    return Path(settings.dataset_root)


def write_json(path: Path, payload) -> None:
    import json

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
