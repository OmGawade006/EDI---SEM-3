"""Locate and load the active evaluation report (``artifacts/eval/<id>/report.json``).

The report is the only source of numbers shown anywhere. Selection order:
1. the ``eval_id`` named in the active index manifest (``artifacts/index/<version>/manifest.json``),
2. otherwise the newest ``report.json`` by modification time.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.core.config import Settings
from app.core.logging import get_logger
from app.training.data import eval_dir, index_root

log = get_logger("edi.evaluation")

UNAVAILABLE: dict[str, Any] = {
    "available": False, "run_id": None, "encoder": None, "hardware": None,
    "modes": [], "ablation": [], "confidence": None,
}


def _read_json(path: Path) -> dict[str, Any] | None:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _manifest_eval_id(settings: Settings, engine: Any) -> str | None:
    if engine is not None:
        return (engine.manifest or {}).get("eval_id")
    root = index_root(settings)
    active = _read_json(root / "active.json")
    version = active.get("version") if active else None
    if not version:
        return None
    manifest = _read_json(root / str(version) / "manifest.json")
    return manifest.get("eval_id") if manifest else None


def find_report_path(settings: Settings, engine: Any = None) -> Path | None:
    root = eval_dir(settings)
    eval_id = _manifest_eval_id(settings, engine)
    # eval_id comes from our own manifest, but never let it escape the eval directory
    if eval_id and "/" not in str(eval_id) and "\\" not in str(eval_id) and str(eval_id) not in {".", ".."}:
        p = root / str(eval_id) / "report.json"
        if p.is_file():
            return p
    if not root.is_dir():
        return None
    # explanations_* directories hold the faithfulness report (SPEC 7.8), not a retrieval evaluation
    reports = [p for p in root.glob("*/report.json") if p.is_file() and not p.parent.name.startswith("explanations_")]
    return max(reports, key=lambda p: p.stat().st_mtime) if reports else None


def load_explanations_block(settings: Settings) -> dict[str, Any] | None:
    """Newest ``eval/explanations_*/report.json`` reduced to the API block (SPEC 7.8), else None."""
    root = eval_dir(settings)
    if not root.is_dir():
        return None
    reports = [p for p in root.glob("explanations_*/report.json") if p.is_file()]
    for path in sorted(reports, key=lambda p: p.stat().st_mtime, reverse=True):
        rep = _read_json(path)
        if rep is None or not isinstance(rep.get("methods"), list):
            continue
        keep = ("method", "deletion_auc", "insertion_auc", "query_side", "paired_vs_random")
        rows = [m for m in rep["methods"] if isinstance(m, dict)]
        block: dict[str, Any] = {
            "run_id": rep.get("run_id") or path.parent.name, "n_pairs": rep.get("n_pairs"),
            # the random baseline is not an explanation method: it is reported separately, never as a method row
            "methods": [{k: m[k] for k in keep if k in m} for m in rows if m.get("method") != "random"],
        }
        rnd = next((m for m in rows if m.get("method") == "random"), None)
        if rnd is not None:
            block["random_baseline"] = {k: rnd[k] for k in ("deletion_auc", "insertion_auc") if k in rnd}
        return block
    return None


def load_active_report(settings: Settings, engine: Any = None) -> dict[str, Any]:
    """The active report as a dict for GET /evaluation (``available=false`` if none or unreadable)."""
    path = find_report_path(settings, engine)
    if path is None:
        return _with_explanations(dict(UNAVAILABLE), settings)
    report = _read_json(path)
    if report is None:
        log.warning("evaluation report unreadable: %s", path)
        return _with_explanations(dict(UNAVAILABLE), settings)
    return _with_explanations({
        **report,
        "available": bool(report.get("available", True)),
        "run_id": report.get("run_id"),
        "encoder": report.get("encoder"),
        "hardware": report.get("hardware"),
        "modes": report.get("modes") or [],
        "ablation": report.get("ablation") or [],
        "confidence": report.get("confidence"),
    }, settings)


def _with_explanations(payload: dict[str, Any], settings: Settings) -> dict[str, Any]:
    """Add the optional ``explanations`` block (only when a faithfulness report exists)."""
    block = load_explanations_block(settings)
    if block is not None:
        payload["explanations"] = block
    return payload
