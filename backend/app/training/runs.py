"""Run directory helpers: save/load alignment-head checkpoints (``artifacts/runs/<run_id>/``)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from app.core.config import Settings
from app.core.errors import AppError
from app.training.data import FeatureSet, runs_dir
from app.training.heads import AlignmentModel, HeadConfig


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def run_path(settings: Settings, run_id: str) -> Path:
    return runs_dir(settings) / run_id


def save_checkpoint(path: Path, model: AlignmentModel, epoch: int, extra: dict[str, Any] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"state_dict": model.state_dict(), "head_config": model.cfg.to_dict(), "epoch": epoch, **(extra or {})}, tmp)
    tmp.replace(path)


def load_model(heads_pt: Path) -> AlignmentModel:
    ck = torch.load(heads_pt, map_location="cpu", weights_only=True)
    model = AlignmentModel(HeadConfig(**ck["head_config"]))
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model


def load_run(settings: Settings, run_id: str) -> tuple[AlignmentModel, dict[str, Any]]:
    """(model, config.json dict) of a finished run; raises AppError RUN_NOT_FOUND."""
    d = run_path(settings, run_id)
    if not (d / "heads.pt").is_file() or not (d / "config.json").is_file():
        raise AppError("RUN_NOT_FOUND", f"No trained run {run_id!r} at {d}.", status=404)
    return load_model(d / "heads.pt"), json.loads((d / "config.json").read_text(encoding="utf-8"))


def embed_all(model: AlignmentModel, fs: FeatureSet) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Heads applied to every row (rows without usable features are embedded too; callers mask with ``has_*``).

    Returns (embeddings, label_probs), each keyed by modality; embeddings L2-normalised (N, 256)."""
    emb = {m: model.embed_numpy(m, fs.feats(m)) for m in ("s1", "s2")}
    probs = {m: model.label_probs_numpy(emb[m]) for m in ("s1", "s2")}
    return emb, probs


def frozen_embeddings(fs: FeatureSet) -> dict[str, np.ndarray]:
    """Frozen baseline: L2-normalised raw encoder features (no heads)."""
    out = {}
    for m in ("s1", "s2"):
        x = fs.feats(m).astype(np.float32)
        n = np.linalg.norm(x, axis=1, keepdims=True)
        out[m] = x / np.maximum(n, 1e-12)
    return out
