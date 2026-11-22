"""Write a retrieval index directory (see ``engine.py`` for the layout)."""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app.core.config import Settings
from app.retrieval.confidence import CONFIDENCE_FILE
from app.retrieval.index import VectorIndex
from app.retrieval.verifier import DEFAULT_RERANK_DEPTH
from app.training.data import FeatureSet, index_root
from app.training.runs import sha256_file

GALLERY_DEFINITION = "all patches with usable features in the modality (any split); missing-B03 patches have no S2 entry"


def build_index_dir(
    settings: Settings,
    fs: FeatureSet,
    emb: dict[str, np.ndarray],
    probs: dict[str, np.ndarray] | None,
    *,
    version: str,
    run_id: str | None,
    embedding: str,
    backend: str = "auto",
    verification_weight: float | None = None,
    confidence_path: Path | None = None,
    heads_path: Path | None = None,
    eval_id: str | None = None,
    activate: bool = True,
    extra: dict[str, Any] | None = None,
) -> Path:
    """Build ``artifacts/index/<version>/`` from embeddings row-aligned with ``fs``. Returns the directory."""
    out = index_root(settings) / version
    if out.exists():
        raise FileExistsError(f"index version {version} already exists at {out}")
    tmp = out.with_name(out.name + ".tmp")
    if tmp.exists():
        shutil.rmtree(tmp)
    tmp.mkdir(parents=True)
    ids: dict[str, list[str]] = {}
    files: dict[str, str] = {}
    used_backend = None
    for m in ("s1", "s2"):
        rows = np.flatnonzero(fs.has(m))
        ids[m] = [fs.patch_ids[r] for r in rows]
        idx = VectorIndex(emb[m][rows], backend=backend)
        used_backend = idx.backend
        files[idx.save(tmp / m).name] = ""
        if probs is not None:
            name = f"label_probs_{m}.npy"
            np.save(tmp / name, probs[m][rows].astype(np.float32))
            files[name] = ""
    (tmp / "ids.json").write_text(json.dumps(ids), encoding="utf-8")
    files["ids.json"] = ""
    if confidence_path is not None and confidence_path.is_file():
        shutil.copyfile(confidence_path, tmp / CONFIDENCE_FILE)
        files[CONFIDENCE_FILE] = ""
    if heads_path is not None and heads_path.is_file():
        shutil.copyfile(heads_path, tmp / "heads.pt")
        files["heads.pt"] = ""
    if verification_weight is not None:
        (tmp / "verifier.json").write_text(
            json.dumps({"weight": verification_weight, "tuned_on": "val"}), encoding="utf-8")
        files["verifier.json"] = ""
    for name in files:
        files[name] = sha256_file(tmp / name)
    manifest = {
        "version": version,
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "run_id": run_id,
        "eval_id": eval_id,
        "encoder": fs.encoder,
        "embedding": embedding,                       # "heads" | "frozen"
        "dim": int(emb["s1"].shape[1]),
        "backend": used_backend,
        "n": {m: len(ids[m]) for m in ("s1", "s2")},
        "label_head": probs is not None,
        "verification_weight": verification_weight,
        "rerank_depth": DEFAULT_RERANK_DEPTH,
        "gallery": GALLERY_DEFINITION,
        "files": files,
        **(extra or {}),
    }
    (tmp / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    tmp.replace(out)
    if activate:
        root = index_root(settings)
        (root / "active.json").write_text(json.dumps({"version": version}), encoding="utf-8")
    return out
