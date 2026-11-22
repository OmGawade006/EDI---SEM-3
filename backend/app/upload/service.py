"""Upload query service (SPEC 7.10): parsed upload -> live-model embedding -> engine.search_vector.

The LiveModel (frozen + fine-tuned CROMA + heads, ~1.3 GB) and the cache PatchStore are SHARED with the explainer:
they are loaded lazily through the per-process ExplainerService and every forward pass holds its lock.
"""

from __future__ import annotations

import hashlib
import threading
import time
from typing import Any

import numpy as np
import torch

from app.core.errors import AppError
from app.core.logging import get_logger
from app.upload.reader import ParsedUpload

log = get_logger("edi.upload")

# Duplicate check: a cheap signature (a few rows/columns of two channels, raw bytes) maps to cache rows; candidates are
# then compared in full. Identical arrays always share a signature, so no true duplicate is missed.
_SIG_CHANNELS = {"s1": (0, 1), "s2": (1, 3)}
_SIG_ROWS = (0, 40, 80, 119)
_SIG_COLS = slice(0, 12)
MAX_ABS_DIFF = 1e-3


def _signature(a: np.ndarray, modality: str) -> bytes:
    sub = np.asarray(a[list(_SIG_CHANNELS[modality])][:, list(_SIG_ROWS), _SIG_COLS])
    if modality == "s1":
        sub = sub.astype(np.float16)          # the cache stores float16 (uploads are already float16-rounded)
    return hashlib.blake2b(np.ascontiguousarray(sub).tobytes(), digest_size=16).digest()


class DuplicateIndex:
    """signature -> cache rows, per modality; built lazily from the (memory-mapped) cache, once."""

    def __init__(self, store: Any) -> None:
        self.store = store
        self._sig: dict[str, dict[bytes, list[int]]] = {}
        self._lock = threading.Lock()

    def _build(self, modality: str) -> dict[bytes, list[int]]:
        t0 = time.perf_counter()
        arr = self.store.arr[modality]
        rows = np.flatnonzero(self.store.usable[modality])
        ch = list(_SIG_CHANNELS[modality])
        out: dict[bytes, list[int]] = {}
        step = 500
        for s in range(0, len(rows), step):
            r = rows[s:s + step]
            # gather only the signature elements (a plain arr[r] would read whole patches from the memmap)
            block = np.asarray(arr[r[:, None, None, None], np.array(ch)[None, :, None, None],
                                   np.array(_SIG_ROWS)[None, None, :, None], np.arange(12)[None, None, None, :]])
            for k, row in enumerate(r):
                out.setdefault(hashlib.blake2b(np.ascontiguousarray(block[k]).tobytes(), digest_size=16).digest(),
                               []).append(int(row))
        log.info("duplicate index %s: %d rows in %.1fs", modality, len(rows), time.perf_counter() - t0)
        return out

    def find(self, modality: str, a: np.ndarray) -> str | None:
        """patch_id of a cache row equal to ``a`` (max abs diff < 1e-3 after identical preprocessing), else None."""
        with self._lock:
            if modality not in self._sig:
                self._sig[modality] = self._build(modality)
            cand = self._sig[modality].get(_signature(a, modality), [])
        for row in cand:
            ref = np.asarray(self.store.arr[modality][row], dtype=np.float32)
            if ref.shape == a.shape and float(np.max(np.abs(ref - a.astype(np.float32)))) < MAX_ABS_DIFF:
                return self.store.patch_ids[row]
        return None


class UploadService:
    """One per API process (stored on the app state). ``explainer`` is the shared ExplainerService."""

    def __init__(self, explainer: Any) -> None:
        self.explainer = explainer
        self._dups: DuplicateIndex | None = None

    def encode(self, parsed: ParsedUpload) -> tuple[np.ndarray, np.ndarray, float, str | None]:
        """-> (embedding (256,), label probabilities (19,), encode ms, matched dataset patch id)."""
        try:
            with self.explainer._lock:                         # noqa: SLF001 - the model/lock are shared on purpose
                model, store = self.explainer._ensure()        # noqa: SLF001
                if self._dups is None or self._dups.store is not store:
                    self._dups = DuplicateIndex(store)
                matched = self._dups.find(parsed.modality, parsed.array)
                t0 = time.perf_counter()
                with torch.no_grad():
                    u = model.to_u(parsed.modality, parsed.array)
                    z = model.embed(parsed.modality, u)[0].numpy().astype(np.float32)
                    probs = model.heads.label_probs_numpy(z[None, :])[0]
                ms = (time.perf_counter() - t0) * 1000.0
        except AppError as exc:
            if exc.code == "EXPLAINER_UNAVAILABLE":
                raise AppError("UPLOAD_UNAVAILABLE", "Upload queries are not available: " + exc.message.split(": ", 1)[-1],
                               status=503, detail=exc.detail) from exc
            raise
        return z, probs, ms, matched
