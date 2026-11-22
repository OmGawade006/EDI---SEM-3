"""Exact inner-product vector index: faiss ``IndexFlatIP`` if importable, else a numpy implementation.

Both backends are exact, so they return identical neighbours (up to float ties). Vectors are expected to be
L2-normalised, which makes inner product = cosine similarity. Files: ``<stem>.faiss`` or ``<stem>.npy``.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

try:  # optional dependency
    import faiss  # type: ignore

    HAVE_FAISS = True
except Exception:  # pragma: no cover - depends on the environment
    faiss = None  # type: ignore
    HAVE_FAISS = False


class VectorIndex:
    """Flat exact index. ``backend`` is ``"faiss"`` or ``"numpy"`` (``"auto"`` picks faiss when available)."""

    def __init__(self, vectors: np.ndarray, backend: str = "auto") -> None:
        if backend == "auto":
            backend = "faiss" if HAVE_FAISS else "numpy"
        if backend == "faiss" and not HAVE_FAISS:
            raise RuntimeError("faiss is not installed; use backend='numpy'")
        if backend not in ("faiss", "numpy"):
            raise ValueError(f"unknown backend {backend!r}")
        self.backend = backend
        self._np: np.ndarray | None = None
        self._faiss = None
        v = np.ascontiguousarray(vectors, dtype=np.float32)
        if v.ndim != 2:
            raise ValueError("vectors must be (n, d)")
        if backend == "faiss":
            self._faiss = faiss.IndexFlatIP(v.shape[1])
            self._faiss.add(v)
        else:
            self._np = v

    @property
    def ntotal(self) -> int:
        return int(self._faiss.ntotal) if self._faiss is not None else int(self._np.shape[0])

    @property
    def dim(self) -> int:
        return int(self._faiss.d) if self._faiss is not None else int(self._np.shape[1])

    def vectors(self) -> np.ndarray:
        """All stored vectors (n, d) float32."""
        if self._faiss is not None:
            return self._faiss.reconstruct_n(0, self.ntotal)
        return self._np

    def search(self, queries: np.ndarray, k: int, allow: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Top-``k`` by inner product. ``allow`` (n,) bool restricts the candidates; the result is exact.

        Returns (scores (q, k'), ids (q, k')) with k' = min(k, number of allowed vectors), sorted descending."""
        q = np.ascontiguousarray(np.atleast_2d(queries), dtype=np.float32)
        n = self.ntotal
        n_allowed = n if allow is None else int(np.asarray(allow).sum())
        k = min(int(k), n_allowed)
        if k <= 0:
            return np.zeros((q.shape[0], 0), np.float32), np.zeros((q.shape[0], 0), np.int64)
        if self._faiss is not None:
            kk = n if allow is None else min(n, k + (n - n_allowed))
            scores, ids = self._faiss.search(q, kk)
            if allow is not None:
                keep = np.asarray(allow, dtype=bool)[ids] & (ids >= 0)
                # each row has >= k allowed hits among the kk results (exactness argument in docstring)
                rows_s, rows_i = [], []
                for r in range(q.shape[0]):
                    rows_s.append(scores[r][keep[r]][:k])
                    rows_i.append(ids[r][keep[r]][:k])
                return np.stack(rows_s), np.stack(rows_i).astype(np.int64)
            return scores[:, :k], ids[:, :k].astype(np.int64)
        sims = q @ self._np.T
        if allow is not None:
            sims = np.where(np.asarray(allow, dtype=bool)[None, :], sims, -np.inf)
        part = np.argpartition(-sims, k - 1, axis=1)[:, :k] if k < n else np.tile(np.arange(n), (q.shape[0], 1))
        ps = np.take_along_axis(sims, part, axis=1)
        order = np.argsort(-ps, axis=1, kind="stable")
        return np.take_along_axis(ps, order, axis=1).astype(np.float32), np.take_along_axis(part, order, axis=1).astype(np.int64)

    # ---- persistence ----
    def save(self, stem: Path) -> Path:
        """Write ``<stem>.faiss`` (faiss backend) or ``<stem>.npy`` (numpy backend); returns the file path."""
        stem = Path(stem)
        stem.parent.mkdir(parents=True, exist_ok=True)
        if self._faiss is not None:
            path = stem.with_suffix(".faiss")
            faiss.write_index(self._faiss, str(path))
        else:
            path = stem.with_suffix(".npy")
            np.save(path, self._np)
        return path

    @classmethod
    def load(cls, stem: Path) -> "VectorIndex":
        """Load ``<stem>.faiss`` or ``<stem>.npy`` (whichever exists; a .faiss file needs faiss installed,
        otherwise its vectors cannot be read and a RuntimeError is raised)."""
        stem = Path(stem)
        f, n = stem.with_suffix(".faiss"), stem.with_suffix(".npy")
        if f.is_file():
            if not HAVE_FAISS:
                raise RuntimeError(f"{f.name} needs faiss, which is not installed")
            return cls._from_faiss(f)
        if n.is_file():
            return cls(np.load(n), backend="numpy")
        raise FileNotFoundError(f"no index file for {stem}")

    @classmethod
    def _from_faiss(cls, path: Path) -> "VectorIndex":
        obj = cls.__new__(cls)
        obj.backend, obj._np, obj._faiss = "faiss", None, faiss.read_index(str(path))
        return obj
