"""Differentiable rebuild of the LIVE retrieval model (SPEC 7.8).

Live model = per-encoder L2-normalised [frozen CROMA-base | fine-tuned CROMA-base] 768-d embeddings,
concatenated (1536-d), run through the modality's alignment head (D->512->256, L2-normalised). The score of a
(query, candidate) pair is the cosine of the two 256-d head outputs, exactly what the index stores.

Explanation variable
--------------------
The image that is attributed is the **standardised image** ``u = (raw - mean) / std`` per band, with ``mean`` and
``std`` the BEN-GE-8K TRAIN-split statistics in ``cache/norm_stats.json`` (raw = cache value: S1 clipped dB, S2
uint16 reflectance x 10000). In ``u`` space the train-mean image is the zero image, so "the per-band mean image"
baseline of the spec is ``u = 0`` and Grad x Input is ``|d score / d u * u|``.

Both encoders see a clipped affine function of ``u`` (CROMA README: ``clip((raw - (m - 2s)) / (4s), 0, 1)``):
the frozen encoder with the BEN-GE stats (``x = u/4 + 0.5``), the fine-tuned encoder with the reBEN stats it was
trained with (``x = clip(a*u + b)``). Everything is differentiable w.r.t. ``u`` (CROMA weights and heads are frozen,
``requires_grad`` is only ever set on the input). Pixels that the clip saturates have zero gradient: that is the
true local behaviour of the model, not an artefact.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from app.core.config import Settings
from app.core.errors import AppError
from app.data.cache import USABLE_S1, USABLE_S2, CacheLayout
from app.preprocessing.normalize import BandStats, load_stats
from app.retrieval.engine import resolve_active_version
from app.training.data import index_root
from app.training.heads import AlignmentModel
from app.training.runs import load_model

REPO_ROOT = Path(__file__).resolve().parents[3]
LIVE_ENCODER = "croma_concat_frozen_ft"
IMAGE_SIZE = 120
CHANNELS = {"s1": 2, "s2": 12}
MODALITIES = ("s1", "s2")


def _models_dir() -> Path:
    return Path(os.environ.get("EDI_MODELS_DIR") or (REPO_ROOT / "models"))


@dataclass(frozen=True)
class ExplainerPaths:
    """Where the live model's ingredients live. ``missing()`` lists what is absent."""

    cache_dir: Path
    frozen_weights: Path
    ft_weights: Path
    frozen_stats: Path
    ft_stats: Path
    heads: Path | None
    index_version: str | None
    run_id: str | None
    encoder: str | None

    @classmethod
    def resolve(cls, settings: Settings) -> "ExplainerPaths":
        models = _models_dir()
        layout = CacheLayout(settings.cache_dir)
        version = resolve_active_version(settings)
        run_id = encoder = None
        if version is not None:
            try:
                man = json.loads((index_root(settings) / version / "manifest.json").read_text(encoding="utf-8"))
                run_id, encoder = man.get("run_id"), man.get("encoder")
            except (OSError, ValueError):
                pass
        heads = (settings.artifacts_dir / "runs" / run_id / "heads.pt") if run_id else None
        return cls(
            cache_dir=settings.cache_dir,
            frozen_weights=models / "croma" / "CROMA_base.pt",
            ft_weights=models / "croma_reben_ft" / "croma_base_reben_ft_ep8.pt",
            frozen_stats=layout.norm_stats_path,
            ft_stats=models / "croma_reben_ft" / "norm_stats_reben.json",
            heads=heads, index_version=version, run_id=run_id, encoder=encoder,
        )

    def missing(self) -> list[str]:
        layout = CacheLayout(self.cache_dir)
        out = [str(p) for p in (self.frozen_weights, self.ft_weights, self.frozen_stats, self.ft_stats,
                                layout.s1_path, layout.s2_path, layout.index_path) if not Path(p).is_file()]
        if self.heads is None or not Path(self.heads).is_file():
            out.append(str(self.heads) if self.heads else "<heads.pt of the active index run>")
        return out

    def unavailable_reason(self) -> str | None:
        if self.encoder is not None and self.encoder != LIVE_ENCODER:
            return (f"The active index uses encoder {self.encoder!r}; explanations are implemented for "
                    f"{LIVE_ENCODER!r} only.")
        if self.index_version is None:
            return "No retrieval index is active."
        miss = self.missing()
        return ("Missing files: " + "; ".join(miss)) if miss else None


def affine_params(stats_from: BandStats, stats_to: BandStats) -> tuple[np.ndarray, np.ndarray]:
    """(a, b) so that the CROMA input of the encoder trained with ``stats_to`` is ``clip(a*u + b, 0, 1)`` where
    ``u = (raw - stats_from.mean) / stats_from.std``."""
    std_f = np.maximum(stats_from.std, 1e-6)
    std_t = np.maximum(stats_to.std, 1e-6)
    lo_t = stats_to.mean - 2 * std_t
    a = std_f / (4 * std_t)
    b = (stats_from.mean - lo_t) / (4 * std_t)
    return a.astype(np.float32), b.astype(np.float32)


class LiveModel:
    """Rebuilt live model: ``embed(modality, u) -> (B, 256)`` unit vectors, differentiable w.r.t. ``u``.

    ``frozen`` / ``ft`` are objects with ``encode_s1`` / ``encode_s2`` (a ``CromaEmbedder`` or a test double),
    ``heads`` an :class:`AlignmentModel` whose ``in_dim`` is the concatenated dimension.
    """

    def __init__(self, frozen: Any, ft: Any, heads: AlignmentModel, frozen_stats: dict[str, BandStats],
                 ft_stats: dict[str, BandStats]) -> None:
        self.frozen, self.ft, self.heads = frozen, ft, heads
        self.stats = frozen_stats          # BEN-GE train stats define the u space
        self.ft_stats = ft_stats
        for mod in (frozen, ft, heads):
            mod.eval()
            for p in mod.parameters():
                p.requires_grad_(False)
        self._aff: dict[str, dict[str, tuple[torch.Tensor, torch.Tensor]]] = {}
        for m in MODALITIES:
            a_f, b_f = affine_params(frozen_stats[m], frozen_stats[m])      # = (0.25, 0.5)
            a_t, b_t = affine_params(frozen_stats[m], ft_stats[m])
            self._aff[m] = {k: (torch.from_numpy(a.reshape(1, -1, 1, 1)), torch.from_numpy(b.reshape(1, -1, 1, 1)))
                            for k, (a, b) in (("frozen", (a_f, b_f)), ("ft", (a_t, b_t)))}
        self._mean = {m: torch.from_numpy(frozen_stats[m].mean.astype(np.float32).reshape(1, -1, 1, 1)) for m in MODALITIES}
        self._std = {m: torch.from_numpy(np.maximum(frozen_stats[m].std, 1e-6).astype(np.float32).reshape(1, -1, 1, 1))
                     for m in MODALITIES}

    # ---- input spaces
    def to_u(self, modality: str, raw: np.ndarray) -> torch.Tensor:
        """Raw cache array (C,H,W) or (B,C,H,W) -> standardised float32 tensor (B,C,H,W)."""
        x = torch.from_numpy(np.asarray(raw, dtype=np.float32))
        if x.ndim == 3:
            x = x[None]
        return (x - self._mean[modality]) / self._std[modality]

    def baseline(self, modality: str) -> torch.Tensor:
        """Per-band mean image in u space (zeros): the normalised value of the train mean, (C,H,W)."""
        return torch.zeros(CHANNELS[modality], IMAGE_SIZE, IMAGE_SIZE)

    def encoder_inputs(self, modality: str, u: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        (af, bf), (at, bt) = self._aff[modality]["frozen"], self._aff[modality]["ft"]
        return (u * af + bf).clamp(0.0, 1.0), (u * at + bt).clamp(0.0, 1.0)

    # ---- forward
    def concat_features(self, modality: str, u: torch.Tensor) -> torch.Tensor:
        xf, xt = self.encoder_inputs(modality, u)
        enc = (lambda e, x: e.encode_s1(x)) if modality == "s1" else (lambda e, x: e.encode_s2(x))
        ef = F.normalize(enc(self.frozen, xf).float(), dim=-1)
        et = F.normalize(enc(self.ft, xt).float(), dim=-1)
        return torch.cat([ef, et], dim=-1)

    def embed(self, modality: str, u: torch.Tensor) -> torch.Tensor:
        return self.heads.encode(modality, self.concat_features(modality, u))

    def score_fn(self, side_modality: str, other_modality: str, other_u: torch.Tensor) -> Callable[[torch.Tensor], torch.Tensor]:
        """Score of explained-side images against the FIXED embedding of the other side: (B,C,H,W) -> (B,)."""
        with torch.no_grad():
            z_other = self.embed(other_modality, other_u[None] if other_u.ndim == 3 else other_u)[0]

        def fn(u: torch.Tensor) -> torch.Tensor:
            return self.embed(side_modality, u) @ z_other

        return fn

    def pair_score(self, q_mod: str, u_q: torch.Tensor, c_mod: str, u_c: torch.Tensor) -> float:
        with torch.no_grad():
            return float(self.embed(q_mod, u_q) @ self.embed(c_mod, u_c)[0])

    # ---- loading
    @classmethod
    def load(cls, paths: ExplainerPaths, threads: int = 4) -> "LiveModel":
        from app.models.croma import load_croma

        torch.set_num_threads(threads)
        frozen = load_croma("base", paths.frozen_weights, "cpu")
        ft = load_croma("base", paths.ft_weights, "cpu")
        heads = load_model(Path(paths.heads))
        return cls(frozen, ft, heads, load_stats(paths.frozen_stats), load_stats(paths.ft_stats))


class PatchStore:
    """Row lookup + raw arrays from the preprocessing cache (read-only memmaps)."""

    def __init__(self, cache_dir: Path) -> None:
        layout = CacheLayout(Path(cache_dir))
        index = pd.read_parquet(layout.index_path).sort_values("row").reset_index(drop=True)
        self.patch_ids = list(index["patch_id"])
        self.row_of = {p: i for i, p in enumerate(self.patch_ids)}
        status = index["status"]
        self.usable = {"s1": status.isin(USABLE_S1).to_numpy(), "s2": status.isin(USABLE_S2).to_numpy()}
        self.arr = {"s1": np.load(layout.s1_path, mmap_mode="r"), "s2": np.load(layout.s2_path, mmap_mode="r")}

    def raw(self, patch_id: str, modality: str) -> np.ndarray:
        row = self.row_of.get(patch_id)
        if row is None:
            raise AppError("PATCH_NOT_FOUND", f"Patch {patch_id!r} is not in the preprocessing cache.", status=404,
                           detail={"patch_id": patch_id})
        if not self.usable[modality][row]:
            raise AppError("MODALITY_UNAVAILABLE", f"Patch {patch_id!r} has no usable {modality.upper()} data.",
                           status=422, detail={"patch_id": patch_id, "modality": modality})
        return np.asarray(self.arr[modality][row], dtype=np.float32)
